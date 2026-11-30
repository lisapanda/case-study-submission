"""Discover, extract, parse, enrich, review and export a candidate workspace.

Run ``python -m resume_platform.pipeline --mode api`` for new or changed files.
Offline mode never calls a model. Existing successful profiles survive failures.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import date, datetime, timezone
from pathlib import Path
from threading import RLock

from . import SCHEMA_VERSION, evaluate, llm
from .config import GOLD_DIR, LLM_CACHE_DIR, PROCESSED_DIR, RAW_DIR
from .dashboard import build, load_workspace
from .enrich import enrich
from .export import write_exports
from .extract import discover, extract
from .quality import IssueLog, check_candidate, check_dataset
from .schema import ResumeExtraction

_RUN_LOCK = RLock()


def run(input_dir: Path = RAW_DIR, out_dir: Path = PROCESSED_DIR, cache_dir: Path = LLM_CACHE_DIR,
        *, mode: str = "offline", model: str | None = None, provider: str | None = None,
        api_key: str | None = None,
        strong: bool = False, workers: int = 4, refresh: bool = False,
        session_dir: Path | None = None, notes_path: Path | None = None,
        today: date | None = None, build_dashboard: bool = True,
        run_evaluation: bool = True, gold_dir: Path | None = GOLD_DIR, log=print) -> dict:
    """Serialize workspace writes, preserve successful profiles, and evaluate cached parses.

    Evaluation reports live under out_dir/eval, including for isolated custom datasets.
    Set run_evaluation=False to skip checks; no evaluation makes additional model calls.
    """
    if mode not in {"offline", "api"}:
        raise ValueError("mode must be offline or api")
    if not 1 <= workers <= llm.MAX_WORKERS:
        raise ValueError(f"workers must be between 1 and {llm.MAX_WORKERS}")
    with _RUN_LOCK:
        return _run(input_dir, out_dir, cache_dir, mode=mode, model=model, provider=provider, api_key=api_key,
                    strong=strong, workers=workers, refresh=refresh, session_dir=session_dir,
                    notes_path=notes_path, today=today or date.today(),
                    build_dashboard=build_dashboard, run_evaluation=run_evaluation,
                    gold_dir=gold_dir, log=log)


def _run(input_dir, out_dir, cache_dir, *, mode, model, provider, api_key, strong, workers, refresh,
         session_dir, notes_path, today, build_dashboard, run_evaluation, gold_dir, log):
    # Snapshot first: a failed refresh must never erase the last usable profile.
    started = time.monotonic()
    previous = load_workspace(out_dir)
    existing = {c["source_file"]: c for c in previous["candidates"]}
    paths = discover(input_dir) if input_dir.exists() else []
    docs = []
    for path in paths:
        t0 = time.monotonic()
        doc = extract(path, today)
        doc.diagnostics["extract_ms"] = round((time.monotonic() - t0) * 1000, 1)
        docs.append((doc, path))
    todo, unchanged = [], []
    for doc, path in docs:
        old = existing.get(doc.file)
        same = old and old.get("document", {}).get("sha256") == doc.sha256
        if (same and not refresh and doc.file not in previous["meta"].get("failures", {})
                and previous["meta"].get("schema_version") == SCHEMA_VERSION):
            unchanged.append(doc.file)
        else:
            todo.append((doc, path))
    log(f"{len(docs)} source files; {len(unchanged)} unchanged; {len(todo)} to process")
    # Route new/changed sources through the provider or a schema-validated cache.
    results, failures = {}, {}
    if mode == "api":
        results, failures = llm.parse_many(todo, cache_dir, model=model, provider=provider, api_key=api_key,
            strong=strong, workers=workers, refresh=refresh,
            retry_files=set(previous["meta"].get("failures", {})), log=log)
    else:
        session = {}
        if session_dir and session_dir.exists():
            for path in session_dir.glob("*.json"):
                entry = json.loads(path.read_text(encoding="utf-8"))
                session[entry["sha256"]] = entry
        for doc, _ in todo:
            try:
                if doc.error:
                    raise ValueError(doc.error)
                entry = None if refresh else llm.load_cached(cache_dir, doc.sha256)
                if entry is None and doc.sha256 in session:
                    source = session[doc.sha256]
                    parsed = ResumeExtraction.model_validate(source["extraction"])
                    entry = llm.save_cached(cache_dir, doc, parsed,
                        model=source.get("model", "session extraction"),
                        produced_by=source.get("produced_by", "provided session extraction"))
                if entry is None:
                    raise ValueError("No cached extraction. Use API mode to parse this file.")
                results[doc.sha256] = entry
            except (ValueError, OSError) as exc:
                failures[doc.file] = str(exc)

    # Derive numeric/search fields and review successful files independently.
    issues_log = IssueLog()
    updated = set()
    for doc, _ in todo:
        entry = results.get(doc.sha256)
        if entry is None:
            continue
        try:
            record = enrich(entry, doc.to_dict(), today)
            record["search_text"] = doc.search_text
            record["usage"] = entry.get("usage") or {"input_tokens": 0, "output_tokens": 0, "estimated": True}
            record["document"] = {"format": doc.format, "bytes": doc.bytes, "sha256": doc.sha256,
                "diagnostics": {k: v for k, v in doc.diagnostics.items()
                    if k not in {"textbox_text", "words_with_unmapped_glyphs"}}}
            check_candidate(issues_log, record, doc.to_dict(), entry["extraction"])
            existing[doc.file] = record
            updated.add(doc.file)
        except Exception as exc:
            failures[doc.file] = f"Could not enrich record: {exc}"
    candidates = sorted(existing.values(), key=lambda c: c["source_file"].casefold())
    # Retained profiles keep their previous findings; dataset checks run again.
    kept_ids = {c["id"] for c in candidates if c["source_file"] not in updated}
    issues_log.items.extend(i.copy() for i in previous["issues"]
                           if i.get("candidate_id") in kept_ids and i.get("title") != "File not parsed")
    notes = json.loads(notes_path.read_text(encoding="utf-8")) if notes_path and notes_path.exists() else []
    dataset = check_dataset(issues_log, candidates, {d.file: d.to_dict() for d, _ in docs}, notes)
    for filename, error in failures.items():
        issues_log.add(candidate=existing.get(filename), file=filename, category="Extraction & layout",
            severity="high", title="File not parsed", detail=error,
            handling="Previous profile retained; retry parsing." if filename in existing else "Excluded from search until parsed.")
    issues = issues_log.finish()
    for candidate in candidates:
        mine = [i for i in issues if i["candidate_id"] == candidate["id"]]
        candidate.update(issue_count=len(mine), high_issues=sum(i["severity"] == "high" for i in mine),
                         issue_ids=[i["id"] for i in mine])
    selected, model_name = llm._resolve_model(model, provider, strong=strong)
    meta = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "today": today.isoformat(), "schema_version": SCHEMA_VERSION, "mode": mode,
        "model": model_name, "provider": selected, "files_seen": len(docs),
        "files_parsed": len(candidates), "files_updated": len(updated), "files_unchanged": len(unchanged),
        "failures": failures, "parsed_by": sorted({c["parsed_by"] for c in candidates}),
        "runtime_s": round(time.monotonic() - started, 2), "dataset": dataset,
        "documents": [{"file": d.file, "format": d.format, "bytes": d.bytes, "as_of": d.as_of,
            "as_of_source": d.as_of_source, "error": d.error,
            "diagnostics": {k: v for k, v in d.diagnostics.items()
                if k not in {"textbox_text", "words_with_unmapped_glyphs"}}} for d, _ in docs],
    }
    if previous["meta"].get("imported_from"):
        meta["imported_from"] = previous["meta"]["imported_from"]
    if run_evaluation:
        try:
            # Reuse extracted documents and the exact cache used for parsing.
            # A retained profile without a matching cache is explicitly skipped.
            report = evaluate.run(input_dir, cache_dir, out_dir / "eval", gold_dir=gold_dir,
                                  today=today, documents=[doc for doc, _ in docs], log=log)
            meta["evaluation"] = {"status": "complete", **report["summary"]}
        except Exception as exc:
            # Evaluation is a review aid; report its failure without losing parses.
            meta["evaluation"] = {"status": "failed", "error": str(exc)}
            log(f"Evaluation could not complete: {exc}")
    else:
        meta["evaluation"] = {"status": "disabled"}
    meta["runtime_s"] = round(time.monotonic() - started, 2)
    # Commit the canonical snapshot last; dashboard and downloads share its data.
    exports = write_exports(out_dir, candidates, issues, meta)
    if build_dashboard:
        build(out_dir / "dashboard.html", candidates, issues, meta, exports)
    log(f"Saved {len(candidates)} profiles, {len(issues)} issues; {len(failures)} files need attention")
    return {"candidates": candidates, "issues": issues, "meta": meta}


def main(argv: list[str] | None = None) -> None:
    """Map CLI options to the same orchestration used by the Streamlit app."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RAW_DIR)
    parser.add_argument("--out", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--cache", type=Path, default=LLM_CACHE_DIR)
    parser.add_argument("--mode", choices=["offline", "api"], default="offline")
    parser.add_argument("--model")
    parser.add_argument("--provider")
    parser.add_argument("--strong", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--session-dir", type=Path)
    parser.add_argument("--notes", type=Path)
    parser.add_argument("--today", type=date.fromisoformat)
    parser.add_argument("--no-dashboard", action="store_true")
    parser.add_argument("--no-evaluation", action="store_true", help="skip correctness evaluation")
    parser.add_argument("--gold", type=Path, default=GOLD_DIR, help="directory of human-labelled answer keys")
    args = parser.parse_args(argv)
    run(args.input, args.out, args.cache, mode=args.mode, model=args.model, provider=args.provider,
        strong=args.strong, workers=args.workers, refresh=args.refresh, today=args.today,
        session_dir=args.session_dir, notes_path=args.notes, build_dashboard=not args.no_dashboard,
        run_evaluation=not args.no_evaluation, gold_dir=args.gold)


if __name__ == "__main__":
    main()
