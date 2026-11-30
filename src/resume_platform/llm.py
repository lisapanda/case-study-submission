"""Provider-neutral resume parsing with schema validation and content-hash caching."""

from __future__ import annotations

import base64
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from . import SCHEMA_VERSION
from .extract import Document
from .models import _resolve_model, get_model
from .schema import ResumeExtraction

SYSTEM_PROMPT = (Path(__file__).parent / "prompts" / "extraction.txt").read_text(encoding="utf-8")
DEFAULT_MODEL = None
MAX_WORKERS = 8


def load_cached(cache_dir: Path, sha256: str) -> dict | None:
    """Reuse only a matching content hash/version and revalidate its saved record.

    Model choice is provenance, not part of the cache key. Refresh is required
    when deliberately reparsing unchanged content with a different model.
    """
    path = cache_dir / f"{sha256}.json"
    if not path.exists():
        return None
    entry = json.loads(path.read_text(encoding="utf-8"))
    if entry.get("schema_version") != SCHEMA_VERSION or entry.get("sha256") != sha256:
        return None
    entry["extraction"] = ResumeExtraction.model_validate(entry["extraction"]).model_dump()
    return entry


def save_cached(cache_dir: Path, doc: Document, extraction: ResumeExtraction, *, model: str,
                produced_by: str, usage: dict | None = None, latency_s: float | None = None) -> dict:
    """Atomically persist a validated extraction with model and usage provenance."""
    from .export import atomic_write

    entry = {
        "source_file": doc.file, "sha256": doc.sha256, "schema_version": SCHEMA_VERSION,
        "model": model, "produced_by": produced_by,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "usage": usage, "latency_s": latency_s, "extraction": extraction.model_dump(),
    }
    atomic_write(cache_dir / f"{doc.sha256}.json", json.dumps(entry, ensure_ascii=False, indent=2))
    return entry


def _user_content(doc: Document, path: Path, provider: str) -> list[dict]:
    """Use native PDF input where the selected integration supports file messages."""
    if doc.format == "pdf" and provider in {"anthropic", "openai", "openrouter", "google_genai"}:
        return [
            {"type": "file", "mime_type": "application/pdf", "filename": path.name,
             "base64": base64.b64encode(path.read_bytes()).decode("ascii")},
            {"type": "text", "text": "Extract the candidate record from the attached resume PDF."},
        ]
    if not doc.text.strip() or doc.diagnostics.get("likely_scanned"):
        raise ValueError("This document needs a model that accepts PDF input; select a PDF-capable provider/model.")
    return [{"type": "text", "text": "Resume text in reading order; table cells use |.\n<resume>\n"
             + doc.text + "\n</resume>\nReturn the candidate JSON record."}]


def parse_one(doc: Document, path: Path, *, model: str | None = None,
              provider: str | None = None, strong: bool = False,
              api_key: str | None = None) -> tuple[ResumeExtraction, dict, float, str]:
    """Call the configured model and return validated data, usage, latency and model ID.

    Provider/network errors and invalid JSON propagate to the batch caller;
    nothing is cached here until validation has succeeded.
    """
    selected, model_name = _resolve_model(model, provider, strong=strong)
    # Pass session credentials only to this client; never mutate os.environ or
    # include credentials in the cache/provenance returned to the pipeline.
    client = get_model(model_name, provider=selected, strong=strong,
                       **({"api_key": api_key} if api_key else {}))
    # Local validation avoids submitting the large nullable schema to a provider's
    # constrained-output compiler. Invalid/truncated responses are never saved.
    instructions = SYSTEM_PROMPT + "\nReturn one JSON object only, without markdown, matching this schema:\n"
    instructions += json.dumps(ResumeExtraction.model_json_schema(), ensure_ascii=False)
    started = time.monotonic()
    response = client.invoke([
        {"role": "system", "content": instructions},
        {"role": "user", "content": _user_content(doc, path, selected)},
    ])
    text = response.text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    extraction = ResumeExtraction.model_validate_json(text)
    usage = dict(response.usage_metadata or {})
    usage["estimated"] = False
    actual = response.response_metadata.get("model_name") or response.response_metadata.get("model") or model_name
    return extraction, usage, round(time.monotonic() - started, 2), f"{selected}:{actual}"


def parse_many(docs: list[tuple[Document, Path]], cache_dir: Path, *, model: str | None = None,
               provider: str | None = None, strong: bool = False, workers: int = 4,
               api_key: str | None = None,
               refresh: bool = False, retry_files: set[str] | None = None, log=print) -> tuple[dict[str, dict], dict[str, str]]:
    """Combine cache hits and bounded model calls without aborting on one failure.

    Successful entries are keyed by content hash; failures are keyed by filename
    so the caller can show the specific source that needs attention.
    """
    if not 1 <= workers <= MAX_WORKERS:
        raise ValueError(f"workers must be between 1 and {MAX_WORKERS}")
    results, failures, todo = {}, {}, []
    for doc, path in docs:
        if doc.error:
            failures[doc.file] = doc.error
            continue
        try:
            cached = None if refresh or doc.file in (retry_files or set()) else load_cached(cache_dir, doc.sha256)
        except (ValueError, OSError) as exc:
            log(f"Ignoring invalid cache for {doc.file}: {type(exc).__name__}")
            cached = None
        if cached:
            results[doc.sha256] = cached
        else:
            todo.append((doc, path))
    log(f"{len(results)} cached; {len(todo)} model requests; {len(failures)} unreadable files")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        # Completion order is irrelevant: each result retains its source hash.
        futures = {pool.submit(parse_one, doc, path, model=model, provider=provider,
                               strong=strong, api_key=api_key): doc
                   for doc, path in todo}
        for future in as_completed(futures):
            doc = futures[future]
            try:
                extraction, usage, latency, actual = future.result()
                results[doc.sha256] = save_cached(cache_dir, doc, extraction, model=actual,
                    produced_by="pipeline: " + actual, usage=usage, latency_s=latency)
                log(f"Parsed {doc.file} ({latency:.1f}s)")
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                failures[doc.file] = error.replace(api_key, "[redacted]") if api_key else error
                log(f"Failed {doc.file}: {failures[doc.file]}")
    return results, failures
