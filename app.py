"""Streamlit shell for the shared candidate dashboard and resume ingestion."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import streamlit as st

from resume_platform.config import BRAND_LOGO, GOLD_DIR, LLM_CACHE_DIR, PROCESSED_DIR, RAW_DIR
from resume_platform.dashboard import load_workspace, render
from resume_platform.evaluate import run as evaluate_workspace
from resume_platform.extract import MAX_FILE_BYTES, SUPPORTED_SUFFIXES, discover
from resume_platform.models import _PROVIDERS, _resolve_model
from resume_platform.pipeline import run


def _store_upload(filename: str, content: bytes) -> tuple[Path, bool]:
    """Keep both versions of a filename, but never store identical bytes twice."""
    safe_name = Path(filename.replace("\\", "/")).name
    if not safe_name or Path(safe_name).suffix.lower() not in SUPPORTED_SUFFIXES:
        raise ValueError("Only PDF and DOCX resumes are supported.")
    if not content or len(content) > MAX_FILE_BYTES:
        raise ValueError("File must be non-empty and no larger than 20 MB.")
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(content).digest()
    for existing in discover(RAW_DIR):
        if hashlib.sha256(existing.read_bytes()).digest() == digest:
            return existing, False
    destination = RAW_DIR / safe_name
    number = 2
    while destination.exists():
        destination = RAW_DIR / f"{Path(safe_name).stem}-{number}{Path(safe_name).suffix}"
        number += 1
    destination.write_bytes(content)
    return destination, True


# Match the current project's trimmed provider selection; the model factory keeps
# its other integrations available to CLI users.
UI_PROVIDERS = {
    "openrouter": "OpenRouter",
    "anthropic": "Anthropic",
    "openai": "OpenAI",
    "google_genai": "Google Gemini",
}


def _configured_model(*, strong: bool = False) -> tuple[str, str]:
    try:
        return _resolve_model(strong=strong)
    except ValueError as exc:
        st.warning(f"Update the model settings below before API parsing: {exc}")
        return "openrouter", ""


def _model_inputs(prefix: str, default: tuple[str, str]) -> dict:
    """Keep provider-specific edits in this session, never in process settings."""
    default_provider, default_model = default
    providers = list(UI_PROVIDERS)
    if default_provider not in UI_PROVIDERS:
        st.info("Choose one of the supported dashboard providers below. Other integrations remain available in the CLI.")
    suffix = "STRONG_" if prefix == "strong" else ""
    left, right = st.columns(2)
    provider = left.selectbox(
        f"{'Stronger model provider' if suffix else 'Provider'} (LLM_{suffix}PROVIDER)",
        providers, index=providers.index(default_provider) if default_provider in providers else 0,
        format_func=UI_PROVIDERS.get, key=f"{prefix}_provider",
    )
    # Widget values alone are removed by Streamlit when switching providers.
    # Keep a separate draft so switching back restores this provider's edits.
    drafts = st.session_state.setdefault("model_drafts", {})
    draft = drafts.setdefault(f"{prefix}:{provider}", {
        "model": default_model if provider == default_provider else "", "api_key": "",
    })
    model = right.text_input(
        f"{'Stronger model name' if suffix else 'Model name'} (LLM_{suffix}MODEL)",
        value=draft["model"], key=f"{prefix}_model_{provider}",
        placeholder="Enter the provider's exact model ID",
        help="Use the model ID accepted by this provider. Changing models does not replace existing cached results.",
    )
    key_variable = _PROVIDERS[provider][2]
    api_key = st.text_input(
        f"{'Stronger model API key' if suffix else 'API key'} ({key_variable})",
        value=draft["api_key"], type="password", key=f"{prefix}_api_key_{provider}",
        placeholder="Leave blank to use the configured key",
        help=f"Uses {key_variable}, then LLM_API_KEY, from the environment when blank. "
             "A stronger model on the same provider also reuses the primary session key.",
    )
    drafts[f"{prefix}:{provider}"] = {"model": model, "api_key": api_key}
    if os.getenv(key_variable) or os.getenv("LLM_API_KEY"):
        st.caption("A key is configured on the server. Leave the field blank to use it.")
    return {"provider": provider, "model": model.strip(), "api_key": api_key.strip() or None}


def _instructions() -> tuple[dict, dict | None]:
    st.subheader("Instructions")
    st.markdown("""
### Choose how to use the workspace

| Your goal | What you need |
| --- | --- |
| Browse prepared profiles | Open **Candidate dashboard**. Saved profiles need no model API key. |
| Rebuild profiles from saved model results | Keep the original resumes and matching extraction cache, then choose **Offline · cached only** in Resume library. No model requests are made. |
| Read new resumes with an AI model | Configure a provider below, then choose **API · configured model** in Resume library. Hosted providers may charge for requests. |

A fresh installation can have an empty dashboard until resumes have been parsed or saved profiles are supplied.

### Use Resume library

1. Upload **PDF or DOCX** files, up to **20 MB each**, and click **Add resumes to library**. This saves the documents; parsing is a separate step. Identical contents are stored once, and changed files with the same name are kept as separate versions.
2. Check **Source resumes**, **Saved profiles**, and **Need parsing**. The table shows **Parsed**, **Ready to parse**, or **Needs retry**, with details for failed files.
3. Choose **API** for new model extractions or **Offline** to reuse matching saved results. If needed, select the optional stronger model configured below and adjust concurrent model calls.
4. Click **Parse new / changed resumes**. Unchanged successful profiles are reused; failed files can be retried. Offline mode reports missing caches without making model calls.
5. To replace existing extractions, select **Re-parse all source resumes** in **API** mode. This sends the files again and can incur additional charges. Changing the model alone does not refresh the cache.
6. Return to **Candidate dashboard** to search and filter, inspect profiles and source evidence, review data issues, shortlist candidates, and export results. Shortlists are saved in your browser.

### Choose a model for API parsing

The default provider is OpenRouter with model `gemini-4-argon`. Environment and local `.env` settings can override these defaults. Choose Anthropic, OpenAI, Google Gemini, or OpenRouter and enter that provider's model ID. Use a model that accepts PDF input when parsing PDFs.
""")
    st.caption("Changes apply to the next API parse in this session. API keys are masked and kept in session memory; "
               "these inputs do not rewrite .env or change another session. No model request is made until you click Parse.")
    primary = _model_inputs("primary", _configured_model())
    stronger = None
    with st.expander("Optional stronger model"):
        enabled = st.checkbox("Configure a stronger model", bool(os.getenv("LLM_STRONG_MODEL", "").strip()),
                              key="configure_strong")
        if enabled:
            default = (_configured_model(strong=True) if os.getenv("LLM_STRONG_MODEL", "").strip()
                       else (primary["provider"], primary["model"]))
            stronger = _model_inputs("strong", default)
            if stronger["provider"] == primary["provider"] and not stronger["api_key"]:
                stronger["api_key"] = primary["api_key"]
        st.caption("Enable this option to set LLM_STRONG_PROVIDER and LLM_STRONG_MODEL for this session, "
                   "then select Use stronger model in Resume library.")
    st.caption("The matching provider integration must be installed on the server: openai for OpenAI/OpenRouter, "
               "anthropic for Anthropic, or google for Gemini. The README includes installation commands.")
    return primary, stronger


def _features_to_come() -> None:
    st.subheader("Planned improvements")
    st.caption("Planned improvements; these are not enabled dashboard features.")
    st.markdown("""
### Better candidate retrieval

Evaluate semantic search alongside the existing recruiter filters, with evidence explaining each match and a clear distinction between stated and inferred information.

Compare keyword/BM25 search, dense vector retrieval, and hybrid search combining keyword and semantic matches. Introduce retrieval-augmented generation (RAG) and an agentic retrieval component to refine recruiter queries, choose and combine search methods, and ground candidate recommendations in resume evidence. Evaluate reranking methods and retrieval quality using recruiter-labelled queries and relevance judgements.

### Evaluation with human-generated ground truth

Build a representative set of original resumes labelled independently by people, including scanned PDFs and complex Word layouts. Review disagreements, record source versions, and measure field-level precision, recall, and experience accuracy before bringing extraction evaluation into the dashboard. The existing evaluator remains available in code and through the command line; automated checks alone do not establish extraction accuracy.

### Production monitoring

Once deployed, monitor parsing success and failures, retries, latency, token usage and cost, cache reuse, and queue health. Track extraction quality and drift with regular human review and a labelled reference set. Add alerts, ownership, and a response process for failures or quality regressions, tied to model, prompt, and schema versions.

### Scale and access

Add background jobs, shared document storage, a database and search index, authentication, access controls, and retention/deletion policies for a production deployment.
""")


def _library(payload: dict, primary: dict, stronger: dict | None) -> None:
    st.subheader("Resume library")
    st.caption("Add source documents, then parse new or changed resumes into the candidate workspace.")
    uploaded = st.file_uploader("Upload PDF or Word resumes", type=["pdf", "docx"],
                               accept_multiple_files=True, key="resume_upload")
    if st.button("Add resumes to library", disabled=not uploaded, type="primary"):
        messages = []
        for file in uploaded or []:
            try:
                path, added = _store_upload(file.name, file.getvalue())
                messages.append(f"{'Added' if added else 'Already stored'}: {path.name}")
            except (OSError, ValueError) as exc:
                messages.append(f"Rejected {file.name}: {exc}")
        st.session_state["upload_report"] = messages
        st.rerun()
    for message in st.session_state.get("upload_report", []):
        st.caption(message)

    sources = discover(RAW_DIR) if RAW_DIR.exists() else []
    by_name = {c["source_file"]: c for c in payload["candidates"]}
    rows = []
    for path in sources:
        current = by_name.get(path.name)
        matches = bool(current and current.get("document", {}).get("sha256") ==
                       hashlib.sha256(path.read_bytes()).hexdigest())
        failed = payload["meta"].get("failures", {}).get(path.name)
        rows.append({"Resume": path.name, "Format": path.suffix[1:].upper(),
                     "Status": "Needs retry" if failed else "Parsed" if matches else "Ready to parse",
                     "Size (KB)": round(path.stat().st_size / 1024, 1), "Details": failed or ""})
    pending = sum(row["Status"] != "Parsed" for row in rows)
    a, b, c = st.columns(3)
    a.metric("Source resumes", len(sources))
    b.metric("Saved profiles", len(payload["candidates"]))
    c.metric("Need parsing", pending)
    if rows:
        st.dataframe(rows, hide_index=True, width="stretch")
    else:
        st.info("Upload a resume to get started.")

    st.markdown("#### Parse resumes")
    st.caption("Unchanged files are reused. Each successful model response is cached; failed files can be retried.")
    left, right = st.columns(2)
    with left:
        mode = st.radio("Parsing mode", ["API · configured model", "Offline · cached only"], key="parse_mode")
        if stronger is None:
            st.session_state["parse_strong"] = False
        strong = st.checkbox("Use stronger model", key="parse_strong", disabled=stronger is None,
                             help="Configure the optional stronger model in Instructions first.")
    with right:
        workers = st.slider("Concurrent model calls", 1, 8, 4, key="parse_workers")
        refresh = st.checkbox("Re-parse all source resumes", key="parse_refresh",
                              help="Ignore saved profiles and cached extractions. API mode sends every file again.")
    settings = stronger if strong and stronger else primary
    api_mode = mode.startswith("API")
    valid_model = True
    if api_mode:
        try:
            if not settings["model"]:
                raise ValueError("Enter a model name in Instructions before API parsing.")
            provider, model_name = _resolve_model(settings["model"], settings["provider"], strong=strong)
            st.caption(f"Selected provider: {UI_PROVIDERS[provider]} · Model: {model_name}. "
                       "Change provider, model, and API key in Instructions.")
        except ValueError as exc:
            valid_model = False
            st.error(str(exc))
    else:
        st.caption("Offline mode uses saved extractions and needs no API key.")
    label = "Re-parse all resumes" if refresh else "Parse new / changed resumes"
    if st.button(label, key="extract_batch", type="primary", disabled=not sources or not valid_model):
        messages = []
        with st.status("Processing resumes…", expanded=True) as status:
            output = st.empty()

            def log(message: str) -> None:
                messages.append(message)
                output.code("\n".join(messages[-20:]), language=None)

            try:
                result = run(RAW_DIR, PROCESSED_DIR, LLM_CACHE_DIR,
                             mode="api" if api_mode else "offline",
                             workers=workers, strong=strong, refresh=refresh, log=log,
                             **(settings if api_mode else {}))
                st.session_state["parse_report"] = result["meta"]
                status.update(label="Parsing finished", state="complete")
            except Exception as exc:
                status.update(label="Parsing could not complete", state="error")
                st.error(str(exc))
            else:
                st.rerun()
    report = st.session_state.get("parse_report")
    if report:
        st.success(f"Last run: {report.get('files_updated', 0)} updated, "
                   f"{report.get('files_unchanged', 0)} unchanged, {len(report.get('failures', {}))} failed.")
        for filename, error in report.get("failures", {}).items():
            st.error(f"{filename}: {error}")


def _evaluation(payload: dict) -> None:
    """Review offline correctness reports without reparsing or modifying profiles."""
    st.subheader("Extraction evaluation")
    st.caption("Checks compare cached extractions with source text. Findings are review signals; "
               "accuracy requires independent human labels. Reports can contain contact details and evidence.")
    out_dir = PROCESSED_DIR / "eval"
    if st.button("Run evaluation · no model calls", key="evaluate_workspace"):
        try:
            with st.spinner("Checking cached extractions against source resumes…"):
                evaluate_workspace(RAW_DIR, LLM_CACHE_DIR, out_dir, gold_dir=GOLD_DIR, log=lambda _: None)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            st.error(f"Evaluation could not complete: {exc}")
        else:
            st.rerun()

    last_parse = payload["meta"].get("evaluation", {})
    if last_parse.get("status") == "failed":
        st.warning(f"Evaluation during the last parse failed: {last_parse.get('error', 'Unknown error')}. "
                   "Any report below is from its displayed timestamp.")
    summary_file = out_dir / "summary.json"
    if not summary_file.exists():
        st.info("No evaluation report yet. Parse resumes or run evaluation to check existing caches.")
        return
    try:
        summary = json.loads(summary_file.read_text(encoding="utf-8"))
        findings = json.loads((out_dir / "findings.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        st.error(f"Could not read the evaluation report: {exc}")
        return

    st.caption(f"Report generated: {summary.get('generated_at', 'unknown')} · "
               f"Review date: {summary.get('generated_for', 'unknown')}")
    a, b, c = st.columns(3)
    a.metric("Resumes evaluated", f"{summary['resumes']} / {summary.get('files_seen', summary['resumes'])}")
    b.metric("Review findings", summary["findings"])
    c.metric("Resumes with gold scores", summary.get("gold_scored_resumes", 0))
    if not summary.get("gold"):
        st.info("Extraction accuracy has not been measured against matching human labels.")
    else:
        st.dataframe([{"Field / metric": field, **values} for field, values in summary["gold"].items()],
                     hide_index=True, width="stretch")
    grader = summary["grader_self_test"]
    st.caption(f"Grader self-test: {grader.get('status', 'unknown')} "
               "(checks the scoring code, not extraction accuracy).")
    for title, key in (("Skipped sources", "skipped"), ("Skipped labels", "gold_skipped"),
                       ("Skipped comparison caches", "comparison_skipped")):
        if summary.get(key):
            with st.expander(f"{title} ({len(summary[key])})"):
                st.dataframe(summary[key], hide_index=True, width="stretch")
    if findings:
        with st.expander("Review findings and source evidence"):
            st.dataframe(findings, hide_index=True, width="stretch")
    else:
        st.caption("No review findings in the evaluated subset; skipped sources remain unchecked.")
    # The report writer replaces empty files too, so these downloads never retain old rows.
    for name in ("summary.json", "findings.csv", "findings.json", "scores.csv", "agreement.csv"):
        path = out_dir / name
        if path.exists():
            st.download_button(f"Download {name}", path.read_bytes(), file_name=name,
                               mime="application/json" if path.suffix == ".json" else "text/csv",
                               key=f"evaluation_download_{name}")


def main() -> None:
    st.set_page_config(page_title="BD Talent · Candidate Search", page_icon="◈", layout="wide")
    st.markdown("""<style>
        .stApp {background:#f9f9f7;color:#0b0b0b}
        [data-testid="stHeader"] {background:transparent;height:0}
        .block-container {max-width:1600px;padding:1rem 1.25rem 2rem}
        [data-testid="stToolbar"] {right:1rem}
        [data-testid="stMetric"] {background:#fcfcfb;border:1px solid #e1e0d9;border-radius:12px;padding:12px 14px}
        [data-testid="stMetricLabel"] {color:#52514e}
        [data-testid="stMetricValue"] {font-size:28px}
        button[data-baseweb="tab"] {font-size:14px}
        [data-testid="stTabs"] [data-baseweb="tab-highlight"] {background:#2a78d6}
        iframe {border:1px solid #e1e0d9;border-radius:12px;background:#f9f9f7}
        h3 {font-size:20px!important}
    </style>""", unsafe_allow_html=True)
    try:
        payload = load_workspace(PROCESSED_DIR)
        html = render(**payload)
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"Could not load the candidate workspace: {exc}")
        st.stop()
    logo, title, action = st.columns([0.6, 6.4, 2], vertical_alignment="center")
    logo.image(str(BRAND_LOGO), width=56)
    title.markdown("**BD Talent workspace**")
    title.caption("Candidate search, resume evidence, and data quality in one place.")
    action.download_button("Download dashboard", html, file_name="candidate_dashboard.html", mime="text/html")
    dashboard_tab, instructions_tab, library_tab, future_tab = st.tabs(
        ["Candidate dashboard", "Instructions", "Resume library", "Planned improvements"])
    with dashboard_tab:
        if hasattr(st, "iframe"):
            st.iframe(html, height=1050, alt="Interactive candidate search and data quality dashboard")
        else:  # Streamlit releases compatible with Python 3.10.
            from streamlit.components.v1 import html as embed_html
            embed_html(html, height=1050, scrolling=True)
    with instructions_tab:
        primary, stronger = _instructions()
    with library_tab:
        _library(payload, primary, stronger)
    with future_tab:
        _features_to_come()


if __name__ == "__main__":
    main()
