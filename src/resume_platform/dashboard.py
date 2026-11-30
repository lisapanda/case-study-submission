"""Render the shared dashboard template from the canonical saved snapshot."""

from __future__ import annotations

import json
from base64 import b64encode
from datetime import datetime, timezone
from pathlib import Path

from .config import BRAND_LOGO, REFERENCE_DASHBOARD
from .export import atomic_write, export_contents


def load_workspace(out_dir: Path) -> dict:
    """Read a snapshot without creating files; a new workspace starts empty."""
    path = out_dir / "candidates.json"
    if not path.exists():
        return {"candidates": [], "issues": [], "meta": {}}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("candidates"), list):
        raise ValueError("Candidate store uses an older format. Import the supplied dashboard before opening this workspace.")
    issues = payload.get("issues")
    # Older snapshots stored issues separately; newer ones commit them together.
    if issues is None:
        issue_file = out_dir / "data_issues.json"
        issues = json.loads(issue_file.read_text(encoding="utf-8")) if issue_file.exists() else []
    return {"candidates": payload["candidates"], "issues": issues, "meta": payload.get("meta", {})}


def render(candidates: list[dict], issues: list[dict], meta: dict) -> str:
    """Embed a complete snapshot and downloads into the reusable HTML template."""
    meta = {"generated_at": datetime.now(timezone.utc).isoformat(), "documents": [], "parsed_by": [],
            "dataset": {}, **meta}
    meta["dataset"] = {"date_formats": [], "employer_collisions": [], "employer_spellings": {},
                       "name_lookalikes": [], **meta.get("dataset", {})}
    payload = {"meta": meta, "candidates": candidates, "issues": issues,
               "files": export_contents(candidates, issues, meta)}
    # A resume containing </script> must remain data inside the template script.
    data = json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c")
    template = REFERENCE_DASHBOARD.read_text(encoding="utf-8")
    if "__PAYLOAD__" not in template:
        raise ValueError("Dashboard template is missing its payload marker.")
    # Embed the logo so iframe views and downloaded HTML need no external assets.
    logo = "data:image/png;base64," + b64encode(BRAND_LOGO.read_bytes()).decode("ascii")
    return template.replace("__BRAND_LOGO__", logo, 1).replace("__PAYLOAD__", data, 1)


def build(path: Path, candidates: list[dict], issues: list[dict], meta: dict,
          exports: dict[str, Path] | None = None) -> Path:
    """Write the same HTML served by Streamlit; exports is a compatibility argument."""
    atomic_write(path, render(candidates, issues, meta))
    return path
