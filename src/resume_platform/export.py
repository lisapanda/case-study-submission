"""JSON and CSV exports. JSON keeps the nested record; the CSVs are flat tables for Excel or pandas."""

from __future__ import annotations

import csv
import io
import json
import os
import tempfile
from pathlib import Path


def _join(value) -> str:
    """Flatten optional/list fields and make untrusted values safe as CSV cells."""
    if isinstance(value, list):
        value = "; ".join(str(v) for v in value)
    value = "" if value is None else str(value)
    # Resume text is untrusted. Prevent spreadsheet formula execution on export.
    return "'" + value if value.lstrip().startswith(("=", "+", "-", "@")) else value


# Each pair maps a stable export column name to the enriched profile field.
CANDIDATE_COLUMNS = [
    ("candidate_id", "id"), ("name", "display_name"), ("preferred_name", "preferred_name"), ("email", "email"),
    ("email_status", "email_status"), ("phone", "phone"), ("base_city", "base_city"),
    ("base_countries", "base_countries"), ("base_regions", "base_regions"), ("coverage_regions", "coverage_regions"),
    ("current_employer", "current_employer"), ("current_title", "current_title"), ("current_side", "current_side"),
    ("current_status", "current_status"), ("primary_approach", "primary_approach_label"), ("sectors", "sectors"),
    ("primary_sectors", "primary_sectors"), ("asset_classes", "asset_classes"), ("functions", "functions"),
    ("total_years", "total_years"), ("investment_years", "investment_years"), ("buy_side_years", "buy_side_years"),
    ("sell_side_years", "sell_side_years"), ("stated_years", "stated_years"), ("seniority", "seniority"),
    ("cfa_status", "cfa_label"), ("highest_degree", "highest_degree"), ("degree_types", "degree_types"),
    ("languages", "languages"), ("programming_languages", "programming_languages"), ("data_tools", "data_tools"),
    ("employers", "employers"), ("ex_millennium", "ex_millennium"), ("agency", "agency"),
    ("issue_count", "issue_count"), ("high_issues", "high_issues"), ("summary", "summary"),
    ("source_file", "source_file"), ("resume_date", "as_of"), ("parsed_by", "parsed_by"),
]
EXPERIENCE_COLUMNS = [
    "employer", "employer_canonical", "title", "location", "country", "start", "end", "dates_raw", "months",
    "employment_type", "role_function_label", "employer_type_label", "investment_approach", "sectors",
    "asset_classes", "coverage_regions", "highlights",
]
EDUCATION_COLUMNS = ["institution", "degree", "degree_level", "field", "location", "start_year", "end_year", "grade"]
ISSUE_COLUMNS = ["id", "severity", "category", "candidate", "file", "title", "detail", "evidence", "detected_by",
                 "handling"]


def atomic_write(path: Path, text: str) -> None:
    """Replace a file only after its complete contents have been written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent,
                                         prefix=f".{path.name}.", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(text)
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def csv_text(header: list[str], rows: list[list]) -> str:
    """Serialize prepared rows with a UTF-8 BOM for spreadsheet compatibility.

    Callers sanitize untrusted values with ``_join`` before supplying rows.
    """
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(header)
    writer.writerows(rows)
    return "\ufeff" + output.getvalue()


def export_contents(candidates: list[dict], issues: list[dict], extra: dict) -> dict[str, str]:
    """Generate the same exports for disk and dashboard downloads."""
    public = [{k: v for k, v in c.items() if k != "search_text"} for c in candidates]
    return {
        "candidates.json": json.dumps({"meta": extra, "candidates": public, "issues": issues}, indent=2, ensure_ascii=False),
        "candidates.csv": csv_text([col for col, _ in CANDIDATE_COLUMNS],
            [[_join(c.get(key)) for _, key in CANDIDATE_COLUMNS] for c in candidates]),
        "experiences.csv": csv_text(["candidate_id", "candidate"] + EXPERIENCE_COLUMNS,
            [[c["id"], _join(c["display_name"])] + [_join(r.get(col)) for col in EXPERIENCE_COLUMNS]
             for c in candidates for r in c["experiences"]]),
        "education.csv": csv_text(["candidate_id", "candidate"] + EDUCATION_COLUMNS,
            [[c["id"], _join(c["display_name"])] + [_join(e.get(col)) for col in EDUCATION_COLUMNS]
             for c in candidates for e in c["education"]]),
        "data_issues.csv": csv_text(ISSUE_COLUMNS, [[_join(i.get(col)) for col in ISSUE_COLUMNS] for i in issues]),
        "data_issues.json": json.dumps(issues, indent=2, ensure_ascii=False),
    }


def write_exports(out_dir: Path, candidates: list[dict], issues: list[dict], extra: dict) -> dict[str, Path]:
    """Write download tables and the internal snapshot, returning their file paths.

    Each replacement is atomic; the collection of files is not a transaction.
    Saving the canonical JSON last keeps its candidates and issues together.
    """
    contents = export_contents(candidates, issues, extra)
    # Internal storage retains source text for keyword search and evidence review.
    # Downloadable JSON is generated separately by export_contents without it.
    contents["candidates.json"] = json.dumps(
        {"meta": extra, "candidates": candidates, "issues": issues}, indent=2, ensure_ascii=False)
    paths = {name: out_dir / name for name in contents}
    # The canonical snapshot commits last and contains its own matching issue log.
    for name in [n for n in contents if n != "candidates.json"] + ["candidates.json"]:
        atomic_write(paths[name], contents[name])
    return paths
