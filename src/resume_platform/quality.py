"""Data-quality checks. Every issue says what was found, the evidence, who found it and what the
pipeline does about it, so a reviewer can trust (or challenge) each filter value.

Sources: deterministic checks on the extracted text and enriched record, the LLM's own
`inconsistencies` list, extraction diagnostics, and a short file of manual review notes.
"""

from __future__ import annotations

import difflib
import re
from collections import defaultdict

from .taxonomy import GENERIC_NAME_TOKENS

SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2, "info": 3}
CN_MOBILE = re.compile(r"1[3-9]\d{9}")
SENSITIVE_PATTERNS = {
    "marital_status": r"marital\s+status",
    "date_of_birth": r"date\s+of\s+birth|\bDOB\b",
    "nationality": r"nationality",
    "religion": r"religion",
    "gender": r"\bgender\b",
}
SENSITIVE_LABELS = {
    "marital_status": "marital status", "date_of_birth": "date of birth", "age": "age", "nationality": "nationality",
    "photo": "a photo", "home_address": "a full home address", "gender": "gender", "religion": "religion",
}
STREET_RE = re.compile(r"\b\d{1,5}\s+[A-Z][a-z]+(?:\s[A-Z][a-z]+)*\s(?:St\.?|Street|Avenue|Ave\.?|Road|Rd\.?|Blvd|Lane|Drive)\b")
# Keywords that map an LLM-reported inconsistency onto a deterministic check, to avoid duplicates.
LLM_TOPICS = [
    ("email", r"\bemail\b"), ("phone_format", r"\bphone\b"), ("stated_years", r"\bclaims?\b.*\byears?\b"),
    ("agency_banner", r"\bbanner\b|\bagency\b"), ("duplicate_lines", r"\brepeated\b|\bsame bullet\b|appears twice"),
    ("employer_typo", r"misspelled|\btypo\b.*employer"),
]


def mask_person(name: str) -> str:
    """'Kim, Sammie' -> 'K., S.'; keeps the shape of metadata without republishing names."""
    return re.sub(r"([A-Za-z])[a-z]+", r"\1.", name)


class IssueLog:
    """Collect review evidence, then assign display IDs after severity sorting."""

    def __init__(self) -> None:
        self.items: list[dict] = []

    def add(self, *, candidate: dict | None, category: str, severity: str, title: str, detail: str = "",
            evidence: str = "", detected_by: str = "Automated check", handling: str = "", topic: str | None = None,
            file: str | None = None) -> None:
        self.items.append({
            "candidate_id": candidate["id"] if candidate else None,
            "candidate": candidate["display_name"] if candidate else "All files",
            "file": file or (candidate["source_file"] if candidate else None),
            "category": category, "severity": severity, "title": title, "detail": detail, "evidence": evidence,
            "detected_by": detected_by, "handling": handling, "topic": topic,
        })

    def has(self, candidate_id: str, topic: str) -> dict | None:
        """Find an unfinished issue so model evidence can augment the same topic."""
        return next((i for i in self.items if i["candidate_id"] == candidate_id and i["topic"] == topic), None)

    def finish(self) -> list[dict]:
        """Finalize once after all checks; internal merge topics are then removed."""
        self.items.sort(key=lambda i: (SEVERITY_ORDER[i["severity"]], i["candidate"] == "All files", i["candidate"],
                                       i["category"]))
        for n, item in enumerate(self.items, 1):
            item["id"] = f"DQ-{n:03d}"
            item.pop("topic", None)
        return self.items


def _norm_line(line: str) -> str:
    return re.sub(r"\s+", " ", line).strip().lower()


def _duplicate_lines(text: str, ignore: set[str]) -> list[str]:
    """Flag repeated substantial passages, ignoring headings and known banners."""
    lines = [_norm_line(l) for l in text.splitlines()]
    lines = [l for l in lines if len(l) >= 50 and len(l.split()) >= 6 and l not in ignore]
    dupes = []
    for i, a in enumerate(lines):
        for b in lines[i + 1:]:
            if a == b or a.startswith(b) or b.startswith(a):
                shorter = a if len(a) <= len(b) else b
                if shorter not in dupes:
                    dupes.append(shorter)
    return dupes


def _distinctive_tokens(name: str) -> set[str]:
    """Keep meaningful firm-name tokens for collision review, not automatic merging."""
    tokens = re.findall(r"[a-z]+", name.lower())
    return {t for t in tokens if t not in GENERIC_NAME_TOKENS and len(t) > 2}


def check_candidate(log: IssueLog, c: dict, doc: dict, x: dict) -> None:
    """Append issues using enriched facts, extraction diagnostics and model evidence.

    Checks describe uncertainty for human review; they do not rewrite the
    candidate's claims or use issue severity as a hiring recommendation.
    """
    diag = doc["diagnostics"]
    text = doc["text"]

    # ---- contact details
    if c["email_status"] == "invalid":
        log.add(candidate=c, category="Contact details", severity="high", title="Email address is malformed",
                detail="No domain suffix, so outreach would bounce.", evidence=c["email"], topic="email",
                handling="Kept as written and flagged; confirm the address before contacting.")
    if c["email_status"] == "missing" and c["phone_check"]["status"] == "missing":
        route = f"through {c['agency']}" if c["agency"] else "via LinkedIn or a referral"
        log.add(candidate=c, category="Contact details", severity="high", title="No contact details on the resume",
                detail="Neither an email address nor a phone number appears anywhere in the document.",
                handling=f"Candidate stays searchable; reach them {route}.", topic="no_contact")
    phone = c["phone_check"]
    if phone["status"] == "invalid":
        log.add(candidate=c, category="Contact details", severity="medium", title="Phone number is not valid",
                detail=f"Fails validation for its numbering plan ({phone.get('reason')}).", evidence=c["phone"],
                handling="Kept as written and flagged.", topic="phone")
    elif phone.get("note"):
        log.add(candidate=c, category="Contact details", severity="low", title="Phone number formatting is unusual",
                detail=f"{phone['note']}; it is valid as {phone.get('e164')}.", evidence=c["phone"],
                handling="Stored in E.164 form for dialling.", topic="phone_format")

    # ---- dates and experience
    for gap in c["gaps"]:
        severity = "medium" if gap["months"] >= 12 else "low"
        log.add(candidate=c, category="Dates & experience", severity=severity,
                title=f"{gap['months']}-month gap between roles",
                detail=f"No role from {gap['from']} to {gap['to']}, between {gap['after']} and {gap['before']}.",
                handling="Shown on the timeline; worth asking about at screening. Not used as a filter.", topic="gap")
    if c["current_status"] == "ended":
        log.add(candidate=c, category="Dates & experience", severity="medium", title="No current role listed",
                detail=f"The latest role ended {c['months_since_last_role']} months before the resume date "
                       f"({c['as_of'][:7]}).", topic="no_current",
                handling="Current employer left blank; candidate appears under 'No current role'.")
    if c["stated_years"] is not None and abs(c["stated_years"] - c["total_years"]) >= 2:
        log.add(candidate=c, category="Consistency", severity="medium",
                title="Stated experience disagrees with the dates",
                detail=f"The resume says {c['stated_years']:g} years; its dated roles add up to {c['total_years']} years.",
                handling="Filters use the computed figure; both are shown on the profile.", topic="stated_years")
    undated = [r for r in c["experiences"] if not r["dated"] and r["months"]]
    if undated and len(undated) == len(c["experiences"]):
        unplaced = [r["employer_canonical"] for r in c["experiences"]
                    if r["employment_type"] == "full_time" and not r["approximate"]]
        detail = "Every role gives a duration (e.g. '8 years 10 months') but no dates."
        if unplaced:
            detail += f" {len(unplaced)} early role(s) could not be placed: {', '.join(unplaced)}."
        log.add(candidate=c, category="Dates & experience", severity="medium", title="Roles have durations but no dates",
                detail=detail, topic="durations",
                handling="Years are summed from the durations. The timeline places roles back to back ending at the "
                         "resume date and marks them approximate.")
    year_only = [r for r in c["experiences"] if r["year_only"]]
    for r in year_only:
        log.add(candidate=c, category="Dates & experience", severity="info", title="Dates give only the year",
                detail=f"{r['employer']} is dated \"{r['dates_raw']}\".", topic="year_only",
                handling="Treated as mid-year for experience totals and as the year's edge when looking for gaps.")
    for e in x["education"]:
        if e["degree_level"] == "secondary" or not (e["start_year"] and e["end_year"]):
            continue
        edu_start, edu_end = e["start_year"] * 12 + 8, e["end_year"] * 12 + 5
        for r in c["experiences"]:
            if r["employment_type"] != "full_time" or not r["dated"]:
                continue
            start, end = r["start"], r["end"]
            s = int(start[:4]) * 12 + (int(start[5:7]) - 1 if len(start) > 4 else 6)
            en = (int(c["as_of"][:4]) * 12 + int(c["as_of"][5:7]) - 1) if end == "present" else \
                int(end[:4]) * 12 + (int(end[5:7]) - 1 if len(end) > 4 else 6)
            overlap = min(edu_end, en) - max(edu_start, s) + 1
            if overlap >= 6:
                log.add(candidate=c, category="Dates & experience", severity="info",
                        title="Studied while working full-time",
                        detail=f"{e['degree']} ({e['start_year']}-{e['end_year']}) overlaps the {r['title']} role "
                               f"at {r['employer']} ({r['dates_raw']}) by {overlap} months.",
                        handling="Probably part-time study; confirm. Both count normally.", topic="study_overlap")

    # ---- freshness and provenance
    if c["resume_age_months"] > 12:
        log.add(candidate=c, category="Provenance & freshness", severity="low",
                title=f"Resume is {c['resume_age_months']} months old",
                detail=f"Dated {c['as_of'][:7]} ({c['as_of_source']}). 'Present' is counted to that date, not today.",
                handling="Experience is computed to the resume date. Ask for an updated resume before outreach.",
                topic="stale")
    meta = doc["metadata"]
    if c["as_of_source"] == "date in file name" and meta.get("modified"):
        log.add(candidate=c, category="Provenance & freshness", severity="info",
                title="File name and document metadata disagree on the date",
                detail=f"File name says {c['as_of'][:7]}; metadata says {meta['modified'][:7]} (likely a later conversion).",
                handling="The file-name date is used as the resume date.", topic="as_of_conflict")
    name_tokens = set(re.findall(r"[a-z]+", (c["name"] or "").lower()))
    foreign = []
    for key in ("author", "last_modified_by", "title"):
        value = meta.get(key, "")
        tokens = set(re.findall(r"[a-z]+", value.lower())) - {"microsoft", "word", "resume", "docx", "cv", "v", "oct",
                                                              "college", "graduate", "dr"}
        if value and tokens and not tokens <= name_tokens:
            foreign.append(f"{key.replace('_', ' ')}: \"{mask_person(value)}\"")
    if foreign:
        log.add(candidate=c, category="Privacy & compliance", severity="low",
                title="Document metadata names someone other than the candidate",
                detail="Leftovers from the template's original owner or from an editor. Names are masked here.",
                evidence="; ".join(foreign), topic="metadata",
                handling="Never used for identity. Strip metadata before sharing the original file.")

    # ---- privacy
    found = set(c["sensitive_data_present"])
    for category, pattern in SENSITIVE_PATTERNS.items():
        if re.search(pattern, text, re.I):
            found.add(category)
    if STREET_RE.search(text):
        found.add("home_address")
    for category in sorted(found):
        protected = category != "home_address"
        log.add(candidate=c, category="Privacy & compliance", severity="medium" if protected else "low",
                title=f"Resume includes {SENSITIVE_LABELS.get(category, category)}",
                detail="A protected characteristic that must not influence selection." if protected else
                       "More personal data than the platform needs.",
                handling="Not extracted; not searchable or filterable." if protected else
                         "Only the city is kept; the street address is not stored.", topic=f"sensitive_{category}")

    # ---- extraction and layout
    if doc["format"] == "docx":
        boxes = " ".join(diag.get("textbox_text", [])).lower()
        body = "\n".join(l for l in text.splitlines() if l not in diag.get("textbox_text", [])).lower()
        if c["name"] and c["name"].lower() in boxes and c["name"].lower() not in body:
            log.add(candidate=c, category="Extraction & layout", severity="medium",
                    title="Candidate name exists only inside a text box",
                    detail="A paragraph-only reader (e.g. python-docx's document.paragraphs) returns no name.",
                    evidence=" / ".join(diag["textbox_text"]), topic="textbox_name",
                    handling="The extractor reads text boxes (skipping their duplicate VML copy).")
        if diag.get("tables"):
            log.add(candidate=c, category="Extraction & layout", severity="info",
                    title=f"Layout built from {diag['tables']} table(s)",
                    detail=f"{diag['table_rows_with_text']} table rows carry resume content.", topic="tables",
                    handling="Cells are read row by row in reading order and joined with ' | '.")
        artefacts = diag.get("naive_extraction_artefacts", [])
        if artefacts:
            phone_like = [a for a in artefacts if CN_MOBILE.search(a.lstrip("-"))]
            log.add(candidate=c, category="Extraction & layout",
                    severity="low" if phone_like else "info",
                    title="Drawing offsets would leak into naive text extraction",
                    detail=("Stripping XML tags glues shape coordinates into the text"
                            + (", producing a string that matches a mainland-China mobile number." if phone_like else ".")),
                    evidence=", ".join(artefacts), topic="artefacts",
                    handling="The extractor reads only text runs, so these numbers never reach the parser.")
        hidden = diag.get("hidden_text_runs", 0) + diag.get("white_text_runs", 0) + diag.get("tiny_font_runs", 0)
        if hidden:
            log.add(candidate=c, category="Extraction & layout", severity="high",
                    title="Hidden, white or tiny text found", topic="hidden",
                    detail=f"{hidden} run(s) with text that a reader would not see; a common prompt-injection vector.",
                    handling="Review before parsing; the LLM prompt also treats resume content as data only.")
    if doc["format"] == "pdf" and diag.get("unmapped_glyphs"):
        words = diag.get("words_with_unmapped_glyphs", [])
        log.add(candidate=c, category="Extraction & layout", severity="medium",
                title=f"{diag['unmapped_glyphs']} characters in the PDF text layer have no Unicode mapping",
                detail="The font's ligature glyphs ('ti', 'tf') have no character mapping, so keyword search on the raw "
                       "text misses words like 'quantitative'.", evidence=", ".join(words[:8]), topic="glyphs",
                handling="The LLM reads the rendered PDF instead; search text replaces the gaps with 'ti'.")
    if diag.get("likely_scanned"):
        log.add(candidate=c, category="Extraction & layout", severity="high", title="PDF looks scanned (no text layer)",
                handling="Send the page images to the model; add OCR for keyword search.", topic="scanned")

    if c["agency"]:
        banner_lines = [l for l in text.splitlines() if l.strip().lower() == c["agency"].lower()]
        log.add(candidate=c, category="Provenance & freshness", severity="medium" if banner_lines else "info",
                title=f"Submitted through an agency ({c['agency']})",
                detail=("The agency banner appears inside the body text "
                        f"({len(banner_lines)} times) and splits a sentence." if banner_lines else
                        "The agency is named on the resume."),
                evidence=" ... ".join(l.strip() for l in banner_lines[:1]), topic="agency_banner",
                handling="Recorded as the source, never as an employer. Check fee and ownership terms before "
                         "approaching directly.")
    ignore = {c["agency"].lower()} if c["agency"] else set()
    for line in _duplicate_lines(text, ignore):
        log.add(candidate=c, category="Consistency", severity="low", title="Repeated line in the resume",
                evidence=line[:160], topic="duplicate_lines",
                handling="Ignored for parsing; may signal copy-paste between roles.")

    # ---- fields that look alike but mean different things
    if c["covers_outside_base"]:
        outside = sorted(set(c["coverage_regions"]) - set(c["base_regions"]))
        log.add(candidate=c, category="Interpretation", severity="info",
                title="Covers markets outside where they are based",
                detail=f"Based in {', '.join(c['base_regions'])}; coverage includes {', '.join(outside)}.",
                handling="'Based in' and 'Covers' are separate filters, so a search for APAC coverage finds "
                         "candidates sitting in New York or London.", topic="coverage")

    # ---- entity resolution
    corrected = set()
    for r in c["experiences"]:
        if r["employer_match"].startswith("fuzzy") and r["employer"] not in corrected:
            corrected.add(r["employer"])
            log.add(candidate=c, category="Entity resolution", severity="low",
                    title=f"Employer name corrected: \"{r['employer']}\" -> {r['employer_canonical']}",
                    detail=f"Matched by spelling similarity, {r['employer_match']}.", topic="employer_typo",
                    handling="Original kept on the profile; the canonical name is used for search and counts.")

    # ---- what the LLM noticed (merged into a matching automated issue where one exists)
    for inc in x["inconsistencies"]:
        topic = next((t for t, pattern in LLM_TOPICS if re.search(pattern, inc["description"], re.I)), None)
        existing = log.has(c["id"], topic) if topic else None
        if existing:
            existing["detected_by"] = "Automated check + LLM review"
            if not existing["evidence"]:
                existing["evidence"] = inc["evidence"]
            continue
        log.add(candidate=c, category="Consistency", severity=inc.get("severity", "medium"),
                title=inc["description"], evidence=inc["evidence"], detected_by="LLM review",
                handling="Shown on the profile for a recruiter to check; values are kept as written.")


def check_dataset(log: IssueLog, candidates: list[dict], docs: dict[str, dict], notes: list[dict]) -> dict:
    """Cross-resume checks and dataset facts for the issues page."""
    # Employers that share a distinctive word but are different firms.
    by_token: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    curated_aliases = {"J.P. Morgan", "Goldman Sachs", "Morgan Stanley", "Credit Suisse", "BNP Paribas"}
    for c in candidates:
        for r in c["experiences"]:
            if r["employer_canonical"] in curated_aliases:
                continue
            for token in _distinctive_tokens(r["employer_canonical"]):
                by_token[token][r["employer_canonical"]].add(c["display_name"])
    collisions = []
    for token, firms in sorted(by_token.items()):
        if len(firms) >= 2:
            collisions.append({"token": token, "firms": {f: sorted(people) for f, people in firms.items()}})
            listing = "; ".join(f"{f} ({', '.join(sorted(p))})" for f, p in firms.items())
            log.add(candidate=None, category="Entity resolution", severity="medium",
                    title=f"{len(firms)} different employers are named \"{token.title()}...\"",
                    detail="Fuzzy matching on firm names would merge them into one firm.", evidence=listing,
                    handling="Kept separate: only legal suffixes are stripped. A firm registry (e.g. LEI) would "
                             "settle it at scale.")

    # Spellings that roll up to one firm.
    spellings: dict[str, set[str]] = defaultdict(set)
    for c in candidates:
        for r in c["experiences"]:
            spellings[r["employer_canonical"]].add(r["employer"])
    variants = {firm: sorted(s) for firm, s in spellings.items() if len(s) > 1}
    for firm, forms in sorted(variants.items()):
        if len(forms) >= 3:
            log.add(candidate=None, category="Entity resolution", severity="info",
                    title=f"{firm} is written {len(forms)} different ways", evidence="; ".join(forms),
                    handling="All roll up to one canonical employer for search and counts.")

    # Similar candidate names that are different people.
    lookalikes = []
    for i, a in enumerate(candidates):
        for b in candidates[i + 1:]:
            score = difflib.SequenceMatcher(None, a["name"].lower(), b["name"].lower()).ratio()
            shared = (set(a["employers"]) & set(b["employers"])) - {"J.P. Morgan", "Goldman Sachs"}
            same_contact = (a["email"] and a["email"] == b["email"]) or (a["phone"] and a["phone"] == b["phone"])
            if score >= 0.6 and not same_contact:
                lookalikes.append({"a": a["display_name"], "b": b["display_name"], "score": round(score, 2)})
                log.add(candidate=None, category="Entity resolution", severity="info",
                        title=f"Similar names require review: {a['name']} / {b['name']}",
                        detail=f"Name similarity {score:.2f}, but no shared email, phone"
                               + (" or employer." if not shared else "; shared employer " + ", ".join(shared) + "."),
                        handling="Records kept separate; verify contact details and work history before merging.")

    for note in notes:
        target = next((c for c in candidates if c["source_file"] == note["file"]), None)
        log.add(candidate=target, category=note["category"], severity=note["severity"], title=note["title"],
                detail=note.get("detail", ""), evidence=note.get("evidence", ""), detected_by="Manual review",
                handling=note.get("handling", ""), file=note["file"])

    # Date formats seen, as shapes ("May'23 to till date" -> "Mon'99 to till date").
    month = r"(?i)\b(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?"
    shapes: dict[str, list[str]] = defaultdict(list)
    for c in candidates:
        for r in c["experiences"]:
            raw = (r["dates_raw"] or "").strip()
            if not raw:
                continue
            shape = re.sub(r"\d", "9", re.sub(month, "Mon", raw.replace("’", "'").replace("‘", "'")))
            shape = re.sub(r"\s+", " ", shape)
            if raw not in shapes[shape]:
                shapes[shape].append(raw)
    hidden_total = sum(d["diagnostics"].get("hidden_text_runs", 0) + d["diagnostics"].get("white_text_runs", 0)
                       + d["diagnostics"].get("tiny_font_runs", 0) for d in docs.values())
    return {
        "employer_collisions": collisions,
        "employer_spellings": variants,
        "name_lookalikes": lookalikes,
        "date_formats": [{"shape": k, "examples": v} for k, v in sorted(shapes.items(), key=lambda kv: -len(kv[1]))],
        "hidden_text_runs": hidden_total,
    }
