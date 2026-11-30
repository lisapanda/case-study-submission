"""Correctness evaluation: does each parsed record match its resume?

quality.py asks whether a record is internally consistent and usable; this module asks whether it is
right. The checks differ in what they need:

  reference-free, run on every parse    grounding, date_crosscheck, coverage, second_opinions
  reference-based, needs labels         score_against_gold, against a hand-labelled answer key in data/gold/
  comparative, needs a second run       agreement between two runs or two models on the same file

Reference-free findings are proxies: a finding means "look here", not "this is wrong". Only the answer
key measures accuracy, and it must be labelled from the source files, never copied from parsed records
(that would score the parser on how well it imitates itself).

    python -m resume_platform.evaluate                       # checks + grader self-test
    python -m resume_platform.evaluate --make-gold-template  # blank answer-key files + guide
    python -m resume_platform.evaluate --compare other/cache # agreement with a second run
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import unicodedata
from collections import Counter
from datetime import date, datetime, timezone
from pathlib import Path
from threading import RLock

from .config import EVALUATION_DIR, GOLD_DIR, LLM_CACHE_DIR, RAW_DIR
from .enrich import canonical_employer, enrich, month_index
from .export import atomic_write, csv_text, _join
from .extract import Document, discover, extract
from .llm import load_cached
from .taxonomy import DEGREE_RANK

# App-triggered evaluations share the same lock as pipeline-triggered evaluations.
_EVALUATION_LOCK = RLock()
SEVERITIES = ["high", "medium", "low", "info"]
STOPWORDS = {
    "the", "and", "for", "with", "from", "into", "across", "including", "over", "under", "per", "via", "its",
    "their", "his", "her", "this", "that", "was", "were", "has", "had", "are", "all", "each", "both", "than",
}


# ---------------------------------------------------------------- text helpers

def _fold(text: str | None) -> str:
    """Lowercase, strip accents, straighten quotes and dashes, collapse whitespace."""
    text = unicodedata.normalize("NFKD", text or "")
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.replace("’", "'").replace("‘", "'").replace("–", "-").replace("—", "-")
    return re.sub(r"\s+", " ", text).strip().lower()


def _squash(text: str | None) -> str:
    """Alphanumerics only, so punctuation, table pipes and line breaks never block a match."""
    return re.sub(r"[^a-z0-9]", "", _fold(text))


def _tokens(text: str | None) -> list[str]:
    return re.findall(r"[a-z0-9+#]+", _fold(text))


def _content_words(text: str | None) -> list[str]:
    return [t for t in _tokens(text) if len(t) > 2 and t not in STOPWORDS and not t.isdigit()]


def _numbers(text: str | None) -> list[str]:
    """Numbers as written, minus thousands separators: '200,000+' -> '200000', '$4.2bn' -> '4.2'."""
    found = re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", text or "")
    return [n.replace(",", "") for n in found]


def _digits(text: str | None) -> str:
    return re.sub(r"\D", "", text or "")


class Source:
    """The resume text in the forms the checks compare against."""

    def __init__(self, text: str):
        self.text = text
        self.lines = [line.strip() for line in text.splitlines() if line.strip()]
        self.squashed = _squash(text)
        self.tokens = set(_tokens(text))
        self.numbers = set(_numbers(text))

    def locate(self, value: str) -> tuple[str, float]:
        """'verbatim' if the value occurs ignoring case and punctuation, 'reworded' if at least 80% of its
        content words occur, else 'missing'. Returns the status and the share of words found."""
        if not _squash(value) or _squash(value) in self.squashed:
            return "verbatim", 1.0
        words = _content_words(value) or _tokens(value)
        share = sum(w in self.tokens for w in words) / len(words) if words else 0.0
        return ("reworded" if share >= 0.8 else "missing"), round(share, 2)


def _finding(check: str, c: dict, field: str, severity: str, title: str, value="", evidence="", detail="") -> dict:
    return {"check": check, "candidate": c["display_name"], "file": c["source_file"], "field": field,
            "severity": severity, "title": title, "value": "" if value is None else str(value),
            "evidence": evidence, "detail": detail}


# ---------------------------------------------------------------- 1. grounding

# Fields the LLM is told to copy as written. A copy that cannot be found in the resume is either
# invented or mangled; identity and firm names matter most because search and outreach rely on them.
IDENTITY_FIELDS = {"full_name", "contact.email", "experiences.employer", "education.institution"}


def _copied_values(x: dict):
    yield "full_name", x["full_name"]
    yield "preferred_name", x["preferred_name"]
    yield "contact.email", x["contact"]["email"]
    for r in x["experiences"]:
        for key in ("employer", "title", "location", "dates_raw"):
            yield f"experiences.{key}", r[key]
    for e in x["education"]:
        for key in ("institution", "degree", "grade"):
            yield f"education.{key}", e[key]
    for cert in x["certifications"]:
        yield "certifications.name", cert["name"]
    for lang in x["languages"]:
        yield "languages", lang["language"]
    for item in x["programming_languages"] + x["data_tools"]:
        yield "skills", item


def grounding(src: Source, c: dict, x: dict) -> tuple[list[dict], Counter]:
    """Copied values, phone digits, every number in a highlight and every evidence quote must be in the resume."""
    findings, stats = [], Counter()
    for field, value in _copied_values(x):
        if not value:
            continue
        status, share = src.locate(value)
        stats[status] += 1
        if status == "missing":
            findings.append(_finding("grounding", c, field, "high" if field in IDENTITY_FIELDS else "medium",
                                     "Value not found in the resume", value,
                                     detail=f"{share:.0%} of its words occur in the source text."))
        elif status == "reworded" and field in IDENTITY_FIELDS:
            findings.append(_finding("grounding", c, field, "info", "Value is reworded, not copied", value,
                                     detail="All key words occur, but not as one phrase."))

    # Phone numbers are compared on digits only: formatting differs between resume and record.
    phone = _digits(x["contact"]["phone"])
    if phone:
        stats["verbatim" if any(phone in _digits(line) for line in src.lines) else "missing"] += 1
        if not any(phone in _digits(line) for line in src.lines):
            findings.append(_finding("grounding", c, "contact.phone", "high", "Phone digits not found in the resume",
                                     x["contact"]["phone"]))

    # Highlights are paraphrased by design, so wording may change but figures may not: an invented
    # "340bps" or "$150M" is the most damaging kind of hallucination in a candidate profile.
    for r in x["experiences"]:
        for highlight in r["highlights"]:
            numbers = _numbers(highlight)
            stats["highlight_numbers"] += len(numbers)
            missing = [n for n in numbers if n not in src.numbers]
            stats["highlight_numbers_missing"] += len(missing)
            if missing:
                findings.append(_finding("grounding", c, "experiences.highlights", "high",
                                         "Figure in a highlight is not in the resume", highlight,
                                         detail=f"Not found: {', '.join(missing)} ({r['employer']})."))
            words = _content_words(highlight)
            share = sum(w in src.tokens for w in words) / len(words) if words else 1.0
            if share < 0.5:
                findings.append(_finding("grounding", c, "experiences.highlights", "low",
                                         "Highlight wording drifts far from the resume", highlight,
                                         detail=f"Only {share:.0%} of its words occur in the source text."))
    if x["stated_years_experience"] is not None:
        stated = f"{x['stated_years_experience']:g}"
        if stated not in src.numbers:
            findings.append(_finding("grounding", c, "stated_years_experience", "high",
                                     "Stated years are not in the resume", stated))

    # The LLM's own contradiction reports quote the resume; each quoted fragment must really be there.
    for inc in x["inconsistencies"]:
        evidence = inc["evidence"].replace("“", '"').replace("”", '"')
        # The schema requires verbatim text, but does not require quote delimiters.
        quotes = re.findall(r'"([^"]+)"', evidence) or [evidence]
        for quote in quotes:
            for fragment in re.split(r"\s*\.\.\.\s*|\s+/\s+", quote):
                if len(_squash(fragment)) < 4:
                    continue
                stats["evidence_fragments"] += 1
                if _squash(fragment) not in src.squashed:
                    stats["evidence_missing"] += 1
                    findings.append(_finding("grounding", c, "inconsistencies.evidence", "medium",
                                             "Evidence quote not found in the resume", fragment,
                                             detail=inc["description"]))
    return findings, stats


# ---------------------------------------------------------------- 2. independent date parser

# Month names are spelled out (not "mar..." prefixes) so words like "marketing 40%" never read as dates;
# "mayr" tolerates the "Mayr'23" typo. Two-digit years need an apostrophe ("Oct-'20", "May'23").
_MONTH = (r"(?P<month>jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|mayr?|june?|july?|aug(?:ust)?"
          r"|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?")
_POINT = re.compile(
    rf"\b{_MONTH}(?:\s*[-/.]?\s*(?P<year>\d{{4}})|\s*-?\s*'\s*(?P<yy>\d{{2}}))(?!\d)"   # June.2021, August/2021, May'23
    r"|\b(?P<season>summer|spring|fall|autumn|winter)\s+(?P<syear>\d{4})"            # Summer 2016 (year precision)
    r"|(?<!\d)(?P<bare>(?:19|20)\d{2})(?!\d)"                                        # 2016 - 2019
    r"|\b(?P<present>present|till date|till now|to date|current|now)\b"
)
_MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}


def _points(text: str) -> list[str]:
    """Date points in reading order as 'YYYY-MM', 'YYYY' or 'present'."""
    out = []
    for m in _POINT.finditer(_fold(text)):
        if m.group("month"):
            if m.group("year"):
                year = int(m.group("year"))
            else:
                yy = int(m.group("yy"))
                year = (2000 if yy < 40 else 1900) + yy
            out.append(f"{year:04d}-{_MONTHS[m.group('month')[:3]]:02d}")
        elif m.group("season"):
            out.append(m.group("syear"))
        elif m.group("bare"):
            out.append(m.group("bare"))
        else:
            out.append("present")
    return out


def parse_dates_raw(raw: str | None) -> dict:
    """Read a role's date text without the LLM. Returns {'ranges': [(start, end), ...], 'months': n}.

    Lists of stints ("Sep-'13, Dec-'13 & Nov-'14") and combined strings ("Summer 2016; Jul 2017 - Jul 2019")
    yield one range per part plus the overall span, so the LLM may legitimately pick any of them."""
    text = _fold(raw)
    result = {"ranges": [], "months": None}
    if not text:
        return result
    parts = [p for p in re.split(r"[;,&]| and ", text) if _points(p)]
    for part in parts:
        pts = _points(part)
        end = "present" if "since" in part and len(pts) == 1 else pts[-1]
        result["ranges"].append((pts[0], end))
    all_points = _points(text)
    if all_points:
        end = "present" if "since" in text and len(all_points) == 1 else all_points[-1]
        result["ranges"].append((all_points[0], end))
    else:                                                    # "8 years 10 months", "(8 weeks)"
        years = re.search(r"(\d+)\s*years?", text)
        months = re.search(r"(\d+)\s*months?", text)
        weeks = re.search(r"(\d+)\s*weeks?", text)
        if years or months:
            result["months"] = (int(years.group(1)) * 12 if years else 0) + (int(months.group(1)) if months else 0)
        elif weeks:
            result["months"] = round(int(weeks.group(1)) / 4.345)
    return result


def _point_index(value: str) -> tuple[int, bool] | None:
    """('YYYY-MM' | 'YYYY') -> (month index, year_only). 'present' is handled by the caller."""
    if re.fullmatch(r"\d{4}-\d{2}", value):
        return month_index(int(value[:4]), int(value[5:])), False
    if re.fullmatch(r"\d{4}", value):
        return month_index(int(value), 7), True
    return None


def _closeness(a: str | None, b: str | None) -> int:
    """0 = same, 1 = near (one month apart, or year-only vs a month in that year), 2 = different."""
    a, b = (a or "").lower(), (b or "").lower()
    if a == b:
        return 0
    if "present" in (a, b):
        return 2
    pa, pb = _point_index(a), _point_index(b)
    if not pa or not pb:
        return 2
    if pa[1] or pb[1]:
        return 1 if a[:4] == b[:4] else 2
    return 1 if abs(pa[0] - pb[0]) <= 1 else 2


def date_crosscheck(c: dict, x: dict) -> tuple[list[dict], Counter]:
    """Re-read every dates_raw with the parser above and compare with the LLM's start/end and durations."""
    findings, stats = [], Counter()
    for r in x["experiences"]:
        raw = r["dates_raw"]
        parsed = parse_dates_raw(raw)
        label = f"{r['employer']} ({raw})"
        if parsed["months"] is not None or (r["duration_months"] and not parsed["ranges"]):
            stats["durations"] += 1
            if parsed["months"] != r["duration_months"]:
                stats["different"] += 1
                findings.append(_finding("dates", c, "experiences.duration_months", "medium",
                                         "Duration disagrees with the original wording", r["duration_months"], raw,
                                         f"Parser reads {parsed['months']} months; record says {r['duration_months']}."))
            else:
                stats["same"] += 1
            continue
        if not parsed["ranges"]:
            if r["start"] or r["end"]:
                invented = not re.search(r"\d", raw or "")
                stats["unparsed"] += 1
                findings.append(_finding("dates", c, "experiences.start", "high" if invented else "info",
                                         "Record has dates the wording does not contain" if invented else
                                         "Parser could not read this date text", f"{r['start']} - {r['end']}", label))
            continue
        if not (r["start"] or r["end"]):
            stats["different"] += 1
            findings.append(_finding("dates", c, "experiences.start", "medium", "Dates in the wording were not normalized",
                                     "", label, f"Parser reads {parsed['ranges'][-1][0]} - {parsed['ranges'][-1][1]}."))
            continue
        best = min(max(_closeness(r["start"], s), _closeness(r["end"], e)) for s, e in parsed["ranges"])
        stats[["same", "near", "different"][best]] += 1
        if best:
            s, e = parsed["ranges"][-1]
            findings.append(_finding("dates", c, "experiences.start", "medium" if best == 2 else "info",
                                     "Normalized dates disagree with the original wording" if best == 2 else
                                     "Normalized dates are close but not identical",
                                     f"{r['start']} - {r['end']}", label, f"Parser reads {s} - {e}."))
    return findings, stats


# ---------------------------------------------------------------- 3. coverage

# Short lexicons of terms whose presence in the text should show up in the record. Matching is on word
# boundaries; "R" needs list context ("Python, R, SQL") and languages need a languages/proficiency context
# so "Chinese University of Hong Kong" is not read as a language.
PROGRAMMING = ["Python", "R", "SQL", "C++", "C#", "Java", "VBA", "MATLAB", "SAS", "Stata", "Scala", ".NET", "JavaScript"]
DATA_TOOLS = ["Bloomberg", "FactSet", "Capital IQ", "Reuters", "Refinitiv", "WIND", "Excel", "PitchBook", "Tableau"]
LANGUAGES = ["English", "Mandarin", "Cantonese", "Chinese", "Hindi", "Arabic", "French", "Spanish", "Portuguese",
             "German", "Japanese", "Korean", "Italian", "Russian"]
CERTIFICATIONS = ["CFA", "FRM", "CAIA", "CPA", "ACCA", "Series 7", "Series 79", "Series 86", "Series 87"]
DEGREES = {  # pattern in the text -> degree levels that count as covering it
    r"\bMBA\b": {"mba", "postgraduate_diploma"},
    r"\bPGDM\b": {"postgraduate_diploma", "mba"},
    r"M\.?B\.?B\.?S": {"medical"},
    r"\bPh\.?D\b": {"doctorate"},
    r"\bMaster|\bM\.?Sc\b|\bMCOM\b|M\.Tech|Ing[ée]nieur": {"master", "mba"},
    r"\bBachelor|\bB\.?S\.? in\b|\bBBA\b|\bB\.M\.S\b|\bB\.?A\.? in\b": {"bachelor"},
}
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*")
_PHONE = re.compile(r"(?<![\w.])\+?\(?\d[\d ().-]{6,}\d(?![\w])")
_YEAR_RANGE = re.compile(r"\s*(?:19|20)\d{2}\s*-\s*(?:19|20)\d{2}\s*")       # "2016 - 2019" is not a phone
CASE_SENSITIVE_TERMS = {"R", "WIND"}                                         # "wind" is also a sector word


def _term_regex(term: str) -> re.Pattern:
    if term == "R":
        return re.compile(r"(?:^|[,/(]\s*|\band\s+)R(?=\s*[,/)]|\s+and\b|\s*$)")
    pattern = r"(?<![A-Za-z0-9])" + re.escape(term) + r"(?![A-Za-z0-9])"
    return re.compile(pattern, 0 if term in CASE_SENSITIVE_TERMS else re.I)


_PROFICIENCY = r"(?:fluent|native|conversational|proficient|basic|intermediate)"


def _language_hit(term: str, lines: list[str]) -> str | None:
    """A language counts as stated when it sits under a 'Languages' heading (that line or the three after
    it, which covers two-column PDFs) or right next to a proficiency word ('Mandarin (fluent)', 'fluent in
    Portuguese'). Mere proximity to 'proficient' is not enough: 'German DRG' is a database."""
    name = re.compile(rf"(?<![A-Za-z]){re.escape(term)}(?![A-Za-z])")
    beside = re.compile(rf"{re.escape(term)}\W{{0,3}}{_PROFICIENCY}|{_PROFICIENCY}\W+(?:in\s+)?{re.escape(term)}", re.I)
    heading = re.compile(r"\blanguages?\b", re.I)
    for i, line in enumerate(lines):
        if name.search(line) and (beside.search(line) or any(heading.search(l) for l in lines[max(0, i - 3):i + 1])):
            return line
    return None


def _activity_overlap(line: str, x: dict) -> bool:
    """A dated line about a club or award is covered by an activity sharing three content words with it."""
    words = set(_content_words(line))
    return any(len(words & set(_content_words(a))) >= 3 for a in x["activities"])


def _range_covered(start: str, end: str, x: dict, as_of: str) -> bool:
    """A date range counts as covered by a role with the same start and end (within a month), a degree
    spanning the same years, or an activity that names both its start year and its end year (or
    'present'). Matching only one year is too loose: a 2017 graduation must not 'cover' a 2017-2018 job."""
    def idx(v: str) -> int | None:
        if v == "present":
            return month_index(int(as_of[:4]), int(as_of[5:7]))
        p = _point_index(v)
        return p[0] if p else None

    s, e = idx(start), idx(end)
    for r in x["experiences"]:
        rs = idx(r["start"]) if r["start"] else None
        re_ = idx(r["end"].lower()) if r["end"] else None
        if s is not None and e is not None and rs is not None and re_ is not None and abs(rs - s) <= 1 and abs(re_ - e) <= 1:
            return True
        if _closeness(r["start"], start) <= 1 and _closeness(r["end"], end) <= 1:
            return True
    first, last = start[:4], ("present" if end == "present" else end[:4])
    for edu in x["education"]:
        if edu["start_year"] and edu["end_year"] and str(edu["start_year"]) == first and str(edu["end_year"]) == last:
            return True
    for activity in x["activities"]:
        if first in activity and last in activity.lower():
            return True
    return False


def coverage(src: Source, c: dict, x: dict) -> tuple[list[dict], Counter]:
    """Things the resume contains that the record should have captured."""
    findings, stats = [], Counter()

    # Contacts: every email and phone-like string in the text should be the one in the record.
    email = (x["contact"]["email"] or "").lower()
    for found in sorted({m.lower() for m in _EMAIL.findall(src.text)}):
        stats["contacts"] += 1
        if found != email:
            findings.append(_finding("coverage", c, "contact.email", "high", "Email in the resume is not in the record",
                                     found))
    phone = _digits(x["contact"]["phone"])
    for line in src.lines:
        if re.search(r"ISSN|ISBN", line, re.I):
            continue
        for found in _PHONE.findall(line):
            digits = _digits(found)
            if 8 <= len(digits) <= 15 and not _YEAR_RANGE.fullmatch(found):
                stats["contacts"] += 1
                if not phone or (digits not in phone and phone not in digits):
                    findings.append(_finding("coverage", c, "contact.phone", "high",
                                             "Phone-like number in the resume is not in the record", found, line))

    # Dated lines: a line with a date range that no role, degree or activity accounts for is a likely
    # missed role. Single dates are skipped (award years, test dates); ranges are what roles look like.
    # A line listing several stints ("Summer 2016; Jul 2017 - Jul 2019") is covered if its overall span
    # or every one of its parts is.
    for line in src.lines:
        ranges = parse_dates_raw(line)["ranges"]
        if not ranges or ranges[-1][0] == ranges[-1][1]:
            continue
        overall, parts = ranges[-1], ranges[:-1] or ranges
        stats["dated_lines"] += 1
        covered = (_activity_overlap(line, x) or _range_covered(overall[0], overall[1], x, c["as_of"])
                   or all(_range_covered(s, e, x, c["as_of"]) for s, e in parts))
        if covered:
            stats["dated_lines_covered"] += 1
        else:
            findings.append(_finding("coverage", c, "experiences", "medium", "Dated line not matched to any role or degree",
                                     f"{overall[0]} - {overall[1]}", line[:200]))

    # Lexicons: a term in the text but absent from the record is a possible omission.
    record_skills = " | ".join(x["programming_languages"] + x["data_tools"] + x["other_skills"]).lower()
    record_langs = {l["language"].lower() for l in x["languages"]}
    record_certs = " | ".join(f"{cert['name']} {cert['status'] or ''}" for cert in x["certifications"]).lower()
    def first_hit(term: str) -> str | None:
        regex = _term_regex(term)
        return next((line for line in src.lines if regex.search(line)), None)

    checks = [
        ("skills", PROGRAMMING + DATA_TOOLS, first_hit, lambda t: t.lower() in record_skills, "low"),
        ("languages", LANGUAGES, lambda t: _language_hit(t, src.lines),
         lambda t: t.lower() in record_langs or (t == "Chinese" and record_langs & {"mandarin", "cantonese"}), "low"),
        ("certifications", CERTIFICATIONS, first_hit,
         lambda t: t.lower() in record_certs or (t == "CFA" and x["cfa_status"] != "none"), "medium"),
    ]
    for field, terms, find, present, severity in checks:
        for term in terms:
            hit = find(term)
            if not hit:
                continue
            stats["lexicon_terms"] += 1
            if present(term):
                stats["lexicon_found"] += 1
            else:
                findings.append(_finding("coverage", c, field, severity, f"'{term}' appears in the resume but not in the record",
                                         term, hit[:200]))
    levels = {e["degree_level"] for e in x["education"]}
    for pattern, accepted in DEGREES.items():
        match = next((m for line in src.lines if (m := re.search(pattern, line))), None)
        if not match:
            continue
        stats["lexicon_terms"] += 1
        if levels & accepted:
            stats["lexicon_found"] += 1
        else:
            findings.append(_finding("coverage", c, "education", "medium", "Degree named in the resume has no education entry",
                                     match.group(0), match.string[:200]))
    return findings, stats


# ---------------------------------------------------------------- 4. weak second opinions

QUANT_TERMS = r"quantitativ|systematic|backtest|factor model|multi-factor|algorithm|stochastic|monte carlo|pricing library|machine learning|statistical"
FUNDAMENTAL_TERMS = r"\bdcf\b|valuation|management (?:teams?|meetings?)|earnings|initiat|financial model|fundamental|due diligence|coverage of"


def second_opinions(src: Source, c: dict, x: dict) -> tuple[list[dict], Counter]:
    """Cheap independent signals that should agree with the LLM's classifications. Disagreement is a
    reason to review, not proof of an error, so everything here is low severity."""
    findings, stats = [], Counter()

    def check(field: str, agree: bool, title: str, value, detail: str) -> None:
        stats["checked"] += 1
        if agree:
            stats["agree"] += 1
        else:
            findings.append(_finding("second_opinion", c, field, "low", title, value, detail=detail))

    # Phone country code vs where the candidate is based (+852 -> Hong Kong, +33 -> France).
    iso = {"United States": "US", "United Kingdom": "GB", "France": "FR", "Hong Kong": "HK", "India": "IN",
           "China": "CN", "Brazil": "BR", "Morocco": "MA"}
    phone_country = c["phone_check"].get("country")
    if phone_country and c["phone_check"]["status"] == "valid":
        check("base_locations", phone_country in {iso.get(b) for b in c["base_countries"]},
              "Phone country differs from where the candidate is based", phone_country,
              f"Based in {', '.join(c['base_countries'])}.")

    # CFA: 'CFA' after the name or 'charterholder' in the text means charterholder; Level III alone does not.
    text = _fold(src.text)
    if "CFA" in x["post_nominals"] or "charterholder" in text:
        check("cfa_status", x["cfa_status"] == "charterholder", "Text says charterholder; record disagrees",
              x["cfa_status"], "Found 'CFA' after the name or the word 'charterholder'.")
    elif re.search(r"cfa[^.]{0,40}level (?:iii|3)|level (?:iii|3)[^.]{0,40}cfa", text):
        check("cfa_status", x["cfa_status"] == "level_3_passed", "Text says CFA Level III; record disagrees",
              x["cfa_status"], "Level III mentioned without a charter.")

    # Approach: a keyword count is a crude classifier, but a strong lean the other way is worth a look.
    quant, fundamental = len(re.findall(QUANT_TERMS, text)), len(re.findall(FUNDAMENTAL_TERMS, text))
    if quant >= 4 and quant >= 2 * fundamental:
        check("primary_approach", x["primary_approach"] in ("systematic", "both"), "Text reads as quant; record says otherwise",
              x["primary_approach"], f"{quant} quant terms vs {fundamental} fundamental terms.")
    elif fundamental >= 4 and fundamental >= 2 * quant:
        check("primary_approach", x["primary_approach"] in ("fundamental", "both"),
              "Text reads as fundamental; record says otherwise", x["primary_approach"],
              f"{fundamental} fundamental terms vs {quant} quant terms.")

    for r in x["experiences"]:
        title = _fold(r["title"])
        # Titles that say intern/summer should not be counted as full-time experience.
        if re.search(r"\bintern(?:ship)?\b|\bsummer\b", title):          # not "Internet"
            check("experiences.employment_type", r["employment_type"] in ("internship", "project"),
                  "Intern or summer title recorded as a regular role", r["employment_type"], r["title"])
        # Research titles at brokers and banks are sell-side; analysts at funds are buy-side.
        if re.search(r"equity research|research analyst", title) and r["employer_type"] in ("broker_research", "investment_bank"):
            check("experiences.role_function", r["role_function"] == "sell_side_research",
                  "Research role at a broker or bank not classed as sell-side", r["role_function"], r["employer"])
        if r["employer_type"] in ("hedge_fund", "multi_manager_hedge_fund", "asset_manager") and r["role_function"] == "sell_side_research":
            check("experiences.role_function", False, "Role at a fund classed as sell-side", r["role_function"], r["employer"])

    # Current role: 'Present' / 'till date' / 'Since' in the text should match a role ending 'present'.
    says_present = bool(re.search(r"\b(present|till date|till now|since)\b", text))
    has_present = any((r["end"] or "").lower() == "present" for r in x["experiences"])
    if says_present or has_present:
        check("experiences.end", says_present == has_present, "Current-role signal in the text and record disagree",
              "present" if has_present else "no current role",
              "The text says Present/Since." if says_present else "No Present/Since wording in the text.")
    return findings, stats


# ---------------------------------------------------------------- 5. answer key

GOLD_FIELDS = {
    "full_name": "Name as written, without Dr./CFA and without a nickname.",
    "email": "Exactly as written, even if malformed; empty string if absent.",
    "phone": "As written; compared on digits only; empty string if absent.",
    "base_country": "Country the candidate is based in now (address or current job), e.g. 'United States'.",
    "current_employer": "Employer of the role marked Present / till date / Since; empty string if none.",
    "current_title": "Title of that role, as written.",
    "current_side": "Buy-side, Sell-side, Other or No current role.",
    "primary_approach": "fundamental, systematic or both.",
    "primary_sectors": "List of main sectors, using the taxonomy names (Healthcare, Technology, ...).",
    "cfa_status": "charterholder, level_3_passed, level_2_passed, level_1_passed, candidate or none.",
    "highest_degree_level": "bachelor, master, mba, postgraduate_diploma, medical, doctorate.",
    "languages": "Only languages the resume lists.",
    "programming_languages": "e.g. Python, R, SQL, C++, VBA.",
    "total_years": "Full-time years to the resume date, overlaps counted once (optional; it is laborious).",
}
ROLE_FIELDS = ["employer", "title", "start", "end", "employment_type"]


def _norm_name(value) -> str:
    return _squash(value)


def _set_scores(gold: list, pred: list) -> dict:
    g, p = {_fold(v) for v in gold or []}, {_fold(v) for v in pred or []}
    tp = len(g & p)
    precision = tp / len(p) if p else (1.0 if not g else 0.0)
    recall = tp / len(g) if g else (1.0 if not p else 0.0)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": round(precision, 3), "recall": round(recall, 3), "f1": round(f1, 3)}


def _same_employer(a: str | None, b: str | None) -> float:
    if not a or not b:
        return 0.0
    ca, cb = canonical_employer(a)[0], canonical_employer(b)[0]
    return 1.0 if _squash(ca) == _squash(cb) else difflib.SequenceMatcher(None, _squash(ca), _squash(cb)).ratio()


def _align(gold_items: list[dict], pred_items: list[dict], key: str,
           tie_keys: tuple[str, ...] = ("start", "end", "title")) -> list[tuple[int, int]]:
    """Greedy one-to-one alignment on firm/school similarity (>= 0.75), with matching dates or titles
    breaking ties, so two roles at the same firm (or two degrees at the same school) pair up correctly."""
    pairs = []
    for i, g in enumerate(gold_items):
        for j, p in enumerate(pred_items):
            sim = _same_employer(g.get(key), p.get(key))
            if sim >= 0.75:
                bonus = sum(0.1 for k in tie_keys if _fold(str(g.get(k) or "")) == _fold(str(p.get(k) or "")))
                pairs.append((sim + bonus, i, j))
    used_g, used_p, matched = set(), set(), []
    for _, i, j in sorted(pairs, reverse=True):
        if i not in used_g and j not in used_p:
            used_g.add(i)
            used_p.add(j)
            matched.append((i, j))
    return matched


def _title_match(a, b) -> float:
    ta, tb = set(_content_words(a)), set(_content_words(b))
    return 1.0 if ta == tb else (len(ta & tb) / len(ta | tb) if ta | tb else 1.0)


def score_against_gold(c: dict, x: dict, gold: dict) -> list[dict]:
    """One row per labelled field: gold value, predicted value, score in [0, 1]. Unlabelled (null) fields
    are skipped, so the key can be filled in gradually."""
    labels = gold.get("fields", {})
    pred = {
        "full_name": x["full_name"], "email": x["contact"]["email"], "phone": x["contact"]["phone"],
        "base_country": c["base_countries"], "current_employer": c["current_employer"],
        "current_title": c["current_title"], "current_side": c["current_side"],
        "primary_approach": x["primary_approach"], "primary_sectors": x["primary_sectors"],
        "cfa_status": x["cfa_status"],
        "highest_degree_level": next((k for k, v in {"bachelor": "Bachelor's", "master": "Master's", "mba": "MBA",
                                                     "postgraduate_diploma": "MBA-equivalent diploma (PGDM)",
                                                     "medical": "Medical degree", "doctorate": "Doctorate"}.items()
                                      if v == c["highest_degree"]), None),
        "languages": [l["language"] for l in x["languages"]], "programming_languages": x["programming_languages"],
        "total_years": c["total_years"],
    }
    rows = []

    def row(field, g, p, score, metric="match"):
        rows.append({"candidate": c["display_name"], "file": c["source_file"], "field": field, "metric": metric,
                     "gold": json.dumps(g, ensure_ascii=False), "pred": json.dumps(p, ensure_ascii=False),
                     "score": round(float(score), 3)})

    for field, g in labels.items():
        if g is None or field not in pred:
            continue
        p = pred[field]
        if g == "":
            # Null means unlabelled; an explicit empty string tests for absence.
            row(field, g, p, p is None or p == "" or p == [])
        elif field in ("primary_sectors", "languages", "programming_languages"):
            for metric, value in _set_scores(g, p).items():
                row(field, g, p, value, metric)
        elif field == "phone":
            row(field, g, p, _digits(g) == _digits(p) and bool(_digits(g)))
        elif field == "base_country":
            row(field, g, p, _fold(g) in {_fold(v) for v in p})
        elif field == "current_employer":
            row(field, g, p, _same_employer(g, p) >= 0.95 if p else False)
        elif field == "current_title":
            row(field, g, p, _title_match(g, p) >= 0.8 if p else False)
        elif field == "total_years":
            row(field, g, p, abs(float(g) - float(p)) <= 0.5, "within_0.5y")
        elif field == "email":
            # Dots and plus-tags change addresses; name normalization loses them.
            row(field, g, p, str(g).strip() == str(p or "").strip())
        elif field == "full_name":
            row(field, g, p, _norm_name(g) == _norm_name(p))
        else:
            row(field, g, p, _fold(str(g)) == _fold(str(p)))

    # Roles: recall = gold roles found, precision = extracted roles that exist; attributes on matched pairs.
    gold_roles = gold.get("roles")
    if gold_roles is not None:
        matched = _align(gold_roles, x["experiences"], "employer")
        row("roles", len(gold_roles), len(x["experiences"]),
            len(matched) / len(gold_roles) if gold_roles else float(not x["experiences"]), "recall")
        row("roles", len(gold_roles), len(x["experiences"]),
            len(matched) / len(x["experiences"]) if x["experiences"] else float(not gold_roles), "precision")
        for i, j in matched:
            g, p = gold_roles[i], x["experiences"][j]
            for key in ROLE_FIELDS[1:]:
                if g.get(key) is None:
                    continue
                if g[key] == "":
                    score = p[key] is None or p[key] == ""
                elif key == "title":
                    score = _title_match(g[key], p[key]) >= 0.8
                elif key in ("start", "end"):
                    score = _closeness(g[key], p[key]) == 0
                else:
                    score = _fold(g[key]) == _fold(p[key])
                row(f"roles.{key}", g[key], p[key], score)
    gold_edu = gold.get("education")
    if gold_edu is not None:
        matched = _align(gold_edu, x["education"], "institution", tie_keys=("end_year", "degree_level"))
        row("education", len(gold_edu), len(x["education"]),
            len(matched) / len(gold_edu) if gold_edu else float(not x["education"]), "recall")
        row("education", len(gold_edu), len(x["education"]),
            len(matched) / len(x["education"]) if x["education"] else float(not gold_edu), "precision")
        for i, j in matched:
            g, p = gold_edu[i], x["education"][j]
            for key in ("degree_level", "end_year"):
                if g.get(key) is not None:
                    score = (p[key] is None or p[key] == "") if g[key] == "" else str(g[key]).lower() == str(p[key]).lower()
                    row(f"education.{key}", g[key], p[key], score)
    return rows


def oracle_gold(c: dict, x: dict) -> dict:
    """A 'perfect' key built from the record itself. Only for testing the grader (must score 100%);
    never use it as an answer key."""
    degrees = [e for e in x["education"] if e["degree_level"] not in ("secondary", "other")]
    level = max(degrees, key=lambda e: DEGREE_RANK.get(e["degree_level"], 0))["degree_level"] if degrees else None
    return {
        "fields": {
            "full_name": x["full_name"], "email": x["contact"]["email"], "phone": x["contact"]["phone"],
            "base_country": c["base_countries"][0] if c["base_countries"] else None,
            "current_employer": c["current_employer"], "current_title": c["current_title"], "current_side": c["current_side"],
            "primary_approach": x["primary_approach"], "primary_sectors": x["primary_sectors"], "cfa_status": x["cfa_status"],
            "highest_degree_level": level, "languages": [l["language"] for l in x["languages"]],
            "programming_languages": x["programming_languages"], "total_years": c["total_years"],
        },
        "roles": [{k: r[k] for k in ROLE_FIELDS} for r in x["experiences"]],
        "education": [{"institution": e["institution"], "degree_level": e["degree_level"], "end_year": e["end_year"]}
                      for e in x["education"]],
    }


def null_record(x: dict) -> dict:
    """An empty extraction of the same shape, for the other half of the grader self-test (must score ~0%)."""
    empty = json.loads(json.dumps(x))
    for key, value in empty.items():
        empty[key] = [] if isinstance(value, list) else (None if not isinstance(value, dict) else {k: None for k in value})
    empty.update(cfa_status="unknown", primary_approach="unknown", contact={"email": None, "phone": None, "linkedin": None})
    return empty


def self_test(records: list[tuple[dict, dict]]) -> dict:
    """Run the grader on the oracle and on empty records. A grader that does not give ~100% and ~0% is
    broken, whatever it says about the parser."""
    if not records:
        return {"oracle_mean": None, "null_mean": None, "rows": 0,
                "passed": None, "status": "not_run"}

    def mean(rows):
        return round(sum(r["score"] for r in rows) / len(rows), 3) if rows else None

    oracle, null = [], []
    for c, x in records:
        key = oracle_gold(c, x)
        oracle += score_against_gold(c, x, key)
        empty_c = {**c, "base_countries": [], "current_employer": None, "current_title": None,
                   "current_side": "unknown", "highest_degree": None, "total_years": -99}
        # An empty list in the key is correctly matched by an empty record, so those rows say nothing
        # about whether the grader can tell a wrong record from a right one.
        null_key = {**key, "roles": key["roles"] or None, "education": key["education"] or None}
        null += [r for r in score_against_gold(empty_c, null_record(x), null_key) if r["gold"] != "[]"]
    passed = mean(oracle) == 1.0 and (mean(null) or 0) <= 0.1
    return {"oracle_mean": mean(oracle), "null_mean": mean(null), "rows": len(oracle),
            "passed": passed, "status": "passed" if passed else "failed"}


def make_gold_template(gold_dir: Path, records: list[tuple[dict, dict]]) -> list[Path]:
    """Blank answer-key files, one per resume, plus a labelling guide. Existing files are never overwritten."""
    gold_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for c, _ in records:
        # Keep same-stem PDF/Word files separate, and retain labels for old versions.
        path = gold_dir / f"{c['source_file']}.{c['document']['sha256'][:12]}.json"
        if path.exists():
            continue
        path.write_text(json.dumps({
            "source_file": c["source_file"], "sha256": c["document"]["sha256"], "labelled_by": "", "labelled_at": "",
            "fields": {k: None for k in GOLD_FIELDS},
            "roles": None, "education": None,
        }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        written.append(path)
    guide = gold_dir / "LABELLING_GUIDE.md"
    if not guide.exists():
        lines = ["# Labelling guide", "",
                 "Label from the original resume in the selected input directory (default: `data/raw/`).",
                 "Do not label from parsed records or the dashboard.",
                 "Leave a field `null` if you have not labelled it; it is then skipped, not scored.", "",
                 "Use an empty string for a labelled absent scalar, and [] for a labelled empty list.",
                 "Leave roles/education null until reviewed; [] means there are no such entries.", "",
                 "## fields", ""]
        lines += [f"- `{k}`: {v}" for k, v in GOLD_FIELDS.items()]
        lines += ["", "## roles", "",
                  "One object per job, internship or project, in resume order:",
                  '`{"employer": "...", "title": "...", "start": "YYYY-MM", "end": "YYYY-MM or present", '
                  '"employment_type": "full_time | internship | part_time | project"}`.',
                  "Use `YYYY` when only the year is given; leave dates empty when the resume gives only durations.", "",
                  "## education", "",
                  '`{"institution": "...", "degree_level": "...", "end_year": 2017}`; include school-leaving exams as `secondary`.']
        guide.write_text("\n".join(lines) + "\n", encoding="utf-8")
        written.append(guide)
    return written


# ---------------------------------------------------------------- 6. agreement between two runs

def agreement(x_a: dict, x_b: dict) -> dict[str, float]:
    """Field-by-field agreement between two extractions of the same file (two runs, efforts or models).
    Fields that disagree across runs are the ones not to trust without review."""
    def same(a, b) -> float:
        return float(_fold(json.dumps(a, sort_keys=True)) == _fold(json.dumps(b, sort_keys=True)))

    def jaccard(a, b) -> float:
        sa, sb = {_fold(v) for v in a}, {_fold(v) for v in b}
        return len(sa & sb) / len(sa | sb) if sa | sb else 1.0

    out = {
        "full_name": same(x_a["full_name"], x_b["full_name"]),
        "contact": same(x_a["contact"], x_b["contact"]),
        "cfa_status": same(x_a["cfa_status"], x_b["cfa_status"]),
        "primary_approach": same(x_a["primary_approach"], x_b["primary_approach"]),
        "primary_sectors": jaccard(x_a["primary_sectors"], x_b["primary_sectors"]),
        "languages": jaccard([l["language"] for l in x_a["languages"]], [l["language"] for l in x_b["languages"]]),
        "skills": jaccard(x_a["programming_languages"] + x_a["data_tools"], x_b["programming_languages"] + x_b["data_tools"]),
        "role_count": same(len(x_a["experiences"]), len(x_b["experiences"])),
    }
    matched = _align(x_a["experiences"], x_b["experiences"], "employer")
    role_count = max(len(x_a["experiences"]), len(x_b["experiences"]))
    out["roles_aligned"] = len(matched) / role_count if role_count else 1.0
    for key in ("start", "end", "role_function", "employment_type"):
        if matched:
            out[f"roles.{key}"] = sum(_fold(str(x_a["experiences"][i][key])) == _fold(str(x_b["experiences"][j][key]))
                                      for i, j in matched) / len(matched)
    return {k: round(v, 3) for k, v in out.items()}


# ---------------------------------------------------------------- runner

def _write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    """Replace even empty reports, escape formulas, and keep every optional column."""
    fields = list(dict.fromkeys(columns + [key for row in rows for key in row]))
    atomic_write(path, csv_text(fields, [[_join(row.get(key)) for key in fields] for row in rows]))


def run(input_dir: Path = RAW_DIR, cache_dir: Path = LLM_CACHE_DIR, out_dir: Path = EVALUATION_DIR,
        *, gold_dir: Path | None = GOLD_DIR, compare_dir: Path | None = None,
        make_template: bool = False, today: date | None = None,
        documents: list[Document] | None = None, log=print) -> dict:
    """Evaluate matching validated caches without model calls or changing saved profiles.

    The pipeline supplies already-extracted documents to avoid reading each file twice.
    Missing/corrupt caches and unreadable sources are reported as skipped, never as passes.
    """
    with _EVALUATION_LOCK:
        return _run(input_dir, cache_dir, out_dir, gold_dir=gold_dir, compare_dir=compare_dir,
                    make_template=make_template, today=today or date.today(), documents=documents, log=log)


def _run(input_dir, cache_dir, out_dir, *, gold_dir, compare_dir, make_template, today, documents, log):
    if documents is None:
        documents = [extract(path, today) for path in discover(input_dir)] if input_dir.exists() else []
    records, sources, skipped = [], {}, []
    for doc in documents:
        try:
            if doc.error:
                raise ValueError(doc.error)
            entry = load_cached(cache_dir, doc.sha256)
            if not entry:
                raise ValueError("No matching validated cache; parse this file first.")
            if not doc.search_text.strip():
                raise ValueError("No readable source text for reference-free checks.")
            c = enrich(entry, doc.to_dict(), today)
            c["document"] = {"sha256": doc.sha256}
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            skipped.append({"file": doc.file, "reason": str(exc)})
            log(f"  skipped {doc.file}: {exc}")
            continue
        records.append((c, entry["extraction"]))
        sources[c["id"]] = Source(doc.search_text)
    log(f"Evaluating {len(records)} parsed resumes")

    if make_template and gold_dir:
        for p in make_gold_template(gold_dir, records):
            log(f"  wrote {p}")

    checks = {
        "grounding": lambda c, x: grounding(sources[c["id"]], c, x),
        "dates": date_crosscheck,
        "coverage": lambda c, x: coverage(sources[c["id"]], c, x),
        "second_opinion": lambda c, x: second_opinions(sources[c["id"]], c, x),
    }
    findings, stats = [], {}
    for name, check in checks.items():
        total = Counter()
        for c, x in records:
            found, counts = check(c, x)
            findings += found
            total.update(counts)
        stats[name] = dict(total)
    findings.sort(key=lambda f: (SEVERITIES.index(f["severity"]), f["check"], f["candidate"]))

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "generated_for": today.isoformat(), "resumes": len(records), "findings": len(findings),
        "files_seen": len(documents), "skipped": skipped,
        "evaluated_files": [{"file": c["source_file"], "sha256": c["document"]["sha256"]} for c, _ in records],
        "by_severity": dict(Counter(f["severity"] for f in findings)),
        "by_check": dict(Counter(f["check"] for f in findings)),
        "stats": stats, "grader_self_test": self_test(records),
    }

    # Answer key: only files with at least one labelled field count.
    scores, gold_skipped = [], []
    if gold_dir and gold_dir.exists():
        by_file = {c["source_file"]: (c, x) for c, x in records}
        for path in sorted(gold_dir.glob("*.json")):
            try:
                gold = json.loads(path.read_text(encoding="utf-8"))
                labelled = (any(v is not None for v in gold.get("fields", {}).values())
                            or gold.get("roles") is not None or gold.get("education") is not None)
                if not labelled:
                    continue
                if gold.get("source_file") not in by_file:
                    raise ValueError("No evaluated source matches this label file.")
                c, x = by_file[gold["source_file"]]
                if gold.get("sha256") and gold["sha256"] != c["document"]["sha256"]:
                    raise ValueError("Labels refer to a different version of the source file.")
                scores += score_against_gold(c, x, gold)
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                gold_skipped.append({"file": path.name, "reason": str(exc)})
                log(f"  skipped labels {path.name}: {exc}")
        if scores:
            per_field = {}
            for r in scores:
                key = f"{r['field']}:{r['metric']}"
                per_field.setdefault(key, []).append(r["score"])
            summary["gold"] = {k: {"n": len(v), "mean": round(sum(v) / len(v), 3), "correct": sum(1 for s in v if s >= 1.0)}
                               for k, v in sorted(per_field.items())}
    summary["gold_skipped"] = gold_skipped
    summary["gold_scored_resumes"] = len({row["file"] for row in scores})

    # Agreement with a second cache (another run, effort level or model) for the same files.
    rows, comparison_skipped = [], []
    if compare_dir:
        for c, x in records:
            try:
                other = load_cached(compare_dir, c["document"]["sha256"])
                if not other:
                    raise ValueError("No matching validated comparison cache.")
                rows.append({"candidate": c["display_name"], "file": c["source_file"],
                             **agreement(x, other["extraction"])})
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                comparison_skipped.append({"file": c["source_file"], "reason": str(exc)})
        if rows:
            keys = sorted({k for row in rows for k in row if k not in {"candidate", "file"}})
            summary["agreement"] = {k: round(sum(r[k] for r in rows if k in r) / sum(1 for r in rows if k in r), 3)
                                    for k in keys if any(k in r for r in rows)}
    summary["comparison_skipped"] = comparison_skipped
    summary["compared_resumes"] = len(rows)

    # Publish reports on every run so zero findings/labels cannot leave stale rows.
    # The summary is written last, after all of its supporting reports are complete.
    _write_csv(out_dir / "findings.csv", findings,
               ["check", "candidate", "file", "field", "severity", "title", "value", "evidence", "detail"])
    atomic_write(out_dir / "findings.json", json.dumps(findings, indent=2, ensure_ascii=False))
    _write_csv(out_dir / "scores.csv", scores, ["candidate", "file", "field", "metric", "gold", "pred", "score"])
    _write_csv(out_dir / "agreement.csv", rows, ["candidate", "file"])
    atomic_write(out_dir / "summary.json", json.dumps(summary, indent=2, ensure_ascii=False))
    _print_summary(summary, log)
    return {"findings": findings, "scores": scores, "agreement": rows, "summary": summary}


def _print_summary(summary: dict, log) -> None:
    """Keep evaluated coverage and missing accuracy evidence visible in CLI logs."""
    s = summary["stats"]
    g = s.get("grounding", {})
    copied = g.get("verbatim", 0) + g.get("reworded", 0) + g.get("missing", 0)
    d = s.get("dates", {})
    cov = s.get("coverage", {})
    so = s.get("second_opinion", {})
    test = summary["grader_self_test"]
    log(f"Grounding      {copied - g.get('missing', 0)}/{copied} copied values found; "
        f"{g.get('highlight_numbers', 0) - g.get('highlight_numbers_missing', 0)}/{g.get('highlight_numbers', 0)} highlight figures; "
        f"{g.get('evidence_fragments', 0) - g.get('evidence_missing', 0)}/{g.get('evidence_fragments', 0)} evidence quotes")
    log(f"Dates          {d.get('same', 0)} same, {d.get('near', 0)} near, {d.get('different', 0)} different, "
        f"{d.get('unparsed', 0)} unreadable")
    log(f"Coverage       {cov.get('dated_lines_covered', 0)}/{cov.get('dated_lines', 0)} dated lines matched; "
        f"{cov.get('lexicon_found', 0)}/{cov.get('lexicon_terms', 0)} lexicon terms captured")
    log(f"Second opinion {so.get('agree', 0)}/{so.get('checked', 0)} agree")
    log(f"Grader test    oracle {test['oracle_mean']}, null {test['null_mean']} -> {test['status']}")
    if "gold" in summary:
        log("Answer key     " + "; ".join(f"{k} {v['correct']}/{v['n']}" for k, v in summary["gold"].items()))
    else:
        log("Answer key     no matching labelled fields scored; accuracy is not measured")
    log(f"Evaluated      {summary['resumes']}/{summary['files_seen']} sources; {len(summary['skipped'])} skipped")
    log(f"Findings       {summary['findings']} " + str(summary["by_severity"]))


def main(argv: list[str] | None = None) -> None:
    """Expose the same offline evaluation used by the pipeline and Streamlit."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=RAW_DIR)
    parser.add_argument("--cache", type=Path, default=LLM_CACHE_DIR)
    parser.add_argument("--out", type=Path, default=EVALUATION_DIR)
    parser.add_argument("--gold", type=Path, default=GOLD_DIR)
    parser.add_argument("--compare", type=Path, default=None, help="cache directory of a second run or model")
    parser.add_argument("--make-gold-template", action="store_true", help="write blank answer-key files and a guide")
    parser.add_argument("--today", type=date.fromisoformat, default=None)
    args = parser.parse_args(argv)
    run(args.input, args.cache, args.out, gold_dir=args.gold, compare_dir=args.compare,
        make_template=args.make_gold_template, today=args.today)


if __name__ == "__main__":
    main()
