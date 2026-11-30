"""Deterministic enrichment: everything derived from the LLM record is computed here, not by the LLM.

Dates are month indexes (year * 12 + month - 1). Ranges are inclusive of both end months, the
convention LinkedIn uses ("Jun 2021 - Sep 2023" is 28 months). "Present" resolves to the resume's
own as-of date, not today, so an old resume does not silently gain years.
"""

from __future__ import annotations

import difflib
import re
from datetime import date

import phonenumbers

from .taxonomy import (
    APPROACH_LABELS, BUY_SIDE_FUNCTIONS, CFA_LABELS, COUNTRY_REGION, DEGREE_LABELS, DEGREE_RANK, EMPLOYER_ALIASES,
    EMPLOYER_TYPE_LABELS, INVESTMENT_FUNCTIONS, ROLE_FUNCTION_LABELS, SELL_SIDE_FUNCTIONS, seniority_band,
)

EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
COUNTRY_ISO = {
    "United States": "US", "United Kingdom": "GB", "France": "FR", "Hong Kong": "HK", "India": "IN",
    "China": "CN", "Brazil": "BR", "Morocco": "MA", "Germany": "DE", "Singapore": "SG", "Japan": "JP",
}
LEGAL_SUFFIXES = re.compile(r"\b(pvt\.?|private|ltd\.?|limited|inc\.?|llc|llp|plc|co\.)$", re.I)
GAP_THRESHOLD_MONTHS = 6
STALE_AFTER_MONTHS = 12


# ---------------------------------------------------------------- dates

def month_index(year: int, month: int) -> int:
    """Map a calendar month to an integer for inclusive interval arithmetic."""
    return year * 12 + month - 1


def month_label(index: int) -> str:
    """Convert the internal month index to the timeline's YYYY-MM format."""
    return f"{index // 12:04d}-{index % 12 + 1:02d}"


def parse_point(value: str | None, as_of: int, *, generous: str | None = None) -> tuple[int | None, bool]:
    """Return (month index, year_only). Year-only values sit mid-year; `generous` stretches them to
    the year's edge ('start' -> January, 'end' -> December) so gap detection gives the benefit of the doubt."""
    if not value:
        return None, False
    value = value.strip().lower()
    if value == "present":
        return as_of, False
    if m := re.fullmatch(r"(\d{4})-(\d{2})", value):
        return month_index(int(m.group(1)), int(m.group(2))), False
    if m := re.fullmatch(r"(\d{4})", value):
        year = int(m.group(1))
        month = {"start": 1, "end": 12}.get(generous or "", 7)
        return month_index(year, month), True
    return None, False


def merged_months(intervals: list[tuple[int, int]]) -> int:
    """Total months covered by inclusive intervals, counting overlaps once."""
    total, current = 0, None
    for start, end in sorted(intervals):
        if current is None or start > current[1] + 1:
            if current:
                total += current[1] - current[0] + 1
            current = [start, end]
        else:
            current[1] = max(current[1], end)
    if current:
        total += current[1] - current[0] + 1
    return total


# ---------------------------------------------------------------- names and contacts

def normalise_name(name: str) -> str:
    """Build an employer matching key while retaining supported accented letters."""
    return re.sub(r"[^a-z0-9éèàçâêîôûäëïöü]", "", name.lower())


def clean_employer(raw: str) -> str:
    """Drop bracketed notes ('(US$1.2 billion+)'), trailing cities and legal suffixes. Keeps words like
    Capital/Partners, which distinguish 'Meridian Capital' from 'Meridian Capital Partners'."""
    name = re.sub(r"\([^)]*\)", "", raw)
    name = re.split(r",\s*(?:london|new york|noida|mumbai|paris|chicago|boston)\b", name, flags=re.I)[0]
    name = re.sub(r"\s+-\s+.*$", "", name)          # "Société Générale - SGATS (SGCIB)" -> firm name
    name = name.strip(" ,.-")
    for _ in range(2):
        name = LEGAL_SUFFIXES.sub("", name).strip(" ,.-")
    return name


def canonical_employer(raw: str) -> tuple[str, str]:
    """Map an employer as written to a canonical firm. Returns (name, method)."""
    cleaned = clean_employer(raw)
    key = normalise_name(cleaned)
    for canonical, aliases in EMPLOYER_ALIASES.items():
        for alias in aliases:
            if key == alias or key.startswith(alias):
                return canonical, "alias"
    best, best_score = None, 0.0
    for canonical, aliases in EMPLOYER_ALIASES.items():
        for alias in aliases:
            score = difflib.SequenceMatcher(None, key, alias).ratio()
            if score > best_score:
                best, best_score = canonical, score
    if best and best_score >= 0.88 and len(key) >= 5:
        return best, f"fuzzy ({best_score:.2f})"
    return cleaned, "as written"


def check_email(email: str | None) -> str:
    """Check address syntax only; a valid result does not confirm deliverability."""
    if not email:
        return "missing"
    return "valid" if EMAIL_RE.match(email.strip()) else "invalid"


def check_phone(phone: str | None, country: str | None) -> dict:
    """Validate numbering-plan structure and retain a normalized E.164 form.

    The candidate's base country resolves local numbers, defaulting to US when
    unavailable; this does not verify that the candidate owns the number.
    """
    if not phone:
        return {"status": "missing"}
    region = COUNTRY_ISO.get(country or "", "US")
    try:
        number = phonenumbers.parse(phone, region)
    except phonenumbers.NumberParseException:
        return {"status": "invalid", "reason": "cannot be parsed"}
    result = {
        "status": "valid" if phonenumbers.is_valid_number(number) else "invalid",
        "e164": phonenumbers.format_number(number, phonenumbers.PhoneNumberFormat.E164),
        "country": phonenumbers.region_code_for_number(number),
    }
    if result["status"] == "invalid":
        result["reason"] = "not a valid number for its country code"
    elif number.country_code != 1 and re.search(r"\(\d{3}\)\s*\d{3}-\d{4}", phone):
        result["note"] = "US-style formatting on a non-US number"
    return result


# ---------------------------------------------------------------- the record

def _education_periods(education: list[dict]) -> list[tuple[int, int, str]]:
    """Approximate postsecondary study as September through June for gap review."""
    periods = []
    for e in education:
        if e.get("degree_level") == "secondary":
            continue
        start, end = e.get("start_year"), e.get("end_year")
        if start and end:
            periods.append((month_index(start, 9), month_index(end, 6), e.get("degree") or e["institution"]))
    return periods


def enrich(entry: dict, doc: dict, today: date) -> dict:
    """Build one searchable profile from a validated extraction and its document.

    The resume's reference date bounds employment duration; ``today`` controls
    freshness only. The original extraction is retained through copied fields.
    """
    x = entry["extraction"]
    as_of_date = date.fromisoformat(doc["as_of"])
    as_of = month_index(as_of_date.year, as_of_date.month)

    roles = []
    for i, e in enumerate(x["experiences"]):
        start, start_year_only = parse_point(e["start"], as_of)
        end, end_year_only = parse_point(e["end"], as_of)
        if start is not None and end is None:
            end = start
        dated = start is not None and end is not None and end >= start
        months = (end - start + 1) if dated else e.get("duration_months")
        canonical, method = canonical_employer(e["employer"])
        roles.append({
            **e,
            "order": i,
            "employer_canonical": canonical,
            "employer_match": method,
            "start_m": start if dated else None,
            "end_m": end if dated else None,
            "is_current": (e["end"] or "").lower() == "present",
            "months": months,
            "dated": dated,
            "year_only": start_year_only or end_year_only,
            "role_function_label": ROLE_FUNCTION_LABELS.get(e["role_function"], e["role_function"]),
            "employer_type_label": EMPLOYER_TYPE_LABELS.get(e["employer_type"], e["employer_type"]),
            "approximate": False,
        })

    full_time = [r for r in roles if r["employment_type"] == "full_time"]

    def years(filter_fn) -> float:
        # Union dated roles to avoid double-counting overlaps. Explicit durations
        # cannot be positioned reliably, so add them separately to the total.
        dated_spans = [(r["start_m"], r["end_m"]) for r in full_time if r["dated"] and filter_fn(r)]
        undated = sum(r["months"] or 0 for r in full_time if not r["dated"] and filter_fn(r))
        return round((merged_months(dated_spans) + undated) / 12, 1)

    total_years = years(lambda r: True)
    investment_years = years(lambda r: r["role_function"] in INVESTMENT_FUNCTIONS)
    buy_side_years = years(lambda r: r["role_function"] in BUY_SIDE_FUNCTIONS)
    sell_side_years = years(lambda r: r["role_function"] in SELL_SIDE_FUNCTIONS)

    # Durations without dates (one resume): place them back-to-back ending at the as-of date, newest
    # first as listed, but never earlier than the latest degree. Shown as approximate on the timeline.
    if full_time and not any(r["dated"] for r in roles):
        latest_degree_end = max((month_index(e["end_year"], 6) for e in x["education"]
                                 if e.get("end_year") and e.get("degree_level") != "secondary"), default=None)
        cursor = as_of
        for r in full_time:
            if not r["months"]:
                break
            start = cursor - r["months"] + 1
            if latest_degree_end is not None and start <= latest_degree_end:
                break
            r.update(start_m=start, end_m=cursor, approximate=True)
            cursor = start - 1

    # Career gaps between full-time roles, giving year-only dates the benefit of the doubt and
    # treating time in a degree programme as explained.
    spans = []
    for r in full_time:
        if not r["dated"]:
            continue
        s, _ = parse_point(r["start"], as_of, generous="start")
        en, _ = parse_point(r["end"], as_of, generous="end")
        spans.append((s, en, r))
    spans.sort(key=lambda t: t[0])
    education_periods = _education_periods(x["education"])
    gaps, reach = [], None
    for s, en, r in spans:
        if reach is not None and s - reach[0] - 1 >= GAP_THRESHOLD_MONTHS:
            gap_start, gap_end = reach[0] + 1, s - 1
            covered = sum(max(0, min(gap_end, pe) - max(gap_start, ps) + 1) for ps, pe, _ in education_periods)
            length = gap_end - gap_start + 1
            if covered < length / 2:
                gaps.append({"from": month_label(gap_start), "to": month_label(gap_end), "months": length,
                             "after": reach[1]["employer"], "before": r["employer"]})
        if reach is None or en > reach[0]:
            reach = (en, r)

    current = [r for r in full_time if r["is_current"]]
    # Explicit "present" wins; otherwise allow a three-month grace period around
    # the resume date. This is a resume-derived status, not an employment check.
    if current:
        latest = current[0]
        current_status = "current"
    elif full_time and any(r["dated"] for r in full_time):
        latest = max((r for r in full_time if r["dated"]), key=lambda r: r["end_m"])
        current_status = "ended" if as_of - latest["end_m"] > 3 else "current"
    elif full_time:
        latest, current_status = full_time[0], "unknown (no dates)"
    else:
        latest, current_status = None, "none"
    months_since_last_role = (as_of - latest["end_m"]) if latest and latest["dated"] and current_status == "ended" else 0

    if latest and current_status != "ended":
        fn = latest["role_function"]
        current_side = ("Buy-side" if fn in BUY_SIDE_FUNCTIONS else "Sell-side" if fn in SELL_SIDE_FUNCTIONS
                        else "Other")
    else:
        current_side = "No current role"

    base_countries = [l["country"] for l in x["base_locations"] if l.get("country")]
    base_regions = sorted({COUNTRY_REGION.get(c, "Other") for c in base_countries})
    coverage = sorted({reg for r in roles for reg in r["coverage_regions"]})
    sectors = sorted({s for r in roles for s in r["sectors"]} | set(x["primary_sectors"]))
    asset_classes = sorted({a for r in roles for a in r["asset_classes"]})
    functions = sorted({r["role_function_label"] for r in roles if r["employment_type"] in ("full_time", "internship")})
    ever_systematic = any(r["investment_approach"] in ("systematic", "both") for r in roles)

    degrees = [e for e in x["education"] if e["degree_level"] != "secondary"]
    highest = max(degrees, key=lambda e: DEGREE_RANK.get(e["degree_level"], 0), default=None)
    degree_types = sorted({DEGREE_LABELS[e["degree_level"]] for e in degrees if e["degree_level"] != "other"})

    contact = x["contact"]
    email_status = check_email(contact["email"])
    phone = check_phone(contact["phone"], base_countries[0] if base_countries else None)
    resume_age = month_index(today.year, today.month) - as_of

    display = " ".join(p for p in [x["name_prefix"], x["full_name"]] if p)
    if x["post_nominals"]:
        display += ", " + ", ".join(x["post_nominals"])

    timeline = [{
        "employer": r["employer_canonical"], "title": r["title"], "function": r["role_function"],
        "function_label": r["role_function_label"], "type": r["employment_type"],
        "start": month_label(r["start_m"]), "end": month_label(r["end_m"]), "approximate": r["approximate"],
        "current": r["is_current"],
    } for r in roles if r["start_m"] is not None]

    return {
        # These names are the common contract for dashboard, exports and checks.
        "id": entry["sha256"][:10],
        "name": x["full_name"] or doc["file"],
        "display_name": display or doc["file"],
        "preferred_name": x["preferred_name"],
        "summary": x["summary"],
        "email": contact["email"],
        "email_status": email_status,
        "phone": contact["phone"],
        "phone_check": phone,
        "linkedin": contact["linkedin"],
        "base_locations": x["base_locations"],
        "base_city": next((l["city"] for l in x["base_locations"] if l.get("city")), None),
        "base_countries": base_countries,
        "base_regions": base_regions,
        "location_inferred": all((l.get("basis") or "").startswith("inferred") for l in x["base_locations"]),
        "coverage_regions": coverage,
        "covers_outside_base": bool(coverage) and not set(coverage) <= set(base_regions),
        "current_employer": latest["employer_canonical"] if latest and current_status != "ended" else None,
        "current_title": latest["title"] if latest and current_status != "ended" else None,
        "latest_employer": latest["employer_canonical"] if latest else None,
        "latest_title": latest["title"] if latest else None,
        "current_status": current_status,
        "months_since_last_role": months_since_last_role,
        "current_side": current_side,
        "primary_approach": x["primary_approach"],
        "primary_approach_label": APPROACH_LABELS[x["primary_approach"]],
        "ever_systematic": ever_systematic,
        "sectors": sectors,
        "primary_sectors": x["primary_sectors"],
        "asset_classes": asset_classes,
        "functions": functions,
        "total_years": total_years,
        "investment_years": investment_years,
        "buy_side_years": buy_side_years,
        "sell_side_years": sell_side_years,
        "stated_years": x["stated_years_experience"],
        "seniority": seniority_band(total_years),
        "gaps": gaps,
        "cfa_status": x["cfa_status"],
        "cfa_label": CFA_LABELS[x["cfa_status"]],
        "certifications": x["certifications"],
        "highest_degree": DEGREE_LABELS[highest["degree_level"]] if highest else None,
        "highest_degree_detail": f"{highest['degree']}, {highest['institution']}" if highest else None,
        "degree_types": degree_types,
        "education": x["education"],
        "languages": [l["language"] for l in x["languages"]],
        "language_detail": x["languages"],
        "programming_languages": x["programming_languages"],
        "data_tools": x["data_tools"],
        "other_skills": x["other_skills"],
        "activities": x["activities"],
        "employers": sorted({r["employer_canonical"] for r in roles}),
        "ex_millennium": any(r["employer_canonical"] == "Millennium Management" for r in roles),
        "agency": x["agency"],
        "sensitive_data_present": x["sensitive_data_present"],
        "experiences": [{k: v for k, v in r.items() if k not in ("start_m", "end_m")} for r in roles],
        "timeline": timeline,
        "source_file": doc["file"],
        "source_format": doc["format"],
        "as_of": doc["as_of"],
        "as_of_source": doc["as_of_source"],
        "resume_age_months": resume_age,
        "parsed_by": entry["produced_by"],
        "model": entry["model"],
    }
