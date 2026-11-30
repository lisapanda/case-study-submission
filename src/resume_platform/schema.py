"""The structured record the LLM returns for each resume.

The JSON schema is included in the model prompt and responses are validated locally before
they are cached. Field descriptions double as extraction instructions. Derived values
(years of experience, gaps, regions, seniority) are deliberately absent: they are computed
deterministically in enrich.py so they are consistent and testable.
"""

from typing import Literal, Optional

from pydantic import BaseModel, Field

from .taxonomy import (
    Approach, AssetClass, CfaStatus, DegreeLevel, EmployerType, EmploymentType, Proficiency, Region,
    RoleFunction, Sector, SensitiveCategory,
)


# Source wording is kept so deterministic checks can explain malformed contacts.
class Contact(BaseModel):
    email: Optional[str] = Field(description="Email exactly as written, even if it looks malformed. Null if absent.")
    phone: Optional[str] = Field(description="Phone number exactly as written. Null if absent.")
    linkedin: Optional[str] = Field(description="LinkedIn or personal URL if present, else null.")


# Location provenance separates stated facts from the model's permitted inference.
class Location(BaseModel):
    city: Optional[str] = Field(description="City, e.g. 'New York'. Null if not stated.")
    country: Optional[str] = Field(description="Country in English, e.g. 'United States', 'Hong Kong', 'India'.")
    basis: str = Field(description="How this was determined: 'stated' (address or explicit), 'current_role' "
                                   "(location of the current or latest job), or 'inferred' (from employers or "
                                   "markets; say so).")


# A role keeps both normalized dates and original wording for reproducible review.
# Classification fields use the shared taxonomy; totals are computed downstream.
class Experience(BaseModel):
    employer: str = Field(description="Employer exactly as written (keep typos; normalisation happens later).")
    title: Optional[str] = Field(description="Job title as written.")
    location: Optional[str] = Field(description="Job location as written, e.g. 'Greenwich, CT'. Null if absent.")
    country: Optional[str] = Field(description="Country of the job location in English, or null.")
    start: Optional[str] = Field(description="Start as 'YYYY-MM' (or 'YYYY' if only the year is given). "
                                             "Null if the resume gives no dates.")
    end: Optional[str] = Field(description="End as 'YYYY-MM' or 'YYYY', or 'present' for Present / till date / "
                                           "Since. Null if no dates.")
    dates_raw: Optional[str] = Field(description="The date text exactly as written, e.g. \"May'23 to till date\".")
    duration_months: Optional[int] = Field(description="Only when the resume states a duration instead of dates "
                                                       "(e.g. '8 years 10 months' -> 106). Otherwise null.")
    employment_type: EmploymentType = Field(description="internship for internships and summer roles; project for "
                                                        "short projects; part_time for roles held alongside "
                                                        "study; otherwise full_time.")
    role_function: RoleFunction
    employer_type: EmployerType
    investment_approach: Approach = Field(description="fundamental for company/sector research, systematic for "
                                                      "quant models and systematic strategies, not_applicable "
                                                      "for non-investment roles.")
    sectors: list[Sector] = Field(description="Industry sectors covered in this role. Empty if none.")
    asset_classes: list[AssetClass] = Field(description="Asset classes worked on in this role. Empty if none.")
    coverage_regions: list[Region] = Field(description="Markets covered (not where the office is). Empty if not "
                                                       "stated or not applicable.")
    highlights: list[str] = Field(description="Up to 3 short factual highlights from the role, max 25 words each.")


# Retain the original qualification alongside the normalized comparison level.
class Education(BaseModel):
    institution: str = Field(description="Institution as written.")
    degree: Optional[str] = Field(description="Degree as written, e.g. 'MBA', 'B.M.S', 'PGDM (Finance)'.")
    degree_level: DegreeLevel = Field(description="secondary for school-leaving exams (SSC, HSC, X/XII Std); "
                                                  "postgraduate_diploma for PGDM; medical for MBBS/MD.")
    field: Optional[str] = Field(description="Field of study if stated.")
    location: Optional[str] = Field(description="Location as written, or null.")
    start_year: Optional[int]
    end_year: Optional[int]
    grade: Optional[str] = Field(description="GPA, percentage or honours exactly as written, or null.")


# Passing an exam and holding the credential remain distinct claims.
class Certification(BaseModel):
    name: str = Field(description="e.g. 'CFA', 'FINRA Series 7'.")
    status: Optional[str] = Field(description="e.g. 'Charterholder', 'Passed Level III', 'Active'.")
    year: Optional[int]


# Language proficiency comes from the resume, never from country or nationality.
class Language(BaseModel):
    language: str
    proficiency: Proficiency


# Model findings require verbatim evidence and are merged with deterministic issues.
class Inconsistency(BaseModel):
    description: str = Field(description="One sentence describing a contradiction or suspicious detail.")
    evidence: str = Field(description="Verbatim quote(s) from the resume supporting it.")
    severity: Literal["medium", "low"] = Field(description="medium if it changes a searchable fact (employer, dates, "
                                                        "years, contact details); low for typos and details to verify.")


# Nullable fields remain required keys in the record: null means absent evidence.
# Lists likewise remain explicit, including empty lists when nothing is stated.
class ResumeExtraction(BaseModel):
    full_name: Optional[str] = Field(description="Name as written, without prefixes (Dr.) or post-nominals (CFA) "
                                                 "and without a nickname in brackets.")
    preferred_name: Optional[str] = Field(description="Nickname or preferred name if given, e.g. 'Alex'.")
    name_prefix: Optional[str] = Field(description="e.g. 'Dr.' or null.")
    post_nominals: list[str] = Field(description="e.g. ['CFA'] when written after the name.")
    contact: Contact
    base_locations: list[Location] = Field(description="Where the candidate is based now. Use the home address or "
                                                       "current role, never a volunteer or education location.")
    summary: str = Field(description="Neutral two-sentence profile, max 50 words. No judgements.")
    stated_years_experience: Optional[float] = Field(description="Only if the resume itself states a total, e.g. "
                                                                 "'9 years' -> 9. Otherwise null.")
    experiences: list[Experience] = Field(description="Every job, internship and project, in resume order. Exclude "
                                                      "clubs, volunteering and education.")
    education: list[Education]
    certifications: list[Certification]
    cfa_status: CfaStatus = Field(description="charterholder only if stated (or 'CFA' after the name); "
                                              "level_3_passed if Level III passed without charter stated.")
    languages: list[Language] = Field(description="Only languages stated on the resume. Do not infer from "
                                                  "country.")
    programming_languages: list[str] = Field(description="e.g. Python, R, SQL, C++, VBA.")
    data_tools: list[str] = Field(description="e.g. Bloomberg, FactSet, Capital IQ, WIND.")
    other_skills: list[str] = Field(description="Other stated skills, short phrases.")
    activities: list[str] = Field(description="Clubs, volunteering and leadership roles, max 12 words each.")
    primary_approach: Approach
    primary_sectors: list[Sector] = Field(description="Main 1-3 sectors across the career.")
    agency: Optional[str] = Field(description="Recruiting agency named or branded on the resume, else null.")
    sensitive_data_present: list[SensitiveCategory] = Field(
        description="Categories of protected or sensitive personal data that appear. Report the category only; "
                    "never copy the value anywhere in this record.")
    inconsistencies: list[Inconsistency] = Field(description="Contradictions between claims and dates, employers "
                                                             "named inconsistently, implausible details.")
