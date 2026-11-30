"""Controlled vocabularies shared by the LLM schema, the enrichment step and the dashboard.

Schema validation rejects unsupported classifications before enrichment. Update the
corresponding label maps and dashboard facets when extending a vocabulary.
"""

from typing import Literal

# Markets, used both for where a candidate is based and for what they cover.
Region = Literal["US", "Latin America", "Europe", "Middle East & Africa", "Asia-Pacific", "Global"]
REGIONS: list[str] = list(Region.__args__)

# Industry coverage. Credit and macro are asset classes, not sectors, so they live in AssetClass.
Sector = Literal[
    "Technology", "Media & Telecom", "Healthcare", "Financials", "Energy", "Industrials",
    "Consumer", "Materials & Chemicals", "Real Estate", "Utilities & Infrastructure", "Generalist",
]
SECTORS: list[str] = list(Sector.__args__)

AssetClass = Literal[
    "Public Equities", "Credit", "Rates & Fixed Income", "Derivatives",
    "Securitized Products", "Private Markets", "Macro", "Multi-Asset",
]
ASSET_CLASSES: list[str] = list(AssetClass.__args__)

Approach = Literal["fundamental", "systematic", "both", "not_applicable"]
APPROACH_LABELS = {
    "fundamental": "Fundamental",
    "systematic": "Systematic / Quant",
    "both": "Fundamental + Systematic",
    "not_applicable": "Not applicable",
}

RoleFunction = Literal[
    "buy_side_investing", "sell_side_research", "investment_banking", "private_equity_vc",
    "quant_strats", "sales_trading", "consulting", "corporate", "research_academic", "other",
]
ROLE_FUNCTION_LABELS = {
    "buy_side_investing": "Buy-side investing",
    "sell_side_research": "Sell-side research",
    "investment_banking": "Investment banking",
    "private_equity_vc": "Private equity / VC",
    "quant_strats": "Quant / strats",
    "sales_trading": "Sales & trading",
    "consulting": "Consulting",
    "corporate": "Corporate / strategy",
    "research_academic": "Academic / scientific research",
    "other": "Other",
}
# Functions that count as markets experience when computing "investment years".
INVESTMENT_FUNCTIONS = {
    "buy_side_investing", "sell_side_research", "private_equity_vc", "quant_strats", "sales_trading",
}
BUY_SIDE_FUNCTIONS = {"buy_side_investing", "private_equity_vc"}
SELL_SIDE_FUNCTIONS = {"sell_side_research", "investment_banking", "quant_strats", "sales_trading"}

EmployerType = Literal[
    "multi_manager_hedge_fund", "hedge_fund", "asset_manager", "investment_bank", "broker_research",
    "private_equity", "bank", "consulting", "research_provider", "corporate", "academic", "other",
]
EMPLOYER_TYPE_LABELS = {
    "multi_manager_hedge_fund": "Multi-manager hedge fund",
    "hedge_fund": "Hedge fund",
    "asset_manager": "Asset manager",
    "investment_bank": "Investment bank",
    "broker_research": "Broker / research house",
    "private_equity": "Private equity",
    "bank": "Bank",
    "consulting": "Consulting / professional services",
    "research_provider": "Research provider",
    "corporate": "Corporate",
    "academic": "Academic / institute",
    "other": "Other",
}

EmploymentType = Literal["full_time", "internship", "part_time", "project"]

DegreeLevel = Literal[
    "secondary", "bachelor", "master", "mba", "postgraduate_diploma", "medical", "doctorate", "other",
]
DEGREE_LABELS = {
    "secondary": "Secondary school",
    "bachelor": "Bachelor's",
    "master": "Master's",
    "mba": "MBA",
    "postgraduate_diploma": "MBA-equivalent diploma (PGDM)",
    "medical": "Medical degree",
    "doctorate": "Doctorate",
    "other": "Other",
}
# Rank used to pick the highest degree. PGDM is treated as MBA-equivalent.
DEGREE_RANK = {
    "secondary": 0, "other": 1, "bachelor": 2, "postgraduate_diploma": 3, "master": 3,
    "mba": 4, "medical": 4, "doctorate": 5,
}

CfaStatus = Literal["charterholder", "level_3_passed", "level_2_passed", "level_1_passed", "candidate", "none"]
CFA_LABELS = {
    "charterholder": "CFA charterholder",
    "level_3_passed": "Passed Level III",
    "level_2_passed": "Passed Level II",
    "level_1_passed": "Passed Level I",
    "candidate": "CFA candidate",
    "none": "No CFA",
}

Proficiency = Literal["native", "fluent", "professional", "conversational", "basic", "unspecified"]

SensitiveCategory = Literal[
    "marital_status", "date_of_birth", "age", "nationality", "photo", "home_address", "gender", "religion",
]

# Experience bands in full-time years. Upper bound is exclusive.
SENIORITY_BANDS = [
    (0, 3, "Junior (0-3 yrs)"),
    (3, 6, "Mid (3-6 yrs)"),
    (6, 10, "Senior (6-10 yrs)"),
    (10, 99, "10+ yrs"),
]


def seniority_band(years: float | None) -> str:
    """Label computed full-time experience, with an explicit unknown-data state."""
    if years is None:
        return "Unknown"
    for low, high, label in SENIORITY_BANDS:
        if low <= years < high:
            return label
    return SENIORITY_BANDS[-1][2]


# These are search-market groupings, not a geographic standard. The "US" facet
# also includes Canada; unmapped countries are handled as "Other" by enrichment.
COUNTRY_REGION = {
    # US
    "United States": "US", "USA": "US", "Canada": "US",
    # Latin America
    "Brazil": "Latin America", "Mexico": "Latin America", "Argentina": "Latin America",
    "Chile": "Latin America", "Colombia": "Latin America", "Peru": "Latin America",
    # Europe
    "United Kingdom": "Europe", "France": "Europe", "Germany": "Europe", "Switzerland": "Europe",
    "Netherlands": "Europe", "Italy": "Europe", "Spain": "Europe", "Ireland": "Europe",
    "Sweden": "Europe", "Luxembourg": "Europe", "Belgium": "Europe", "Denmark": "Europe",
    # Middle East & Africa
    "Morocco": "Middle East & Africa", "United Arab Emirates": "Middle East & Africa",
    "Saudi Arabia": "Middle East & Africa", "Israel": "Middle East & Africa", "Qatar": "Middle East & Africa",
    "South Africa": "Middle East & Africa", "Egypt": "Middle East & Africa",
    # Asia-Pacific
    "Hong Kong": "Asia-Pacific", "China": "Asia-Pacific", "India": "Asia-Pacific", "Japan": "Asia-Pacific",
    "Singapore": "Asia-Pacific", "Australia": "Asia-Pacific", "South Korea": "Asia-Pacific",
    "Taiwan": "Asia-Pacific", "Indonesia": "Asia-Pacific",
}

# Canonical names for firms that appear under several spellings. Keys are the display name;
# values are spellings after normalise_name() (lowercase, alphanumerics only). A spelling matches
# when it equals an alias or starts with one, so divisions ("J.P. Morgan Asset Management") roll up.
EMPLOYER_ALIASES = {
    "J.P. Morgan": ["jpmorgan", "jpmorganchase", "jpmorganchaseco"],
    "Goldman Sachs": ["goldmansachs"],
    "Morgan Stanley": ["morganstanley"],
    "Credit Suisse": ["creditsuisse"],
    "BNP Paribas": ["bnpparibas"],
    "Société Générale": ["societegenerale", "sociétégénérale", "sgcib"],
    "Millennium Management": ["millenniummanagement", "millennium"],
    "Fidelity Investments": ["fidelity"],
    "Vanguard": ["vanguard", "thevanguardgroup"],
    "Apollo Global Management": ["apolloglobal", "apollo"],
    "Coatue Management": ["coatue"],
    "Cinctive Capital Management": ["cinctive"],
    "Bain & Company": ["bainco", "bainandcompany", "baincompany"],
    "McKinsey & Company": ["mckinsey"],
    "PwC": ["pwc", "pricewaterhousecoopers"],
    "William Blair": ["williamblair"],
    "Magnetar Capital": ["magnetar"],
    "Bank of China": ["bankofchina"],
    "ICICI Securities": ["icicisecurities"],
    "Kotak Securities": ["kotaksecurities"],
    "Axis Mutual Fund": ["axismutualfund"],
}

# Words too common in firm names to signal that two names are the same firm.
GENERIC_NAME_TOKENS = {
    "the", "of", "and", "co", "company", "group", "capital", "partners", "management", "research",
    "securities", "financial", "services", "asset", "assets", "fund", "funds", "mutual", "investment",
    "investments", "advisors", "advisory", "global", "international", "bank", "holdings", "limited",
    "ltd", "pvt", "private", "inc", "llc", "llp", "plc", "cib", "asia", "india", "america", "europe",
    "university", "college", "school", "institute", "studies", "business", "high", "junior",
}
