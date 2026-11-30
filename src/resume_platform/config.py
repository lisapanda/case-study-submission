"""Shared paths and provider-neutral settings. Never store credentials here."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
EXTRACTED_DIR = DATA_DIR / "extracted"
PROCESSED_DIR = DATA_DIR / "processed"
# Persist validated candidate profiles separately from original resume uploads.
CANDIDATES_PATH = PROCESSED_DIR / "candidates.json"
ISSUES_PATH = PROCESSED_DIR / "data_issues.json"
LLM_CACHE_DIR = EXTRACTED_DIR / "llm"
# Evaluation reports are derived outputs; human labels remain separate inputs.
EVALUATION_DIR = PROCESSED_DIR / "eval"
GOLD_DIR = DATA_DIR / "gold"
REFERENCE_DASHBOARD = Path(__file__).resolve().parent / "ui" / "dashboard.html"
BRAND_LOGO = REFERENCE_DASHBOARD.with_name("mlp logo.png")

# Model factories in resume_platform.models load the project .env lazily.
# Process environment settings take precedence; never log API keys.
