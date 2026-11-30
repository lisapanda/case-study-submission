# BD Talent: Candidate Resume Search

A Streamlit workspace for extracting PDF/DOCX resumes, searching candidate profiles,
reviewing data quality, and exporting results. Filters cover geography, investment
approach, sector, experience, employers, education, and skills.

## Start the Streamlit app

**Run this from the project folder containing [app.py](app.py):**

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

**Open [http://localhost:8501](http://localhost:8501)**, or the URL printed by Streamlit.
Press **Ctrl+C** in the terminal to stop the app.

### First-time installation

Requires **Python 3.10+**. Choose one method.

**uv — all platforms:**

```sh
uv run --locked python -m streamlit run app.py
```

**pip — Windows PowerShell:**

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Then run the Streamlit command above.

**pip — macOS/Linux:**

```sh
python3 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python -m streamlit run app.py
```

The default installation includes all dashboard providers: OpenRouter, OpenAI,
Anthropic, and Google Gemini. Additional CLI provider extras are listed in
[pyproject.toml](pyproject.toml).

### Deploy or update on Streamlit Community Cloud

The local `.venv` is excluded from Git and is not uploaded or deployed. The host
creates its own Python environment from the dependency files in this repository.
Streamlit Community Cloud prioritizes [uv.lock](uv.lock) over
[requirements.txt](requirements.txt), so adding an optional extra only to the
requirements file will not fix a deployment that uses the lockfile.

Runtime dependencies, including the dashboard provider integrations, are declared
in [pyproject.toml](pyproject.toml). After changing them, run `uv lock` and commit
both the project file and lockfile. Hosts that install `requirements.txt` use the
same runtime dependencies through `-e .`.

Push these changes to the deployed branch and let Community Cloud rebuild the app.
If it still uses the old environment, reboot the app from **Manage app**. Set the
provider, exact model ID, and API key in **Instructions**, or configure persistent
defaults in the host's secrets settings, for example:

```toml
LLM_PROVIDER = "openrouter"
LLM_MODEL = "vendor/model-id"
OPENROUTER_API_KEY = "your-openrouter-api-key"
```

Use a model ID available in your OpenRouter account. The local `.env` and
`.streamlit/secrets.toml` are also excluded from Git; configure hosted credentials
separately.

## Use the workspace

1. **Instructions:** configure the provider, model ID, and credentials for API parsing.
2. **Resume library:** upload PDF/DOCX files (up to 20 MB each), select **API** or
   **Offline**, then choose **Parse new / changed resumes**. Uploading alone makes no
   model request; API parsing sends resumes to the configured provider.
3. **Candidate dashboard:** search and filter profiles, inspect career timelines and
   evidence, review findings, build shortlists, and download results.
4. **Planned improvements:** review planned evaluation, monitoring, and deployment work.

Saved profiles need no API key. Offline parsing requires original resumes and matching
cached extractions. Imported profiles remain searchable without caches, but cannot be
rebuilt or evaluated from the profile alone. A source-only checkout may have no data.

Identical uploads are deduplicated by content. Unchanged profiles are reused; failed
refreshes retain the previous profile. To regenerate all extractions, choose
**Re-parse all source resumes** in API mode. Changing models alone does not refresh them.

Contacts are masked on screen; evidence and downloads can still contain personal data.

## Model configuration

Set provider, exact model ID, and an optional API key in **Instructions**. These overrides
apply to the current session. For persistent defaults or CLI use, copy
[.env.example](.env.example) to `.env`, set `LLM_PROVIDER`, `LLM_MODEL`, and the provider
credential, then restart the app. Keep credentials out of shared files.

| Provider | Credential | Included integration |
| --- | --- | --- |
| OpenRouter | `OPENROUTER_API_KEY` | `langchain-openai` |
| Anthropic | `ANTHROPIC_API_KEY` | `langchain-anthropic` |
| OpenAI | `OPENAI_API_KEY` | `langchain-openai` |
| Gemini | `GOOGLE_API_KEY` | `langchain-google-genai` |

A session key takes precedence over the provider's configured key, then `LLM_API_KEY`.
Process environment settings take precedence over `.env`. Optional settings include
`LLM_STRONG_PROVIDER`, `LLM_STRONG_MODEL`, and `LLM_BASE_URL`; see
[.env.example](.env.example) and [models.py](src/resume_platform/models.py).

Anthropic, OpenAI, OpenRouter, and Gemini integrations can send original PDFs to models
that support PDF input. Other integrations use extracted text and reject scans without
usable text.

## Workflow

PDF/DOCX → LLM extraction → schema validation → enrichment → quality/evaluation →
JSON/CSV exports → Streamlit dashboard.

The shared [pipeline](src/resume_platform/pipeline.py) uses
[model adapters](src/resume_platform/models.py), the
[extraction schema](src/resume_platform/schema.py), and
[dashboard rendering](src/resume_platform/dashboard.py). The
[case-study notebook](case_study.ipynb) demonstrates the package with saved data and
temporary offline runs.

| Location | Contents |
| --- | --- |
| [data/raw/](data/raw/) | Original resumes |
| [data/extracted/llm/](data/extracted/llm/) | Validated extraction caches |
| [data/processed/](data/processed/) | Profiles, issues, JSON/CSV exports, and dashboard HTML |
| `data/processed/eval/` | Evaluation reports, created on evaluation |
| `data/gold/` | Human labels and guide, created by the template command |

Local data folders are excluded from Git. Cache reuse requires a matching document hash
and extraction format. Downloadable candidate JSON omits raw search text; the internal
profile store retains it.

## How to check the results

[quality.py](src/resume_platform/quality.py) flags contact, date, layout, and consistency
issues. [evaluate.py](src/resume_platform/evaluate.py) checks source support, dates,
omissions, and derived fields; it can also score human labels or compare runs. The
pipeline runs evaluation by default; results are currently hidden from the dashboard.

**Extraction accuracy remains unmeasured without independent human labels.** Heuristic
findings, cross-run agreement, and grader self-tests do not establish accuracy. Check
report coverage: sources without valid caches or readable text are skipped.

Generate label templates with the command below, then label from original resumes.
Use `null` for unreviewed fields and empty values for confirmed absence; the generated
guide defines the full format. Evaluation makes no additional model requests.

## Design choices and limits

- Python calculates experience, counting overlapping full-time roles once. Ongoing roles
  end at the resume's reference date, selected from filename, document metadata, then
  processing date.
- Base location and market coverage are separate. Employer normalization avoids merging
  similar but distinct firms; search presets use explicit rules.
- Exports use atomic file replacement. Write coordination is process-local; separate
  processes must use separate output folders.
- Production work includes human-labelled evaluation, monitoring, shared storage,
  a transactional database, background jobs, access controls, and evaluated semantic search.

##  ## CLI and tests

Run from the project folder. On macOS/Linux, replace `.\.venv\Scripts\python.exe` with
`./.venv/bin/python`.

```powershell
# Rebuild from cached extractions.
.\.venv\Scripts\python.exe -m resume_platform.pipeline --mode offline

# Parse new or changed resumes through the configured provider.
.\.venv\Scripts\python.exe -m resume_platform.pipeline --mode api --workers 4

# Evaluate cached extractions and create human-label templates.
.\.venv\Scripts\python.exe -m resume_platform.evaluate
.\.venv\Scripts\python.exe -m resume_platform.evaluate --make-gold-template

# Run software tests with simulated model responses.
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

Pipeline options include `--input`, `--out`, `--cache`, `--today`, `--refresh`,
`--strong`, and `--no-evaluation`. Use `--help` for the full CLI reference.
