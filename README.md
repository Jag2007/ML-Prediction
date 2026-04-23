# CSV Cleaner

A simple Streamlit dashboard for cleaning uploaded CSV files.

The flow is intentionally small:

1. Upload a CSV.
2. The app understands the data and recommends cleaning steps.
3. Every recommended step is checked by default.
4. The user can deselect any step.
5. The user clicks **Clean CSV**.
6. The app returns a cleaned CSV and a plain-language report explaining what changed and why.

## Setup

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Groq API Key

Put your Groq key in `.env`:

```bash
GROQ_API_KEY=gsk_your_key_here
```

The app reads `GROQ_API_KEY` from `.env` or from the environment.

If no key is provided, the app still works and uses a local deterministic report.

## Run

```bash
streamlit run app.py
```

If you are using the included virtual environment:

```bash
.venv/bin/streamlit run app.py
```

## What The App Cleans

The app looks for practical CSV quality issues:

- messy column names
- placeholder missing values such as `NA`, `null`, `unknown`, `--`, and blanks
- fully empty rows
- exact duplicate rows
- extra whitespace in text values
- text columns that should be numeric
- text columns that should be dates
- columns with very high missingness
- missing values that can be filled safely
- numeric outliers that can be capped with IQR bounds

Each cleaning step appears in the checklist before it is applied.
