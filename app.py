from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import requests
import streamlit as st

from cleaner import clean_csv, understand_csv
from config import GROQ_API_URL, GROQ_MODEL


BASE_DIR = Path(__file__).resolve().parent
OUTPUTS_DIR = BASE_DIR / "outputs"
ENV_PATH = BASE_DIR / ".env"


st.set_page_config(page_title="ML Prediction AI", page_icon="📄", layout="centered")


def load_env_file() -> None:
    if not ENV_PATH.exists():
        return
    for raw_line in ENV_PATH.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def ensure_outputs() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


def inject_css() -> None:
    st.markdown(
        """
        <style>
            :root {
                --bg: #F6F3EF;
                --card: #FFFFFF;
                --ink: #1C1917;
                --muted: #78716C;
                --line: #E7E5E4;
                --orange: #F97316;
                --orange-dark: #C2410C;
                --orange-soft: #FFF7ED;
            }
            .stApp {
                background: var(--bg);
                color: var(--ink);
                font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
            }
            .block-container {
                max-width: 980px;
                padding-top: 2rem;
                padding-bottom: 3rem;
            }
            h1, h2, h3, label, p, li, span, div {
                color: var(--ink);
            }
            .app-card {
                background: linear-gradient(135deg, #FFFFFF 0%, #FFF7ED 100%);
                border: 1px solid var(--line);
                border-radius: 24px;
                box-shadow: 0 24px 70px rgba(28,25,23,0.10);
                padding: 1.55rem;
                margin-bottom: 1rem;
                position: relative;
                overflow: hidden;
            }
            .app-card::after {
                content: "";
                position: absolute;
                right: -80px;
                top: -90px;
                width: 220px;
                height: 220px;
                background: rgba(249,115,22,0.12);
                border-radius: 999px;
            }
            .title {
                font-size: 2.45rem;
                font-weight: 900;
                letter-spacing: 0;
                margin: 0 0 0.25rem;
                position: relative;
                z-index: 1;
            }
            .subtitle {
                color: var(--muted);
                margin: 0;
                font-size: 1rem;
                position: relative;
                z-index: 1;
                max-width: 680px;
                line-height: 1.45;
            }
            .tag {
                display: inline-flex;
                color: var(--orange-dark);
                background: #FFFFFF;
                border: 1px solid rgba(249,115,22,0.26);
                border-radius: 999px;
                padding: 0.3rem 0.6rem;
                font-size: 0.78rem;
                font-weight: 850;
                margin-bottom: 0.75rem;
                position: relative;
                z-index: 1;
            }
            .shape {
                display: inline-flex;
                align-items: center;
                background: var(--orange-soft);
                color: var(--orange-dark);
                border: 1px solid rgba(249,115,22,0.28);
                border-radius: 999px;
                padding: 0.45rem 0.75rem;
                font-weight: 850;
                margin: 0.25rem 0 0.75rem;
            }
            .muted {
                color: var(--muted);
            }
            [data-testid="stFileUploader"] section {
                background: #FFFFFF;
                border: 1px dashed var(--orange);
                border-radius: 14px;
            }
            .stButton > button,
            .stDownloadButton > button,
            div[data-testid="stButton"] button,
            div[data-testid="stDownloadButton"] button,
            div[data-testid="stFormSubmitButton"] button,
            button[kind="primary"],
            button[kind="secondary"],
            button[data-testid="baseButton-primary"],
            button[data-testid="baseButton-secondary"] {
                --text-color: #FFFFFF !important;
                --primary-color: var(--ink) !important;
                --secondary-background-color: var(--ink) !important;
                background: var(--ink) !important;
                background-color: var(--ink) !important;
                color: #FFFFFF !important;
                border: 0;
                border-radius: 12px;
                padding: 0.78rem 1rem;
                font-weight: 850;
                opacity: 1 !important;
                text-shadow: none !important;
            }
            .stButton > button *,
            .stDownloadButton > button *,
            div[data-testid="stButton"] button *,
            div[data-testid="stDownloadButton"] button *,
            div[data-testid="stFormSubmitButton"] button *,
            button[kind="primary"] *,
            button[kind="secondary"] *,
            button[data-testid="baseButton-primary"] *,
            button[data-testid="baseButton-secondary"] * {
                color: #FFFFFF !important;
                fill: #FFFFFF !important;
            }
            .stButton > button p,
            .stDownloadButton > button p,
            .stButton > button span,
            .stDownloadButton > button span,
            div[data-testid="stButton"] button p,
            div[data-testid="stDownloadButton"] button p,
            div[data-testid="stFormSubmitButton"] button p,
            div[data-testid="stButton"] button span,
            div[data-testid="stDownloadButton"] button span,
            div[data-testid="stFormSubmitButton"] button span,
            div[data-testid="stFormSubmitButton"] button div,
            button[kind="primary"] p,
            button[kind="secondary"] p,
            button[kind="primary"] span,
            button[kind="secondary"] span,
            button[data-testid="baseButton-primary"] p,
            button[data-testid="baseButton-secondary"] p,
            button[data-testid="baseButton-primary"] span,
            button[data-testid="baseButton-secondary"] span {
                color: #FFFFFF !important;
                font-weight: 850 !important;
            }
            .stButton > button:hover,
            .stDownloadButton > button:hover,
            div[data-testid="stButton"] button:hover,
            div[data-testid="stDownloadButton"] button:hover,
            div[data-testid="stFormSubmitButton"] button:hover,
            button[kind="primary"]:hover,
            button[kind="secondary"]:hover,
            button[data-testid="baseButton-primary"]:hover,
            button[data-testid="baseButton-secondary"]:hover {
                background: var(--orange) !important;
                background-color: var(--orange) !important;
                color: #FFFFFF !important;
                border: 0;
            }
            .stButton > button:disabled,
            .stDownloadButton > button:disabled,
            div[data-testid="stButton"] button:disabled,
            div[data-testid="stDownloadButton"] button:disabled,
            div[data-testid="stFormSubmitButton"] button:disabled,
            button[kind="primary"]:disabled,
            button[kind="secondary"]:disabled,
            button[data-testid="baseButton-primary"]:disabled,
            button[data-testid="baseButton-secondary"]:disabled {
                background: #292524 !important;
                color: #FFFFFF !important;
                opacity: 1 !important;
            }
            .stButton > button:disabled *,
            .stDownloadButton > button:disabled *,
            div[data-testid="stButton"] button:disabled *,
            div[data-testid="stDownloadButton"] button:disabled *,
            div[data-testid="stFormSubmitButton"] button:disabled *,
            button[kind="primary"]:disabled *,
            button[kind="secondary"]:disabled *,
            button[data-testid="baseButton-primary"]:disabled *,
            button[data-testid="baseButton-secondary"]:disabled * {
                color: #FFFFFF !important;
                fill: #FFFFFF !important;
                opacity: 1 !important;
            }
            textarea, div[data-testid="stTextInput"] input {
                background: #FFFFFF !important;
                color: var(--ink) !important;
                border: 1px solid var(--line) !important;
                border-radius: 12px !important;
            }
            textarea::placeholder, div[data-testid="stTextInput"] input::placeholder {
                color: #A8A29E !important;
            }
            div[data-testid="stDataFrame"], div[data-testid="stDataEditor"] {
                border-radius: 14px;
                overflow: hidden;
            }
            .report-box {
                background: #FFFDFB;
                border: 1px solid var(--line);
                border-left: 4px solid var(--orange);
                border-radius: 14px;
                padding: 1rem;
                margin: 0.75rem 0 1rem;
            }
            .report-box, .report-box p, .report-box li {
                color: var(--ink) !important;
            }
            .change-list {
                display: grid;
                gap: 0.65rem;
                margin: 0.75rem 0 1rem;
            }
            .change-card {
                background: #FFFFFF;
                border: 1px solid var(--line);
                border-left: 4px solid var(--orange);
                border-radius: 14px;
                padding: 0.85rem 1rem;
            }
            .change-card strong {
                color: var(--ink);
                display: block;
                margin-bottom: 0.25rem;
            }
            .change-card span {
                color: var(--muted);
                line-height: 1.4;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def read_csv(uploaded_file: Any) -> tuple[pd.DataFrame, str]:
    last_error: Exception | None = None
    for encoding in ("utf-8", "utf-8-sig", "latin1", "cp1252"):
        try:
            uploaded_file.seek(0)
            return pd.read_csv(uploaded_file, encoding=encoding), encoding
        except Exception as exc:
            last_error = exc
    raise ValueError(f"Could not read this CSV. Last error: {last_error}")


def export_csv_bytes(df: pd.DataFrame) -> bytes:
    export_df = df.copy()
    for column in export_df.columns:
        if pd.api.types.is_datetime64_any_dtype(export_df[column]):
            export_df[column] = export_df[column].dt.strftime("%Y-%m-%d %H:%M:%S")
    return export_df.to_csv(index=False).encode("utf-8")


def local_report(report: dict[str, Any]) -> str:
    if not report["changes"]:
        return "I did not make any changes because none of the selected cleaning steps changed the data.\n\nYour cleaned CSV is ready to download."

    lines = ["I made these changes:"]
    for change in report["changes"]:
        instruction = change.get("instruction")
        amount = ""
        if change.get("values_changed") is not None:
            amount = f" ({change['values_changed']} values)"
        if change.get("rows_removed") is not None:
            amount = f" ({change['rows_removed']} rows)"
        lines.append(f"- {instruction or change['change']}{amount}: {change.get('reason', 'Selected by the user.')}")
    if report.get("user_requirements"):
        lines.extend(["", f"Specific requirement considered: {report['user_requirements']}"])
    lines.extend(["", "Your cleaned CSV is ready to download."])
    return "\n".join(lines)


def render_structured_report(report: dict[str, Any], reasoning: str) -> None:
    if report["changes"]:
        st.markdown('<div class="change-list">', unsafe_allow_html=True)
        for change in report["changes"]:
            instruction = change.get("instruction") or change["change"]
            amount = ""
            if change.get("values_changed") is not None:
                amount = f" · {change['values_changed']} values"
            if change.get("rows_removed") is not None:
                amount = f" · {change['rows_removed']} rows"
            reason = change.get("reason", "Selected by the user.")
            st.markdown(
                f"""
                <div class="change-card">
                    <strong>{instruction}{amount}</strong>
                    <span>{reason}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="report-box">{reasoning}</div>', unsafe_allow_html=True)


def groq_report(report: dict[str, Any]) -> str:
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        return local_report(report)

    prompt = (
        "Create a concise report for the user after cleaning their CSV. "
        "Only mention changes present in the JSON. If user_requirements is present, mention that it was considered. "
        "Do not add extra advice. Start with 'I made these changes:' and end with "
        "'Your cleaned CSV is ready to download.'\n\n"
        f"{json.dumps(report, indent=2)}"
    )
    response = requests.post(
        GROQ_API_URL,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": GROQ_MODEL,
            "messages": [
                {"role": "system", "content": "You explain CSV cleaning results from JSON only."},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.1,
        },
        timeout=40,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


def save_result(cleaned_df: pd.DataFrame, report: dict[str, Any], reasoning: str) -> Path:
    ensure_outputs()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = OUTPUTS_DIR / f"cleaned_{timestamp}.csv"
    report_path = OUTPUTS_DIR / f"report_{timestamp}.json"
    reasoning_path = OUTPUTS_DIR / f"report_{timestamp}.md"
    csv_path.write_bytes(export_csv_bytes(cleaned_df))
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    reasoning_path.write_text(reasoning, encoding="utf-8")
    return csv_path


def build_plan(recommendations: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Apply": True,
                "Column": action["column"] or "Whole CSV",
                "Cleaning step": action["instruction"],
                "Reason": action["reason"],
                "_id": action["id"],
            }
            for action in recommendations
        ]
    )


def render_plan_editor(plan: pd.DataFrame) -> tuple[set[str], dict[str, str]]:
    edited = st.data_editor(
        plan,
        hide_index=True,
        height=420,
        width="stretch",
        column_order=["Apply", "Column", "Cleaning step", "Reason"],
        disabled=["Column", "Reason"],
        column_config={
            "Apply": st.column_config.CheckboxColumn("Apply", width="small"),
            "Column": st.column_config.TextColumn("Column", width="medium"),
            "Cleaning step": st.column_config.TextColumn("Cleaning step", width="large"),
            "Reason": st.column_config.TextColumn("Reason", width="large"),
        },
        key="cleaning_plan",
    )
    selected_rows = edited[edited["Apply"] == True]
    selected_ids = set(selected_rows["_id"].astype(str).tolist())
    edited_instructions = dict(zip(edited["_id"].astype(str), edited["Cleaning step"].astype(str)))
    return selected_ids, edited_instructions


def main() -> None:
    load_env_file()
    ensure_outputs()
    inject_css()

    st.markdown(
        """
        <div class="app-card">
            <div class="tag">CSV Cleaning Workspace</div>
            <div class="title">ML Prediction AI</div>
            <p class="subtitle">Upload your dataset, review the cleaning plan, adjust the steps you want, and download a clean CSV ready for ML prediction workflows.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded_file is None:
        return

    try:
        df, encoding = read_csv(uploaded_file)
    except Exception as exc:
        st.error(str(exc))
        return

    if df.empty:
        st.error("This CSV is empty.")
        return

    profile = understand_csv(df)
    recommendations = profile["recommendations"]
    plan = build_plan(recommendations)

    with st.container(border=True):
        st.subheader("Review cleaning plan")
        st.markdown(
            f"""
            <div class="shape">This dataset has {profile['rows']:,} rows and {profile['columns']:,} columns.</div>
            <p class="muted">{uploaded_file.name} was read using {encoding}. I found {profile['missing_cells']:,} missing cells and {profile['duplicate_rows']:,} duplicate rows.</p>
            """,
            unsafe_allow_html=True,
        )
        user_requirements = st.text_area(
            "Specific requirements (optional)",
            placeholder="Example: Do not change the price column, keep missing addresses blank, use median for numeric values...",
            height=90,
        )

        with st.form("cleaning_form"):
            selected_ids, edited_instructions = render_plan_editor(plan)
            submitted = st.form_submit_button("Proceed with cleaning", width="stretch")

    if not submitted:
        return

    cleaned_df, report = clean_csv(
        df,
        recommendations,
        selected_ids,
        uploaded_file.name,
        edited_instructions,
        user_requirements.strip(),
    )
    try:
        reasoning = groq_report(report)
    except Exception:
        reasoning = local_report(report)
    csv_path = save_result(cleaned_df, report, reasoning)

    with st.container(border=True):
        st.success("Cleaning complete.")
        st.subheader("Report")
        render_structured_report(report, reasoning)
        st.download_button(
            "Download cleaned CSV",
            data=csv_path.read_bytes(),
            file_name=f"cleaned_{uploaded_file.name}",
            mime="text/csv",
            width="stretch",
        )


if __name__ == "__main__":
    main()
