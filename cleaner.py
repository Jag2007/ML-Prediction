from __future__ import annotations

import re
import warnings
from typing import Any

import numpy as np
import pandas as pd

from config import (
    DATETIME_PARSE_THRESHOLD,
    MISSING_COLUMN_DROP_THRESHOLD,
    NULL_TOKENS,
    NUMERIC_PARSE_THRESHOLD,
    OUTLIER_IQR_MULTIPLIER,
)


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        if np.isnan(value) or np.isinf(value):
            return None
        return float(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if pd.isna(value):
        return None
    return value


def standardize_column_name(name: str) -> str:
    cleaned = str(name).strip().lower()
    cleaned = re.sub(r"[^0-9a-zA-Z]+", "_", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return cleaned or "unnamed_column"


def dedupe_names(names: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    output: list[str] = []
    for name in names:
        count = seen.get(name, 0)
        output.append(name if count == 0 else f"{name}_{count + 1}")
        seen[name] = count + 1
    return output


def normalize_null_mask(series: pd.Series) -> pd.Series:
    if not (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
        return pd.Series(False, index=series.index)
    normalized = series.astype("string").str.strip().str.lower()
    return normalized.isin(NULL_TOKENS)


def normalized_text(series: pd.Series) -> pd.Series:
    return series.astype("string").str.strip().str.replace(r"\s+", " ", regex=True)


def parse_numeric_series(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series.astype("string").str.replace(",", "", regex=False), errors="coerce")


def parse_datetime_series(series: pd.Series) -> pd.Series:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return pd.to_datetime(series, errors="coerce", utc=False)


def non_null_parse_ratio(parsed: pd.Series, original: pd.Series) -> float:
    non_null = original.dropna()
    if non_null.empty:
        return 0.0
    return float(parsed.loc[non_null.index].notna().mean())


def outlier_summary(series: pd.Series) -> dict[str, Any] | None:
    numeric = pd.to_numeric(series, errors="coerce").dropna()
    if numeric.nunique() < 5:
        return None
    q1 = float(numeric.quantile(0.25))
    q3 = float(numeric.quantile(0.75))
    iqr = q3 - q1
    if iqr <= 0:
        return None
    lower = q1 - OUTLIER_IQR_MULTIPLIER * iqr
    upper = q3 + OUTLIER_IQR_MULTIPLIER * iqr
    count = int(((numeric < lower) | (numeric > upper)).sum())
    if count == 0:
        return None
    return {
        "count": count,
        "lower_bound": round(lower, 6),
        "upper_bound": round(upper, 6),
        "iqr_multiplier": OUTLIER_IQR_MULTIPLIER,
    }


def make_action(
    action_id: str,
    column: str | None,
    action: str,
    label: str,
    reason: str,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "id": action_id,
        "column": column,
        "action": action,
        "label": label,
        "instruction": label,
        "reason": reason,
        "details": details or {},
    }


def understand_csv(df: pd.DataFrame) -> dict[str, Any]:
    working = df.copy()
    recommendations: list[dict[str, Any]] = []

    raw_standard_names = [standardize_column_name(column) for column in df.columns]
    standard_names = dedupe_names(raw_standard_names)
    for column, new_name in zip(df.columns, standard_names):
        if str(column) != new_name:
            recommendations.append(
                make_action(
                    f"column::{column}::rename",
                    str(column),
                    "rename_column",
                    f"Rename `{column}` to `{new_name}`",
                    "Clean column names make the CSV easier to use in code and prevent issues caused by spaces, punctuation, or duplicate names.",
                    {"new_name": new_name},
                )
            )

    duplicate_rows = int(df.duplicated().sum())
    recommendations.append(
        make_action(
            "global::remove_duplicates",
            None,
            "remove_duplicate_rows",
            (
                f"Remove {duplicate_rows} exact duplicate rows after cleaning"
                if duplicate_rows
                else "Remove exact duplicate rows after cleaning if any appear"
            ),
            "Exact duplicate rows repeat the same record and can distort counts, summaries, and later analysis.",
            {"raw_duplicate_rows": duplicate_rows},
        )
    )

    empty_rows = int(df.isna().all(axis=1).sum())
    if empty_rows:
        recommendations.append(
            make_action(
                "global::remove_empty_rows",
                None,
                "remove_empty_rows",
                f"Remove {empty_rows} fully empty rows",
                "Rows with no values do not contain usable information.",
                {"rows": empty_rows},
            )
        )

    row_count = max(len(df), 1)
    for column in df.columns:
        series = working[column]
        null_mask = normalize_null_mask(series)
        if int(null_mask.sum()):
            recommendations.append(
                make_action(
                    f"column::{column}::null_tokens",
                    str(column),
                    "normalize_null_tokens",
                    f"`{column}`: Convert {int(null_mask.sum())} placeholder values to missing",
                    "Values like NA, null, unknown, dashes, and blanks should be treated as real missing values so they are handled consistently.",
                    {"values": int(null_mask.sum())},
                )
            )
            series = series.mask(null_mask, pd.NA)

        if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
            normalized = normalized_text(series)
            diff = series.astype("string").fillna("<NA>") != normalized.astype("string").fillna("<NA>")
            changed_count = int(diff.sum())
            if changed_count:
                recommendations.append(
                    make_action(
                        f"column::{column}::trim_text",
                        str(column),
                        "normalize_text",
                        f"`{column}`: Trim and normalize whitespace in {changed_count} values",
                        "Extra spaces create duplicate-looking categories that are actually different text values.",
                        {"values": changed_count},
                    )
                )
                series = normalized

        type_action_added = False
        if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
            numeric = parse_numeric_series(series)
            numeric_ratio = non_null_parse_ratio(numeric, series)
            if numeric_ratio >= NUMERIC_PARSE_THRESHOLD:
                recommendations.append(
                    make_action(
                        f"column::{column}::to_numeric",
                        str(column),
                        "convert_to_numeric",
                        f"`{column}`: Convert to numeric",
                        f"{numeric_ratio:.0%} of non-empty values parse as numbers, so keeping this column as text would block numeric analysis.",
                        {"parse_ratio": round(numeric_ratio, 4)},
                    )
                )
                series = numeric
                type_action_added = True

        if not type_action_added and (
            pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)
        ):
            parsed_dates = parse_datetime_series(series)
            datetime_ratio = non_null_parse_ratio(parsed_dates, series)
            if datetime_ratio >= DATETIME_PARSE_THRESHOLD:
                recommendations.append(
                    make_action(
                        f"column::{column}::to_datetime",
                        str(column),
                        "convert_to_datetime",
                        f"`{column}`: Convert to date/datetime",
                        f"{datetime_ratio:.0%} of non-empty values parse as dates, so this column should be treated as temporal data.",
                        {"parse_ratio": round(datetime_ratio, 4)},
                    )
                )
                series = parsed_dates

        missing_count = int(series.isna().sum())
        missing_percent = float(missing_count / row_count * 100)
        if missing_count and missing_percent >= MISSING_COLUMN_DROP_THRESHOLD:
            recommendations.append(
                make_action(
                    f"column::{column}::drop_high_missing",
                    str(column),
                    "drop_column",
                    f"`{column}`: Drop column because {missing_percent:.1f}% is missing",
                    f"The column crosses the {MISSING_COLUMN_DROP_THRESHOLD:.0f}% missing-value threshold, so imputation would mostly invent data.",
                    {"missing_count": missing_count, "missing_percent": round(missing_percent, 2)},
                )
            )
        elif missing_count:
            if pd.api.types.is_numeric_dtype(series):
                fill_method = "median"
                reason = "Median fill is robust to skew and extreme numeric values."
            elif pd.api.types.is_datetime64_any_dtype(series):
                fill_method = "most frequent date"
                reason = "The most frequent date preserves the observed pattern without inventing a new timestamp."
            else:
                fill_method = "most frequent value"
                reason = "Mode fill is conservative for categories because it uses an existing value."
            recommendations.append(
                make_action(
                    f"column::{column}::fill_missing",
                    str(column),
                    "fill_missing",
                    f"`{column}`: Fill {missing_count} missing values using {fill_method}",
                    reason,
                    {
                        "missing_count": missing_count,
                        "missing_percent": round(missing_percent, 2),
                        "fill_method": fill_method,
                    },
                )
            )

        summary = outlier_summary(series)
        if summary:
            recommendations.append(
                make_action(
                    f"column::{column}::cap_outliers",
                    str(column),
                    "cap_outliers",
                    f"`{column}`: Cap {summary['count']} numeric outliers",
                    "IQR capping limits extreme numeric values without deleting rows and does not assume a normal distribution.",
                    summary,
                )
            )

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "missing_cells": int(df.isna().sum().sum()),
        "duplicate_rows": duplicate_rows,
        "recommendations": recommendations,
    }


def current_column(original_column: str, rename_map: dict[str, str]) -> str:
    return rename_map.get(original_column, original_column)


def fill_value_for(series: pd.Series) -> tuple[Any, str]:
    if pd.api.types.is_numeric_dtype(series):
        return series.median(), "median"
    mode = series.mode(dropna=True)
    if mode.empty:
        return None, "none"
    if pd.api.types.is_datetime64_any_dtype(series):
        return mode.iloc[0], "most frequent date"
    return mode.iloc[0], "most frequent value"


def clean_csv(
    df: pd.DataFrame,
    recommendations: list[dict[str, Any]],
    selected_action_ids: set[str],
    dataset_name: str,
    edited_instructions: dict[str, str] | None = None,
    user_requirements: str = "",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    edited_instructions = edited_instructions or {}
    cleaned = df.copy()
    actions_by_name: dict[str, list[dict[str, Any]]] = {}
    for recommendation in recommendations:
        if recommendation["id"] in selected_action_ids:
            actions_by_name.setdefault(recommendation["action"], []).append(recommendation)

    applied: list[dict[str, Any]] = []

    rename_map: dict[str, str] = {}
    if actions_by_name.get("rename_column"):
        proposed = {
            item["column"]: item["details"]["new_name"]
            for item in actions_by_name["rename_column"]
            if item["column"] in cleaned.columns
        }
        final_names = []
        for column in cleaned.columns:
            final_names.append(proposed.get(str(column), str(column)))
        final_names = dedupe_names(final_names)
        rename_map = {str(old): new for old, new in zip(cleaned.columns, final_names) if str(old) != new}
        cleaned.columns = final_names
        if rename_map:
            applied.append(
                {
                    "change": "Renamed columns",
                    "columns": rename_map,
                    "instruction": edited_instructions.get("rename_columns", "Rename selected columns"),
                    "reason": "Selected column-name cleanup was applied to make headers consistent and machine-friendly.",
                }
            )

    for item in actions_by_name.get("normalize_null_tokens", []):
        column = current_column(item["column"], rename_map)
        if column not in cleaned.columns:
            continue
        mask = normalize_null_mask(cleaned[column])
        count = int(mask.sum())
        if count:
            cleaned.loc[mask, column] = pd.NA
            applied.append(
                {
                    "change": "Converted placeholder values to missing",
                    "column": column,
                    "values_changed": count,
                    "instruction": edited_instructions.get(item["id"], item["instruction"]),
                    "reason": item["reason"],
                }
            )

    if actions_by_name.get("remove_empty_rows"):
        before = len(cleaned)
        cleaned = cleaned.dropna(axis=0, how="all")
        removed = before - len(cleaned)
        if removed:
            applied.append(
                {
                    "change": "Removed fully empty rows",
                    "rows_removed": removed,
                    "instruction": edited_instructions.get(
                        actions_by_name["remove_empty_rows"][0]["id"],
                        actions_by_name["remove_empty_rows"][0]["instruction"],
                    ),
                    "reason": actions_by_name["remove_empty_rows"][0]["reason"],
                }
            )

    for item in actions_by_name.get("normalize_text", []):
        column = current_column(item["column"], rename_map)
        if column not in cleaned.columns:
            continue
        normalized = normalized_text(cleaned[column])
        diff = cleaned[column].astype("string").fillna("<NA>") != normalized.astype("string").fillna("<NA>")
        count = int(diff.sum())
        if count:
            cleaned[column] = normalized
            applied.append(
                {
                    "change": "Normalized text whitespace",
                    "column": column,
                    "values_changed": count,
                    "instruction": edited_instructions.get(item["id"], item["instruction"]),
                    "reason": item["reason"],
                }
            )

    for item in actions_by_name.get("convert_to_numeric", []):
        column = current_column(item["column"], rename_map)
        if column not in cleaned.columns:
            continue
        cleaned[column] = parse_numeric_series(cleaned[column])
        applied.append(
            {
                "change": "Converted column to numeric",
                "column": column,
                "instruction": edited_instructions.get(item["id"], item["instruction"]),
                "reason": item["reason"],
            }
        )

    for item in actions_by_name.get("convert_to_datetime", []):
        column = current_column(item["column"], rename_map)
        if column not in cleaned.columns:
            continue
        cleaned[column] = parse_datetime_series(cleaned[column])
        applied.append(
            {
                "change": "Converted column to date/datetime",
                "column": column,
                "instruction": edited_instructions.get(item["id"], item["instruction"]),
                "reason": item["reason"],
            }
        )

    for item in actions_by_name.get("drop_column", []):
        column = current_column(item["column"], rename_map)
        if column in cleaned.columns:
            cleaned = cleaned.drop(columns=[column])
            applied.append(
                {
                    "change": "Dropped high-missing column",
                    "column": column,
                    "instruction": edited_instructions.get(item["id"], item["instruction"]),
                    "reason": item["reason"],
                }
            )

    for item in actions_by_name.get("fill_missing", []):
        column = current_column(item["column"], rename_map)
        if column not in cleaned.columns:
            continue
        missing_count = int(cleaned[column].isna().sum())
        if not missing_count:
            continue
        value, method = fill_value_for(cleaned[column])
        if method == "none":
            continue
        cleaned[column] = cleaned[column].fillna(value)
        applied.append(
            {
                "change": "Filled missing values",
                "column": column,
                "values_changed": missing_count,
                "value_used": json_safe(value),
                "method": method,
                "instruction": edited_instructions.get(item["id"], item["instruction"]),
                "reason": item["reason"],
            }
        )

    for item in actions_by_name.get("cap_outliers", []):
        column = current_column(item["column"], rename_map)
        if column not in cleaned.columns:
            continue
        summary = outlier_summary(cleaned[column])
        if not summary:
            continue
        cleaned[column] = cleaned[column].clip(
            lower=summary["lower_bound"],
            upper=summary["upper_bound"],
        )
        applied.append(
            {
                "change": "Capped numeric outliers",
                "column": column,
                "values_changed": summary["count"],
                "lower_bound": summary["lower_bound"],
                "upper_bound": summary["upper_bound"],
                "instruction": edited_instructions.get(item["id"], item["instruction"]),
                "reason": item["reason"],
            }
        )

    if actions_by_name.get("remove_duplicate_rows"):
        before = len(cleaned)
        cleaned = cleaned.drop_duplicates(keep="first")
        removed = before - len(cleaned)
        if removed:
            applied.append(
                {
                    "change": "Removed exact duplicate rows",
                    "rows_removed": removed,
                    "instruction": edited_instructions.get(
                        actions_by_name["remove_duplicate_rows"][0]["id"],
                        actions_by_name["remove_duplicate_rows"][0]["instruction"],
                    ),
                    "reason": actions_by_name["remove_duplicate_rows"][0]["reason"],
                }
            )

    report = {
        "dataset": dataset_name,
        "original_rows": int(df.shape[0]),
        "original_columns": int(df.shape[1]),
        "cleaned_rows": int(cleaned.shape[0]),
        "cleaned_columns": int(cleaned.shape[1]),
        "rows_removed": int(df.shape[0] - cleaned.shape[0]),
        "columns_removed": int(df.shape[1] - cleaned.shape[1]),
        "selected_steps": sorted(selected_action_ids),
        "user_requirements": user_requirements,
        "changes": applied,
    }
    return cleaned, json_safe(report)
