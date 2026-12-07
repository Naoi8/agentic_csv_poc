"""Deterministic pandas-based tools for CSV analysis (no agent framework).

Every tool returns plain JSON-serialisable Python objects so the agent can
pass the results straight back into the LLM context.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

DATA_PATH = Path(__file__).resolve().parent / "data" / "sales_data.csv"

_DF_CACHE: pd.DataFrame | None = None

VALID_OPERATIONS = ("sum", "mean", "max", "min", "count")


def _load_df() -> pd.DataFrame:
    """Load (and cache) the dataset."""
    global _DF_CACHE
    if _DF_CACHE is None:
        if not DATA_PATH.exists():
            raise FileNotFoundError(
                f"Dataset not found at {DATA_PATH}. "
                "Run `python data/generate_data.py` first."
            )
        _DF_CACHE = pd.read_csv(DATA_PATH)
    return _DF_CACHE


def _json_safe(value):
    """Recursively convert a value into plain JSON-serialisable Python types."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    try:
        if pd.isna(value):  # NaN / NaT / None
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value)
    if hasattr(value, "item"):  # numpy scalar -> Python scalar
        return _json_safe(value.item())
    return str(value)


def get_dataset_info() -> dict:
    """Return schema overview: columns, dtypes, row count, missing counts."""
    df = _load_df()
    return {
        "columns": list(df.columns),
        "dtypes": {str(col): str(dtype) for col, dtype in df.dtypes.items()},
        "row_count": int(len(df)),
        "missing_values": {str(col): int(df[col].isna().sum()) for col in df.columns},
    }


def filter_and_aggregate(
    column: str,
    operation: str,
    filter_col: str | None = None,
    filter_val: str | None = None,
) -> dict:
    """Optionally filter rows, then aggregate a column (sum/mean/max/min/count)."""
    df = _load_df()

    if column not in df.columns:
        raise ValueError(
            f"Column '{column}' does not exist. Available columns: {list(df.columns)}"
        )

    operation = str(operation or "").strip().lower()
    if operation not in VALID_OPERATIONS:
        raise ValueError(
            f"Operation '{operation}' is not supported. "
            f"Use one of: {list(VALID_OPERATIONS)}"
        )

    filtered = df
    if filter_col is not None:
        if filter_col not in df.columns:
            raise ValueError(
                f"Filter column '{filter_col}' does not exist. "
                f"Available columns: {list(df.columns)}"
            )
        if filter_val is None:
            raise ValueError("filter_val must be provided when filter_col is set.")

        series = filtered[filter_col]
        if pd.api.types.is_numeric_dtype(series):
            try:
                numeric_val = float(filter_val)
            except (TypeError, ValueError):
                raise ValueError(
                    f"Filter value '{filter_val}' is not numeric, "
                    f"but column '{filter_col}' is numeric."
                )
            filtered = filtered[series == numeric_val]
        else:
            filtered = filtered[series.astype(str).str.strip() == str(filter_val).strip()]

        if filtered.empty:
            available = sorted({str(v) for v in df[filter_col].dropna().unique()})
            raise ValueError(
                f"Filter value '{filter_val}' not found in column '{filter_col}'. "
                f"Available values: {available}"
            )

    if operation == "count":
        result = int(filtered[column].count())
    else:
        result = _json_safe(getattr(filtered[column], operation)())

    return {
        "column": column,
        "operation": operation,
        "filter": (
            {"column": filter_col, "value": filter_val} if filter_col is not None else None
        ),
        "rows_after_filter": int(len(filtered)),
        "result": result,
    }


def find_anomalies(column: str) -> dict:
    """Count and sample rows where `column` is negative or NaN."""
    df = _load_df()
    if column not in df.columns:
        raise ValueError(
            f"Column '{column}' does not exist. Available columns: {list(df.columns)}"
        )

    numeric = pd.to_numeric(df[column], errors="coerce")
    negative_mask = numeric < 0
    nan_mask = df[column].isna()
    anomalies = df[negative_mask | nan_mask]

    examples = [_json_safe(row.to_dict()) for _, row in anomalies.head(5).iterrows()]

    return {
        "column": column,
        "negative_count": int(negative_mask.sum()),
        "nan_count": int(nan_mask.sum()),
        "total_anomalies": int((negative_mask | nan_mask).sum()),
        "examples": examples,
    }


TOOL_REGISTRY = {
    "get_dataset_info": get_dataset_info,
    "filter_and_aggregate": filter_and_aggregate,
    "find_anomalies": find_anomalies,
}

TOOL_DESCRIPTIONS = [
    {
        "name": "get_dataset_info",
        "description": (
            "Return the dataset schema: column names, data types, row count and the "
            "number of missing values per column. Call this first whenever you are "
            "unsure about column names."
        ),
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "filter_and_aggregate",
        "description": (
            "Optionally filter the dataset by a column value, then compute an aggregate "
            "(sum, mean, max, min or count) on a chosen column."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "column": {"type": "string", "description": "Column to aggregate."},
                "operation": {
                    "type": "string",
                    "enum": ["sum", "mean", "max", "min", "count"],
                    "description": "Aggregation to compute.",
                },
                "filter_col": {
                    "type": "string",
                    "description": "Optional column to filter by.",
                },
                "filter_val": {
                    "type": "string",
                    "description": "Value to match in filter_col.",
                },
            },
            "required": ["column", "operation"],
        },
    },
    {
        "name": "find_anomalies",
        "description": (
            "Count and return example rows where the given column is negative or NaN "
            "(missing). Use it to detect data-quality problems."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "column": {"type": "string", "description": "Column to inspect."},
            },
            "required": ["column"],
        },
    },
]
