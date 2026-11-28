from __future__ import annotations

import re

import numpy as np
import pandas as pd


def analyze_dataset(frame: pd.DataFrame) -> dict:
    numeric = frame.select_dtypes(include=np.number).columns.tolist()
    categorical = [c for c in frame.columns if c not in numeric]
    missing = frame.isna().sum()
    candidates = []
    for column in frame.columns:
        n = frame[column].nunique(dropna=True)
        if 1 < n <= max(20, int(len(frame) * .2)):
            score = (3 if re.search(r"(target|label|class|result|outcome|status|y)$", str(column), re.I) else 0)
            score += 1 if n <= 10 else 0
            candidates.append({"column": column, "unique": int(n), "score": score})
    candidates.sort(key=lambda x: (-x["score"], x["unique"]))
    return {"rows": len(frame), "columns": len(frame.columns), "missing": int(missing.sum()), "numeric": numeric, "categorical": categorical, "missing_by_column": missing[missing > 0].to_dict(), "candidates": candidates}


def infer_target(text: str, columns: list[str]) -> str | None:
    normalized = text.casefold()
    for column in sorted(columns, key=len, reverse=True):
        if column.casefold() in normalized:
            return column
    aliases = {"pass": ["pass", "fail", "result", "grade"], "churn": ["churn", "cancel", "leave"], "price": ["price", "cost", "amount"], "species": ["species", "class"]}
    for target, words in aliases.items():
        if target in normalized or any(word in normalized for word in words) and any(w in normalized for w in ("predict", "forecast", "estimate")):
            found = next((c for c in columns if target in c.casefold() or any(w in c.casefold() for w in words)), None)
            if found:
                return found
    return None


def problem_type(series: pd.Series) -> tuple[str, str | None]:
    unique = series.nunique(dropna=True)
    if unique < 2:
        return "invalid", "The target needs at least two distinct values."
    if pd.api.types.is_numeric_dtype(series) and unique > 15:
        return "regression", None
    if unique > min(50, max(20, int(len(series) * .2))):
        return "invalid", "The target has many distinct values; choose a classification label or a continuous numeric target."
    return ("binary classification" if unique == 2 else "multiclass classification"), None
