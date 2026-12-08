from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

from ml_studio.core.features import (
    detect_binary_mapping,
    detect_symptom_slot_columns,
    is_datetime_series,
    is_numeric_string_series,
    is_text_or_list_series,
    normalize_symptom_token,
)

_TARGET_NAME_RE = re.compile(
    r"(?:^|_)(target|label|class|result|outcome|status|disease|diagnosis|condition|prognosis|illness|"
    r"churn|survived|survival|price|cost|salary|revenue|sales|score|grade|gpa|crash|trend|risk|"
    r"rain_tomorrow|next_day_rain|next_day_close|next_day_trend|species|category|y)(?:_usd|_pct|_c)?$",
    re.I,
)
_ID_NAME_RE = re.compile(r"^(?:id|.*_id|id_.*|unnamed:\s*\d+|index|row_?id|uuid|patient_?id|record_?id|sr_?no|s_?no)$", re.I)

_DOMAIN_ALIASES: dict[str, list[str]] = {
    "disease": ["disease", "diagnosis", "condition", "prognosis", "illness", "disorder", "ailment", "symptom", "medical", "sick", "health"],
    "result": ["pass", "fail", "result", "grade", "outcome", "top", "score", "marks", "gpa"],
    "churn": ["churn", "cancel", "leave", "attrition", "retention"],
    "price": ["price", "cost", "amount", "close", "value", "worth", "salary", "income", "revenue", "gold", "stock", "crash", "next_day_close"],
    "trend": ["trend", "crash", "direction", "up", "down", "movement", "next_day_trend"],
    "species": ["species", "class", "variety", "flower", "iris", "penguin"],
    "rain": ["rain", "rain_tomorrow", "next_day_rain", "weather", "precipitation", "temp", "temperature"],
    "survived": ["survived", "survival", "titanic", "alive"],
    "fraud": ["fraud", "spam", "scam", "default", "risk"],
}

_SYMPTOM_COLUMN_HINTS = {
    "fever", "cough", "headache", "fatigue", "nausea", "vomiting", "diarrhea", "chills",
    "sore_throat", "runny_nose", "sneezing", "body_aches", "shortness_of_breath", "wheezing",
    "rash", "skin_rash", "itching", "pain", "dizziness", "loss_of_taste", "loss_of_smell",
    "heartburn", "abdominal_pain", "chest_pain", "joint_pain", "ear_pain", "sinus_pressure",
}


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text).casefold()).strip()


def is_id_or_constant_column(series: pd.Series, name: str, total_rows: int) -> bool:
    if _ID_NAME_RE.match(str(name).strip()):
        return True
    nonnull = series.dropna()
    if len(nonnull) == 0:
        return True
    nunique = int(nonnull.nunique())
    if nunique <= 1:
        return True
    if not pd.api.types.is_numeric_dtype(series) and not is_numeric_string_series(series):
        # Unique string per row (e.g. names, hashes, timestamps) is not a useful general ML target
        if total_rows >= 10 and nunique >= total_rows * 0.95 and not is_text_or_list_series(series):
            return True
    return False


def analyze_dataset(frame: pd.DataFrame) -> dict[str, Any]:
    numeric = frame.select_dtypes(include=np.number).columns.tolist()
    categorical = [c for c in frame.columns if c not in numeric]
    missing = frame.isna().sum()
    candidates = []
    n_rows = len(frame)
    for column in frame.columns:
        series = frame[column]
        if is_id_or_constant_column(series, str(column), n_rows):
            continue
        if is_datetime_series(series):
            continue
        n = int(series.nunique(dropna=True))
        if n < 2:
            continue
        is_num = pd.api.types.is_numeric_dtype(series) or is_numeric_string_series(series)
        max_cls = max(30, int(n_rows * 0.35))
        if is_num or n <= max_cls:
            score = 4 if _TARGET_NAME_RE.search(str(column).strip()) else 0
            if not is_num and 2 <= n <= 25:
                score += 2
            elif is_num and n > 15:
                score += 1
            elif is_num and 2 <= n <= 10:
                score += 1
            # Slight preference for rightmost columns (classic CSV convention)
            if column == frame.columns[-1]:
                score += 1
            task, issue = problem_type(series.dropna())
            if issue is None:
                candidates.append({"column": column, "unique": n, "score": score, "task": task})
    candidates.sort(key=lambda x: (-x["score"], x["unique"]))
    return {
        "rows": n_rows,
        "columns": len(frame.columns),
        "missing": int(missing.sum()),
        "numeric": numeric,
        "categorical": categorical,
        "missing_by_column": missing[missing > 0].to_dict(),
        "candidates": candidates,
    }


def infer_target(text: str, columns: list[str]) -> str | None:
    if not text or not columns:
        return None
    normalized = text.casefold()
    norm_spaces = _norm(text)

    # 1. Exact column name (or normalized column name) mentioned in text
    for column in sorted(columns, key=lambda c: len(str(c)), reverse=True):
        col_cf = str(column).casefold()
        col_norm = _norm(column)
        if col_cf in normalized or (col_norm and f" {col_norm} " in f" {norm_spaces} "):
            return column

    # 2. Domain alias matching
    for target_key, words in _DOMAIN_ALIASES.items():
        if any(re.search(rf"\b{re.escape(w)}\b", norm_spaces) for w in words):
            # Prefer a column whose name directly matches the target_key or alias words
            for col in columns:
                col_norm = _norm(col)
                if target_key in col_norm or any(w in col_norm.split() for w in words):
                    return col
    return None


def problem_type(series: pd.Series) -> tuple[str, str | None]:
    clean = series.dropna()
    unique = int(clean.nunique())
    if unique < 2:
        return "invalid", "The target needs at least two distinct values."
    if pd.api.types.is_bool_dtype(clean):
        return "binary classification", None
    if pd.api.types.is_numeric_dtype(clean):
        if unique > 15:
            return "regression", None
        return ("binary classification" if unique == 2 else "multiclass classification"), None
    # Check numeric strings
    if is_numeric_string_series(clean):
        nums = pd.to_numeric(clean.astype(str).str.replace(",", "", regex=False).str.replace("$", "", regex=False), errors="coerce").dropna()
        if nums.nunique() > 15:
            return "regression", None
    max_classes = max(50, int(len(clean) * 0.45))
    if unique > max_classes:
        return "invalid", "The target has too many distinct text values; choose a classification label or a numeric target."
    return ("binary classification" if unique == 2 else "multiclass classification"), None


def detect_symptom_dataset(frame: pd.DataFrame, target: str | None = None, description: str = "") -> dict[str, Any]:
    """Detect whether a dataset represents a symptom-to-disease task and identify its schema."""
    cols = list(frame.columns)
    desc_lower = (description or "").casefold()
    target_lower = (target or "").casefold()

    target_is_disease = bool(re.search(r"(disease|diagnosis|condition|prognosis|illness|disorder|ailment)", target_lower))
    desc_is_symptom = bool(re.search(r"(symptom|disease|diagnos|illness|medical|sick|ailment)", desc_lower))

    feature_cols = [c for c in cols if c != target]
    slot_cols = detect_symptom_slot_columns(frame, feature_cols)
    if slot_cols:
        vocab: set[str] = set()
        for col in slot_cols:
            for val in frame[col].dropna().tolist():
                for part in re.split(r"[,;|]+", str(val)):
                    tok = normalize_symptom_token(part)
                    if tok:
                        vocab.add(tok)
        return {
            "is_symptom": True,
            "mode": "slot_columns",
            "symptom_columns": slot_cols,
            "other_columns": [c for c in feature_cols if c not in slot_cols],
            "available_symptoms": sorted(vocab),
        }

    # Check for a text column of comma-separated symptoms
    for col in feature_cols:
        col_norm = _norm(col)
        if ("symptom" in col_norm or "complaint" in col_norm) and is_text_or_list_series(frame[col]):
            return {
                "is_symptom": True,
                "mode": "text_column",
                "symptom_columns": [col],
                "other_columns": [c for c in feature_cols if c != col],
                "available_symptoms": [],
            }

    # Check for binary symptom indicator columns
    binary_cols: list[str] = []
    symptom_named_count = 0
    for col in feature_cols:
        is_bin, _, _ = detect_binary_mapping(frame[col])
        if is_bin:
            binary_cols.append(col)
            col_key = str(col).strip().lower().replace(" ", "_")
            if col_key in _SYMPTOM_COLUMN_HINTS or any(h in col_key for h in ("pain", "ache", "fever", "cough", "rash", "itch", "nausea", "sore", "breath", "sweat", "fatigue", "swelling")):
                symptom_named_count += 1

    if len(binary_cols) >= 3 and (target_is_disease or desc_is_symptom or symptom_named_count >= 3):
        return {
            "is_symptom": True,
            "mode": "binary_columns",
            "symptom_columns": binary_cols,
            "other_columns": [c for c in feature_cols if c not in binary_cols],
            "available_symptoms": binary_cols,
        }

    return {
        "is_symptom": bool(target_is_disease and desc_is_symptom),
        "mode": "general",
        "symptom_columns": [],
        "other_columns": feature_cols,
        "available_symptoms": [],
    }


def recommend_targets(frame: pd.DataFrame, prompt: str = "") -> dict[str, Any]:
    """Analyze a dataset + user goal to either recommend a target or ask the user to clarify."""
    summary = analyze_dataset(frame)
    candidates = summary["candidates"]
    cols = list(frame.columns)
    n_rows = len(frame)

    ignored = [c for c in cols if is_id_or_constant_column(frame[c], str(c), n_rows)]
    prompt_match = infer_target(prompt, cols) if prompt else None
    if prompt_match and prompt_match in ignored:
        prompt_match = None

    recommended: str | None = None
    needs_clarification = False
    question: str | None = None

    if prompt_match and any(c["column"] == prompt_match for c in candidates):
        recommended = prompt_match
        needs_clarification = False
    elif len(candidates) == 1:
        recommended = candidates[0]["column"]
        needs_clarification = False
    elif len(candidates) >= 2:
        top = candidates[0]
        second = candidates[1]
        # Clear single target-named column (e.g. Disease/Churn) with no competing target-named columns
        if top["score"] >= 5 and second["score"] < 4:
            recommended = top["column"]
            needs_clarification = False
        else:
            recommended = top["column"]
            needs_clarification = True
            option_labels = ", ".join(f"**{c['column']}** ({c['task']})" for c in candidates[:4])
            question = f"I found multiple columns you might want to predict: {option_labels}. Which column should I predict?"
    else:
        recommended = cols[-1] if cols else None
        needs_clarification = bool(cols)
        question = "I couldn't automatically tell which column is the prediction target. Please pick the column you want to predict below."

    suggested_features = [c for c in cols if c != recommended and c not in ignored]
    if not suggested_features:
        suggested_features = [c for c in cols if c != recommended]

    symptom_info = detect_symptom_dataset(frame, target=recommended, description=prompt)
    return {
        "recommended": recommended,
        "candidates": candidates,
        "needs_clarification": needs_clarification,
        "question": question,
        "suggested_features": suggested_features,
        "ignored_columns": ignored,
        "symptom_info": symptom_info,
    }


def parse_chat_prediction_input(
    text: str,
    features: list[str],
    schema: list[dict[str, Any]],
    symptom_info: dict[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, list[str]]:
    """Parse user chat text into a single prediction row when the user describes inputs or symptoms."""
    if not text or not features:
        return None, []
    lowered = text.casefold()
    row: dict[str, Any] = {}
    matched_items: list[str] = []

    # 1. Explicit key=value or key: value pairs (e.g. "Study Hours=7, Attendance=90")
    kv_matches = re.findall(r"([A-Za-z0-9_ ]+?)\s*[:=]\s*([^,;\n]+)", text)
    kv_map = {_norm(k): v.strip() for k, v in kv_matches}

    schema_by_name = {item["name"]: item for item in schema if item.get("name") != "__symptom_slots__"}
    slot_entry = next((item for item in schema if item.get("kind") == "symptom_slots"), None)

    for item in schema:
        name = item["name"]
        kind = item["kind"]
        if kind == "symptom_slots":
            continue
        norm_name = _norm(name)
        if norm_name in kv_map:
            raw_val = kv_map[norm_name]
            if kind == "numeric":
                try:
                    row[name] = float(raw_val)
                    matched_items.append(f"{name}={raw_val}")
                    continue
                except ValueError:
                    pass
            elif kind == "binary":
                is_pos = raw_val.strip().lower() in {"1", "yes", "true", "y", "present"}
                row[name] = item["positive_value"] if is_pos else item["negative_value"]
                matched_items.append(f"{name}={'Yes' if is_pos else 'No'}")
                continue
            else:
                row[name] = raw_val
                matched_items.append(f"{name}={raw_val}")
                continue

        # Defaults
        if kind == "numeric":
            row[name] = item.get("median", 0.0)
        elif kind == "binary":
            row[name] = item.get("negative_value", 0)
        else:
            row[name] = item.get("default", "")

    # 2. Natural-language symptom matching
    if symptom_info and symptom_info.get("is_symptom"):
        mode = symptom_info.get("mode")
        if mode == "binary_columns":
            for col in symptom_info.get("symptom_columns", []):
                col_phrase = _norm(col)
                if col_phrase and re.search(rf"\b{re.escape(col_phrase)}\b", _norm(text)):
                    item = schema_by_name.get(col, {})
                    row[col] = item.get("positive_value", 1)
                    matched_items.append(col.replace("_", " "))
        elif mode == "slot_columns" and slot_entry:
            chosen: list[str] = []
            text_norm = _norm(text)
            for sym in slot_entry.get("symptoms", []):
                sym_norm = _norm(sym)
                if sym_norm and re.search(rf"\b{re.escape(sym_norm)}\b", text_norm):
                    chosen.append(sym)
                    matched_items.append(sym)
            slot_cols = slot_entry["columns"]
            for i, col in enumerate(slot_cols):
                row[col] = None
            if chosen:
                for i, sym in enumerate(chosen):
                    target_col = slot_cols[min(i, len(slot_cols) - 1)]
                    row[target_col] = sym if row[target_col] is None else f"{row[target_col]}, {sym}"
        elif mode == "text_column":
            for col in symptom_info.get("symptom_columns", []):
                row[col] = text.strip()
                matched_items.append(text.strip())

    # Also match "predict ..." with inline numbers matching feature names
    if not matched_items:
        for feat in features:
            item = schema_by_name.get(feat)
            if not item or item["kind"] != "numeric":
                continue
            feat_norm = _norm(feat)
            m = re.search(rf"\b{re.escape(feat_norm)}\b\s*(?:is|of|=|:)?\s*(-?\d+(?:\.\d+)?)", _norm(text))
            if m:
                row[feat] = float(m.group(1))
                matched_items.append(f"{feat}={m.group(1)}")

    if not matched_items:
        return None, []
    return row, matched_items
