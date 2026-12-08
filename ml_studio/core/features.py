from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer

_EMPTY_SYMPTOM_TOKENS = {"", "none", "nan", "null", "na", "n/a", "0", "no", "false", "absent"}
_BINARY_POSITIVE = {"1", "yes", "y", "true", "t", "present", "positive", "pos"}
_BINARY_NEGATIVE = {"0", "no", "n", "false", "f", "absent", "negative", "neg"}
_SLOT_NAME_RE = re.compile(r"^(?:symptom|sym|sign|complaint)[_\s-]?\d+$", re.I)


class DataFrameCleaner(BaseEstimator, TransformerMixin):
    """Apply consistent column type coercions across train, test, and prediction."""

    def __init__(self, features: list[str], numeric_cols: list[str], categorical_cols: list[str], slot_cols: list[str], text_cols: list[str]) -> None:
        self.features = features
        self.numeric_cols = numeric_cols
        self.categorical_cols = categorical_cols
        self.slot_cols = slot_cols
        self.text_cols = text_cols

    def fit(self, X: pd.DataFrame, y: Any = None) -> "DataFrameCleaner":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        work = X[self.features].copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=self.features)
        for col in self.numeric_cols:
            s = work[col]
            if pd.api.types.is_bool_dtype(s):
                work[col] = s.astype(float)
            elif not pd.api.types.is_numeric_dtype(s):
                cleaned = s.astype(str).str.strip().str.replace(",", "", regex=False).str.replace("$", "", regex=False)
                # Map boolean strings cleanly if present
                lowered = cleaned.str.lower()
                mapped = lowered.map({"true": 1.0, "false": 0.0, "yes": 1.0, "no": 0.0})
                work[col] = mapped.where(mapped.notna(), pd.to_numeric(cleaned, errors="coerce"))
            else:
                work[col] = pd.to_numeric(s, errors="coerce")
        for col in self.categorical_cols:
            s = work[col]
            work[col] = s.where(s.isna(), s.astype(str).str.strip())
        for col in self.slot_cols + self.text_cols:
            s = work[col]
            work[col] = s.where(s.isna(), s.astype(str))
        return work


def normalize_symptom_token(value: Any) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    text = str(value).strip().lower()
    text = re.sub(r"[_-]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return "" if text in _EMPTY_SYMPTOM_TOKENS else text


class DateFeatureExtractor(BaseEstimator, TransformerMixin):
    """Extract numeric calendar features from date/datetime columns."""

    def fit(self, X: pd.DataFrame | np.ndarray, y: Any = None) -> "DateFeatureExtractor":
        if isinstance(X, pd.DataFrame):
            self.input_columns_ = list(X.columns)
        else:
            arr = np.asarray(X)
            cols = arr.shape[1] if arr.ndim == 2 else 1
            self.input_columns_ = [f"date_{i}" for i in range(cols)]
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=self.input_columns_)
        parts: list[np.ndarray] = []
        for col in frame.columns:
            parsed = pd.to_datetime(frame[col], errors="coerce", format="mixed")
            arr = np.column_stack([
                parsed.dt.year.to_numpy(dtype=float),
                parsed.dt.month.to_numpy(dtype=float),
                parsed.dt.day.to_numpy(dtype=float),
                parsed.dt.dayofweek.to_numpy(dtype=float),
                parsed.dt.hour.to_numpy(dtype=float),
            ])
            parts.append(arr)
        return np.hstack(parts) if parts else np.empty((len(frame), 0), dtype=float)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        cols = list(input_features) if input_features is not None else getattr(self, "input_columns_", ["date"])
        names = [f"{col}_{suffix}" for col in cols for suffix in ("year", "month", "day", "dayofweek", "hour")]
        return np.asarray(names, dtype=object)


class SymptomSlotEncoder(BaseEstimator, TransformerMixin):
    """Encode multi-slot symptom columns (e.g. Symptom_1..Symptom_N) into a multi-hot matrix."""

    def fit(self, X: pd.DataFrame | np.ndarray, y: Any = None) -> "SymptomSlotEncoder":
        frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        vocab: set[str] = set()
        for col in frame.columns:
            for val in frame[col].dropna().tolist():
                for part in re.split(r"[,;|]+", str(val)):
                    token = normalize_symptom_token(part)
                    if token:
                        vocab.add(token)
        self.symptoms_ = sorted(vocab)
        self._index = {sym: idx for idx, sym in enumerate(self.symptoms_)}
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        out = np.zeros((len(frame), len(self.symptoms_)), dtype=float)
        if not self.symptoms_:
            return out
        for row_idx, row in enumerate(frame.itertuples(index=False, name=None)):
            for val in row:
                if val is None or (isinstance(val, float) and np.isnan(val)):
                    continue
                for part in re.split(r"[,;|]+", str(val)):
                    token = normalize_symptom_token(part)
                    col_idx = self._index.get(token)
                    if col_idx is not None:
                        out[row_idx, col_idx] = 1.0
        return out

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.asarray([f"symptom_{s.replace(' ', '_')}" for s in self.symptoms_], dtype=object)


class SymptomTextEncoder(BaseEstimator, TransformerMixin):
    """Dense TF-IDF encoder for delimited symptom lists or short clinical text columns."""

    def __init__(self, max_features: int = 300) -> None:
        self.max_features = max_features

    def _prepare(self, X: pd.DataFrame | np.ndarray) -> list[str]:
        if isinstance(X, pd.DataFrame):
            series = X.iloc[:, 0]
        else:
            arr = np.asarray(X)
            series = pd.Series(arr[:, 0] if arr.ndim == 2 else arr)
        cleaned = series.fillna("").astype(str).str.replace("_", " ", regex=False)
        return cleaned.tolist()

    def fit(self, X: pd.DataFrame | np.ndarray, y: Any = None) -> "SymptomTextEncoder":
        texts = self._prepare(X)
        self.vectorizer_ = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            max_features=self.max_features,
            token_pattern=r"(?u)\b[a-zA-Z0-9]+\b",
        )
        try:
            self.vectorizer_.fit(texts)
            self._empty = False
        except ValueError:
            self._empty = True
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        texts = self._prepare(X)
        if getattr(self, "_empty", False):
            return np.zeros((len(texts), 1), dtype=float)
        return self.vectorizer_.transform(texts).toarray()

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        if getattr(self, "_empty", False):
            return np.asarray(["text_empty"], dtype=object)
        return self.vectorizer_.get_feature_names_out()


def is_datetime_series(series: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return False
    sample = series.dropna().astype(str).str.strip()
    sample = sample[sample != ""]
    if len(sample) < 3:
        return False
    sample = sample.head(100)
    # Reject pure numbers disguised as strings
    if pd.to_numeric(sample.str.replace(",", "", regex=False), errors="coerce").notna().mean() >= 0.7:
        return False
    # Require date-like separators or month names
    has_date_shape = sample.str.contains(r"[-/:T]|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)", case=False, regex=True).mean() >= 0.7
    if not has_date_shape:
        return False
    parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    return float(parsed.notna().mean()) >= 0.8


def is_numeric_string_series(series: pd.Series) -> bool:
    if pd.api.types.is_numeric_dtype(series):
        return True
    if pd.api.types.is_bool_dtype(series):
        return False
    sample = series.dropna().astype(str).str.strip()
    sample = sample[sample != ""]
    if len(sample) == 0:
        return False
    sample = sample.head(200).str.replace(",", "", regex=False).str.replace("$", "", regex=False)
    parsed = pd.to_numeric(sample, errors="coerce")
    return float(parsed.notna().mean()) >= 0.85


def is_text_or_list_series(series: pd.Series) -> bool:
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return False
    sample = series.dropna().astype(str).str.strip()
    sample = sample[sample != ""]
    if len(sample) < 4:
        return False
    has_delimiters = float(sample.str.contains(r"[,;|]", regex=True).mean()) >= 0.25
    avg_words = float(sample.str.split().str.len().mean())
    unique_ratio = float(sample.nunique() / max(1, len(sample)))
    return has_delimiters or (avg_words >= 3.0 and unique_ratio >= 0.35 and sample.nunique() > 10)


def detect_binary_mapping(series: pd.Series) -> tuple[bool, Any, Any]:
    """Return (is_binary, positive_value, negative_value) for binary columns."""
    nonnull = series.dropna()
    if nonnull.empty:
        return False, None, None
    if pd.api.types.is_bool_dtype(nonnull):
        return True, True, False
    unique_vals = nonnull.unique().tolist()
    if len(unique_vals) <= 2:
        if pd.api.types.is_numeric_dtype(nonnull):
            nums = set(float(v) for v in unique_vals)
            if nums.issubset({0.0, 1.0}):
                return True, 1, 0
        lowered = {str(v).strip().lower(): v for v in unique_vals}
        pos = next((orig for low, orig in lowered.items() if low in _BINARY_POSITIVE), None)
        neg = next((orig for low, orig in lowered.items() if low in _BINARY_NEGATIVE), None)
        if pos is not None and neg is not None:
            return True, pos, neg
        if pos is not None and len(unique_vals) == 1:
            return True, pos, 0 if isinstance(pos, (int, float)) else "No"
        if neg is not None and len(unique_vals) == 1:
            return True, 1 if isinstance(neg, (int, float)) else "Yes", neg
    return False, None, None


def detect_symptom_slot_columns(df: pd.DataFrame, features: list[str]) -> list[str]:
    """Detect columns like Symptom_1..Symptom_N holding symptom names across slots."""
    named_slots = [c for c in features if _SLOT_NAME_RE.match(str(c).strip())]
    if len(named_slots) >= 2:
        return named_slots
    # Also detect unnamed multi-slot symptom sets with high shared vocabulary
    text_cols = [c for c in features if not pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]
    if len(text_cols) >= 3:
        col_vocabs: dict[str, set[str]] = {}
        for c in text_cols:
            vals = {normalize_symptom_token(v) for v in df[c].dropna().tolist()}
            vals.discard("")
            if vals:
                col_vocabs[c] = vals
        if len(col_vocabs) >= 3:
            first_cols = list(col_vocabs.keys())
            shared = sum(
                1 for i, c1 in enumerate(first_cols)
                for c2 in first_cols[i + 1:]
                if len(col_vocabs[c1] & col_vocabs[c2]) >= 2
            )
            if shared >= 2 and all("symptom" in str(c).lower() for c in first_cols[:2]):
                return first_cols
    return []


def coerce_dataframe_for_training(df: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Classify features into numeric, datetime, symptom_slots, text, and categorical columns."""
    work = df[features].copy()
    slot_cols = detect_symptom_slot_columns(work, features)
    remaining = [c for c in features if c not in slot_cols]

    numeric_cols: list[str] = []
    datetime_cols: list[str] = []
    text_cols: list[str] = []
    categorical_cols: list[str] = []

    for col in remaining:
        series = work[col]
        if pd.api.types.is_bool_dtype(series):
            work[col] = series.astype(float)
            numeric_cols.append(col)
        elif pd.api.types.is_numeric_dtype(series):
            work[col] = pd.to_numeric(series, errors="coerce")
            numeric_cols.append(col)
        elif is_datetime_series(series):
            datetime_cols.append(col)
        elif is_numeric_string_series(series):
            cleaned = series.astype(str).str.strip().str.replace(",", "", regex=False).str.replace("$", "", regex=False)
            work[col] = pd.to_numeric(cleaned, errors="coerce")
            numeric_cols.append(col)
        elif is_text_or_list_series(series):
            text_cols.append(col)
        else:
            work[col] = series.where(series.isna(), series.astype(str).str.strip())
            categorical_cols.append(col)

    for col in slot_cols:
        work[col] = work[col].where(work[col].isna(), work[col].astype(str))

    groups = {
        "numeric": numeric_cols,
        "datetime": datetime_cols,
        "symptom_slots": slot_cols,
        "text": text_cols,
        "categorical": categorical_cols,
    }
    return work, groups


def build_feature_schema(df: pd.DataFrame, features: list[str], groups: dict[str, list[str]]) -> list[dict[str, Any]]:
    """Build serializable feature metadata so prediction UI works even without the raw dataframe."""
    schema: list[dict[str, Any]] = []
    slot_cols = groups.get("symptom_slots", [])
    if slot_cols:
        vocab: set[str] = set()
        for col in slot_cols:
            for val in df[col].dropna().tolist():
                tok = normalize_symptom_token(val)
                if tok:
                    vocab.add(tok)
        schema.append({
            "name": "__symptom_slots__",
            "kind": "symptom_slots",
            "columns": slot_cols,
            "symptoms": sorted(vocab),
        })

    for col in features:
        if col in slot_cols:
            continue
        series = df[col]
        is_bin, pos_val, neg_val = detect_binary_mapping(series)
        if is_bin:
            schema.append({
                "name": col,
                "kind": "binary",
                "positive_value": pos_val,
                "negative_value": neg_val,
                "default": False,
            })
        elif col in groups.get("numeric", []):
            nonnull = pd.to_numeric(series, errors="coerce").dropna()
            schema.append({
                "name": col,
                "kind": "numeric",
                "median": float(nonnull.median()) if len(nonnull) else 0.0,
                "min": float(nonnull.min()) if len(nonnull) else 0.0,
                "max": float(nonnull.max()) if len(nonnull) else 100.0,
            })
        elif col in groups.get("datetime", []):
            nonnull = series.dropna().astype(str)
            schema.append({
                "name": col,
                "kind": "datetime",
                "default": str(nonnull.iloc[-1]) if len(nonnull) else "2025-01-01",
            })
        elif col in groups.get("text", []):
            tokens: set[str] = set()
            for item in series.dropna().astype(str).head(500):
                for part in re.split(r"[,;|]+", item):
                    tok = normalize_symptom_token(part)
                    if tok and len(tok) <= 60:
                        tokens.add(tok)
            schema.append({
                "name": col,
                "kind": "text",
                "suggestions": sorted(tokens)[:200],
                "default": str(series.dropna().iloc[0]) if len(series.dropna()) else "",
            })
        else:
            options = sorted(series.dropna().astype(str).str.strip().unique().tolist())[:500]
            schema.append({
                "name": col,
                "kind": "categorical",
                "options": options,
                "default": options[0] if options else "",
            })
    return schema
