from __future__ import annotations

import math
import warnings
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from ml_studio.core.analyzer import detect_symptom_dataset, problem_type
from ml_studio.core.features import (
    DataFrameCleaner,
    DateFeatureExtractor,
    SymptomSlotEncoder,
    SymptomTextEncoder,
    build_feature_schema,
    coerce_dataframe_for_training,
)


def train_models(
    frame: pd.DataFrame,
    target: str,
    test_size: float = 0.2,
    random_state: int = 42,
    num_models: int | None = None,
    feature_columns: list[str] | None = None,
    progress_callback=None,
) -> dict[str, Any]:
    data = frame.dropna(subset=[target]).copy()
    if not pd.api.types.is_numeric_dtype(data[target]) and not pd.api.types.is_bool_dtype(data[target]):
        data[target] = data[target].astype(str).str.strip()
        data = data[data[target] != ""].copy()

    if len(data) < 8:
        raise ValueError("Add at least 8 complete examples for the selected target before training.")

    features = [c for c in data.columns if c != target] if feature_columns is None else list(dict.fromkeys(feature_columns))
    missing_features = [c for c in features if c not in data.columns]
    if missing_features:
        raise ValueError(f"These selected input columns are missing from the dataset: {', '.join(missing_features)}")
    if target in features:
        raise ValueError("The prediction target cannot also be selected as an input feature.")
    if not features:
        raise ValueError("Add at least one input feature besides the target column.")

    task, issue = problem_type(data[target])
    if issue:
        raise ValueError(issue)

    # Coerce target if numeric strings in a regression task
    if task == "regression" and not pd.api.types.is_numeric_dtype(data[target]):
        data[target] = pd.to_numeric(
            data[target].astype(str).str.replace(",", "", regex=False).str.replace("$", "", regex=False),
            errors="coerce",
        )
        data = data.dropna(subset=[target]).copy()
        if len(data) < 8:
            raise ValueError("Add at least 8 valid numeric target rows before training.")

    # Inspect feature types & build schema before splitting
    coerced_preview, groups = coerce_dataframe_for_training(data, features)
    feature_schema = build_feature_schema(data, features, groups)
    symptom_info = detect_symptom_dataset(data, target=target)

    X = data[features].copy()
    y = data[target]
    notes: list[str] = []

    if task.endswith("classification"):
        counts = y.value_counts()
        singletons = counts[counts < 2].index.tolist()
        if singletons:
            multi_mask = ~y.isin(singletons)
            X_multi, y_multi = X.loc[multi_mask], y.loc[multi_mask]
            X_single, y_single = X.loc[~multi_mask], y.loc[~multi_mask]
            if len(y_multi) < 4 or y_multi.nunique() < 2:
                raise ValueError("Each target class needs at least two examples (or add more repeated examples) so the model can learn and evaluate fairly.")
            notes.append(f"{len(singletons)} rare class(es) had only 1 row and were kept in the training set only.")
        else:
            X_multi, y_multi = X, y
            X_single, y_single = X.iloc[0:0], y.iloc[0:0]

        n_classes = int(y_multi.nunique())
        requested_test_rows = math.ceil(len(y_multi) * test_size)
        if len(y_multi) >= 2 * n_classes:
            effective_test_rows = max(requested_test_rows, n_classes)
            effective_test_rows = min(effective_test_rows, len(y_multi) - n_classes)
            if effective_test_rows > requested_test_rows:
                notes.append(f"Adjusted held-out test rows from {requested_test_rows} to {effective_test_rows} so all {n_classes} classes appear in evaluation.")
            X_train, X_test, y_train, y_test = train_test_split(
                X_multi, y_multi, test_size=effective_test_rows, random_state=random_state, stratify=y_multi
            )
        else:
            notes.append("Dataset has many classes relative to row count; used a non-stratified split so training could proceed.")
            X_train, X_test, y_train, y_test = train_test_split(
                X_multi, y_multi, test_size=test_size, random_state=random_state, stratify=None
            )

        if len(X_single):
            X_train = pd.concat([X_train, X_single], axis=0)
            y_train = pd.concat([y_train, y_single], axis=0)
    else:
        if math.ceil(len(y) * test_size) < 2 or len(y) - math.ceil(len(y) * test_size) < 2:
            raise ValueError("Use more examples or a larger test split so regression has at least two rows in both sets.")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=None
        )

    numeric_cols = groups["numeric"]
    datetime_cols = groups["datetime"]
    slot_cols = groups["symptom_slots"]
    text_cols = groups["text"]
    categorical_cols = groups["categorical"]

    transformers = []
    if numeric_cols:
        transformers.append(
            ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric_cols)
        )
    if datetime_cols:
        transformers.append(
            ("datetime", Pipeline([("extract", DateFeatureExtractor()), ("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), datetime_cols)
        )
    if slot_cols:
        transformers.append(("symptom_slots", SymptomSlotEncoder(), slot_cols))
    for idx, tcol in enumerate(text_cols):
        transformers.append((f"text_{idx}", SymptomTextEncoder(max_features=300), [tcol]))
    if categorical_cols:
        transformers.append(
            (
                "categorical",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False, max_categories=40)),
                ]),
                categorical_cols,
            )
        )

    if not transformers:
        raise ValueError("No usable input columns remained after preprocessing.")

    cleaner = DataFrameCleaner(
        features=features,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        slot_cols=slot_cols,
        text_cols=text_cols,
    )
    preprocessor = ColumnTransformer(transformers, remainder="drop", sparse_threshold=0.0)

    if task.endswith("classification"):
        models: list[tuple[str, Any]] = [
            ("Logistic Regression", LogisticRegression(max_iter=1000)),
            ("Random Forest", RandomForestClassifier(n_estimators=150, random_state=random_state, n_jobs=1)),
            ("Naive Bayes", GaussianNB(var_smoothing=1e-2)),
            ("Decision Tree", DecisionTreeClassifier(random_state=random_state)),
            ("KNN", KNeighborsClassifier(n_neighbors=min(5, max(1, len(X_train) // 3)))),
        ]
        if len(X_train) <= 10000:
            models.append(("Support Vector Machine", SVC(probability=True, random_state=random_state)))
        else:
            models.append(("Hist Gradient Boosting", HistGradientBoostingClassifier(random_state=random_state)))
        scoring = "f1"
    else:
        models = [
            ("Linear Regression", LinearRegression()),
            ("Random Forest Regressor", RandomForestRegressor(n_estimators=120, random_state=random_state, n_jobs=1)),
            ("Decision Tree Regressor", DecisionTreeRegressor(random_state=random_state)),
            ("KNN Regressor", KNeighborsRegressor(n_neighbors=min(5, max(1, len(X_train) // 3)))),
            ("Hist Gradient Boosting Regressor", HistGradientBoostingRegressor(random_state=random_state)),
        ]
        scoring = "r2"

    if num_models is not None:
        models = models[:max(1, min(num_models, len(models)))]

    results, fitted = [], []
    total_models = len(models)
    for index, (name, estimator) in enumerate(models, start=1):
        if progress_callback:
            progress_callback(name, "started", index, total_models)
        pipeline = Pipeline([("clean", cleaner), ("preprocess", preprocessor), ("model", estimator)])
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pipeline.fit(X_train, y_train)
                pred = pipeline.predict(X_test)
            if scoring == "f1":
                average = "weighted"
                row = {
                    "Model": name,
                    "Accuracy": float(accuracy_score(y_test, pred)),
                    "Precision": float(precision_score(y_test, pred, average=average, zero_division=0)),
                    "Recall": float(recall_score(y_test, pred, average=average, zero_division=0)),
                    "F1": float(f1_score(y_test, pred, average=average, zero_division=0)),
                }
                score = row["F1"]
            else:
                row = {
                    "Model": name,
                    "MAE": float(mean_absolute_error(y_test, pred)),
                    "RMSE": float(np.sqrt(mean_squared_error(y_test, pred))),
                    "R²": float(r2_score(y_test, pred)),
                }
                score = row["R²"]
            if not np.isfinite(score):
                raise ValueError("Evaluation produced non-finite score.")
            results.append(row)
            fitted.append((score, -index, pipeline, name))
            if progress_callback:
                progress_callback(name, "complete", index, total_models)
        except Exception as exc:
            results.append({"Model": name, "Error": str(exc)[:160]})
            if progress_callback:
                progress_callback(name, "skipped", index, total_models)

    if not fitted:
        details = "; ".join(f"{row['Model']}: {row.get('Error', 'unknown error')}" for row in results)
        raise ValueError(f"None of the selected models could train. Check your data types and target values. Details: {details}")

    best_score, _, best, best_name = max(fitted, key=lambda item: (item[0], item[1]))
    classes = sorted(y.astype(str).unique().tolist()) if task.endswith("classification") else []
    return {
        "pipeline": best,
        "best_model": best_name,
        "task": task,
        "target": target,
        "features": features,
        "feature_schema": feature_schema,
        "symptom_info": symptom_info,
        "classes": classes,
        "notes": notes,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "metrics": results,
        "selection_metric": scoring.upper(),
        "best_score": float(best_score),
        "random_state": random_state,
        "test_size": test_size,
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }
