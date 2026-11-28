from __future__ import annotations

import warnings
import math
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.svm import SVC

from ml_studio.core.analyzer import problem_type


def train_models(frame: pd.DataFrame, target: str, test_size: float = .2, random_state: int = 42, num_models: int | None = None, progress_callback=None) -> dict:
    data = frame.dropna(subset=[target]).copy()
    if len(data) < 8:
        raise ValueError("Add at least 8 complete examples for the selected target before training.")
    features = [c for c in data.columns if c != target]
    if not features:
        raise ValueError("Add at least one input feature besides the target column.")
    task, issue = problem_type(data[target])
    if issue:
        raise ValueError(issue)
    X, y = data[features], data[target]
    if task.endswith("classification"):
        counts = y.value_counts()
        if counts.min() < 2:
            raise ValueError("Each target class needs at least two examples so the test split can represent it.")
        test_rows = math.ceil(len(y) * test_size)
        if test_rows < len(counts):
            raise ValueError("The selected test size is too small to include every target class.")
        stratify = y
    else:
        stratify = None
        if math.ceil(len(y) * test_size) < 2 or len(y) - math.ceil(len(y) * test_size) < 2:
            raise ValueError("Use more examples or a larger test split so regression has at least two rows in both sets.")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=stratify)
    numeric = X_train.select_dtypes(include=np.number).columns.tolist()
    categorical = [c for c in features if c not in numeric]
    transformers = []
    if numeric:
        transformers.append(("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric))
    if categorical:
        transformers.append(("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encode", OneHotEncoder(handle_unknown="ignore"))]), categorical))
    preprocessor = ColumnTransformer(transformers, remainder="drop")
    if task.endswith("classification"):
        models = [("Logistic Regression", LogisticRegression(max_iter=1000)), ("KNN", KNeighborsClassifier(n_neighbors=min(5, max(1, len(X_train) // 2)))), ("Decision Tree", DecisionTreeClassifier(random_state=random_state, min_samples_leaf=1)), ("Random Forest", RandomForestClassifier(n_estimators=120, random_state=random_state, n_jobs=1, min_samples_leaf=1)), ("Naive Bayes", GaussianNB()), ("Support Vector Machine", SVC(probability=True, random_state=random_state))]
        scoring = "f1"
    else:
        models = [("Linear Regression", LinearRegression()), ("KNN Regressor", KNeighborsRegressor(n_neighbors=min(5, max(1, len(X_train) // 2)))), ("Decision Tree Regressor", DecisionTreeRegressor(random_state=random_state)), ("Random Forest Regressor", RandomForestRegressor(n_estimators=120, random_state=random_state, n_jobs=1, min_samples_leaf=1))]
        scoring = "r2"
    if num_models is not None:
        models = models[:max(1, min(num_models, len(models)))]
    results, fitted = [], []
    total_models = len(models)
    for index, (name, estimator) in enumerate(models, start=1):
        if progress_callback:
            progress_callback(name, "started", index, total_models)
        pipeline = Pipeline([("preprocess", preprocessor), ("model", estimator)])
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pipeline.fit(X_train, y_train)
                pred = pipeline.predict(X_test)
            if scoring == "f1":
                # Weighted F1 supports string and numeric labels without assuming a positive class.
                average = "weighted"
                row = {"Model": name, "Accuracy": accuracy_score(y_test, pred), "Precision": precision_score(y_test, pred, average=average, zero_division=0), "Recall": recall_score(y_test, pred, average=average, zero_division=0), "F1": f1_score(y_test, pred, average=average, zero_division=0)}
                score = row["F1"]
            else:
                row = {"Model": name, "MAE": mean_absolute_error(y_test, pred), "RMSE": float(np.sqrt(mean_squared_error(y_test, pred))), "R²": r2_score(y_test, pred)}
                score = row["R²"]
            results.append(row)
            fitted.append((score, pipeline, name))
            if progress_callback:
                progress_callback(name, "complete", index, total_models)
        except Exception as exc:
            results.append({"Model": name, "Error": str(exc)[:160]})
            if progress_callback:
                progress_callback(name, "skipped", index, total_models)
    if not fitted:
        details = "; ".join(f"{row['Model']}: {row.get('Error', 'unknown error')}" for row in results)
        raise ValueError(f"None of the selected models could train. Check your data types and target values. Details: {details}")
    best_score, best, best_name = max(fitted, key=lambda x: x[0])
    return {"pipeline": best, "best_model": best_name, "task": task, "target": target, "features": features, "train_rows": len(X_train), "test_rows": len(X_test), "metrics": results, "selection_metric": scoring.upper(), "best_score": float(best_score), "random_state": random_state, "test_size": test_size, "completed_at": datetime.now(timezone.utc).isoformat()}
