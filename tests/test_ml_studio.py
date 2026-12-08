from __future__ import annotations

from pathlib import Path
import shutil
import sys
from unittest.mock import MagicMock, patch

import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml_studio.core.analyzer import (
    detect_symptom_dataset,
    parse_chat_prediction_input,
    recommend_targets,
)
from ml_studio.core.data_fetcher import OnlineDatasetOption, fetch_online_dataset, search_online_datasets
from ml_studio.core.samples import get_sample_catalog, load_sample_dataset
from ml_studio.core.trainer import train_models


def test_all_built_in_samples_train_cleanly() -> None:
    catalog = get_sample_catalog()
    assert len(catalog) >= 6
    for item in catalog:
        df, meta = load_sample_dataset(item["id"])
        rec = recommend_targets(df)
        target = meta["recommended_target"]
        result = train_models(df, target, test_size=0.2, random_state=42, num_models=None, feature_columns=[c for c in rec["suggested_features"] if c != target])
        assert result["best_score"] > 0.4, f"Sample {item['id']} scored too low: {result['best_score']}"
        # Ensure Naive Bayes did NOT error when categoricals/binaries exist
        nb_rows = [m for m in result["metrics"] if m["Model"] == "Naive Bayes"]
        if nb_rows:
            assert "Error" not in nb_rows[0], f"Naive Bayes failed on {item['id']}: {nb_rows[0]}"


def test_symptom_analyzer_all_three_formats() -> None:
    # 1. Built-in binary 0/1 format
    df_bin, _ = load_sample_dataset("symptom_analyzer")
    res_bin = train_models(df_bin, "Disease", num_models=6)
    assert res_bin["symptom_info"]["is_symptom"] is True
    assert res_bin["symptom_info"]["mode"] == "binary_columns"
    assert res_bin["best_score"] >= 0.80
    # Predict migraine-like symptoms
    row, matched = parse_chat_prediction_input("I have throbbing headache, light sensitivity, nausea", res_bin["features"], res_bin["feature_schema"], res_bin["symptom_info"])
    assert row is not None and len(matched) >= 2
    pred = res_bin["pipeline"].predict(pd.DataFrame([row], columns=res_bin["features"]))[0]
    assert pred == "Migraine"

    # 2. Multi-slot Symptom_1..Symptom_4 format (with NaNs, Yes/No, and rare class)
    rows_slot = []
    for _ in range(5):
        rows_slot.extend([
            {"Symptom_1": "itching", "Symptom_2": "skin_rash", "Symptom_3": None, "Symptom_4": None, "Disease": "Fungal infection"},
            {"Symptom_1": "continuous_sneezing", "Symptom_2": "shivering", "Symptom_3": "chills", "Symptom_4": None, "Disease": "Allergy"},
            {"Symptom_1": "high_fever", "Symptom_2": "cough", "Symptom_3": "headache", "Symptom_4": "fatigue", "Disease": "Flu"},
            {"Symptom_1": "vomiting", "Symptom_2": "diarrhea", "Symptom_3": "abdominal_pain", "Symptom_4": None, "Disease": "Gastroenteritis"},
        ])
    # Add 1 singleton rare disease to verify rare-class handling doesn't crash!
    rows_slot.append({"Symptom_1": "ear_pain", "Symptom_2": "fever", "Symptom_3": None, "Symptom_4": None, "Disease": "Rare Ear Issue"})
    df_slot = pd.DataFrame(rows_slot)
    sym_info_slot = detect_symptom_dataset(df_slot, target="Disease")
    assert sym_info_slot["is_symptom"] is True
    assert sym_info_slot["mode"] == "slot_columns"
    res_slot = train_models(df_slot, "Disease", test_size=0.2, num_models=6)
    assert res_slot["best_score"] >= 0.85
    # Verify order-independent symptom prediction works even if symptoms are in different slots!
    test_row = pd.DataFrame([{"Symptom_1": "chills", "Symptom_2": "shivering", "Symptom_3": None, "Symptom_4": None}], columns=res_slot["features"])
    assert res_slot["pipeline"].predict(test_row)[0] == "Allergy"

    # 3. Comma-separated text column format
    rows_txt = []
    for _ in range(5):
        rows_txt.extend([
            {"Patient_ID": f"P{i}", "Symptoms": "fever, dry cough, loss of taste", "Diagnosis": "COVID-19"} for i in range(1)
        ] + [
            {"Patient_ID": f"Q{i}", "Symptoms": "runny nose, sneezing, sore throat", "Diagnosis": "Common Cold"} for i in range(1)
        ] + [
            {"Patient_ID": f"R{i}", "Symptoms": "throbbing headache, nausea, light sensitivity", "Diagnosis": "Migraine"} for i in range(1)
        ])
    df_txt = pd.DataFrame(rows_txt)
    rec_txt = recommend_targets(df_txt, "predict diagnosis from symptoms")
    assert rec_txt["recommended"] == "Diagnosis"
    assert "Patient_ID" in rec_txt["ignored_columns"]
    assert "Patient_ID" not in rec_txt["suggested_features"]
    res_txt = train_models(df_txt, "Diagnosis", feature_columns=rec_txt["suggested_features"], num_models=6)
    assert res_txt["best_score"] >= 0.85
    pred_txt = res_txt["pipeline"].predict(pd.DataFrame([{"Symptoms": "nausea, light sensitivity, headache"}], columns=res_txt["features"]))[0]
    assert pred_txt == "Migraine"


def test_date_strings_and_numeric_strings_train_cleanly() -> None:
    df = pd.DataFrame({
        "Date": [f"2025-01-{d:02d}" for d in range(1, 25)],
        "Amount": [f"${100 + d * 5}" for d in range(1, 25)],
        "Active": ["Yes" if d % 2 == 0 else "No" for d in range(1, 25)],
        "Next_Close": [200.0 + d * 10.0 for d in range(1, 25)],
    })
    res = train_models(df, "Next_Close", num_models=5)
    assert res["task"] == "regression"
    assert res["best_score"] > 0.8
    # Predict with raw string formats
    sample = pd.DataFrame([{"Date": "2025-01-26", "Amount": "$230", "Active": "Yes"}], columns=res["features"])
    pred = res["pipeline"].predict(sample)[0]
    assert 350 < pred < 550


def test_target_clarification_for_ambiguous_dataset() -> None:
    df, _ = load_sample_dataset("student_performance")
    rec = recommend_targets(df, "")
    assert rec["needs_clarification"] is True
    assert len(rec["candidates"]) >= 2

    rec_specific = recommend_targets(df, "predict final score")
    assert rec_specific["recommended"] == "Final_Score"
    assert rec_specific["needs_clarification"] is False


def test_online_fetcher_with_mocked_http() -> None:
    mock_yahoo = {
        "chart": {
            "result": [{
                "timestamp": [1700000000 + i * 86400 for i in range(60)],
                "indicators": {
                    "quote": [{
                        "open": [2000 + i for i in range(60)],
                        "high": [2010 + i for i in range(60)],
                        "low": [1995 + i for i in range(60)],
                        "close": [2005 + i * 1.5 for i in range(60)],
                        "volume": [100000 + i * 100 for i in range(60)],
                    }]
                },
            }]
        }
    }
    mock_openml = {
        "data": {
            "dataset": [{"did": "61", "file_id": "61", "name": "iris", "format": "ARFF", "quality": []}]
        }
    }

    def fake_get(url, **kwargs):
        resp = MagicMock()
        resp.status_code = 200
        if "yahoo.com" in url:
            resp.json.return_value = mock_yahoo
        elif "openml.org/api" in url:
            resp.json.return_value = mock_openml
        elif "huggingface.co" in url:
            resp.json.return_value = []
        else:
            resp.text = "a,b,target\n1,2,yes\n"
        return resp

    with patch("ml_studio.core.data_fetcher.requests.get", side_effect=fake_get):
        opts, diags = search_online_datasets("when are gold prices going to crash")
        assert any(o.kind == "finance" for o in opts)
        fin_opt = next(o for o in opts if o.kind == "finance")
        df_fin, meta = fetch_online_dataset(fin_opt)
        assert "Crash_Risk" in df_fin.columns
        assert "Next_Day_Close" in df_fin.columns
        assert len(df_fin) >= 20


def test_streamlit_app_end_to_end_symptom_analyzer() -> None:
    projects_dir = ROOT / "ml_studio" / "projects"
    before_slugs = {p.name for p in projects_dir.iterdir() if p.is_dir()}
    try:
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
        assert not at.exception

        # Submit goal via chat input
        at.chat_input[0].set_value("Symptom analyzer test run").run()
        assert not at.exception
        assert at.session_state["project"] is not None

        # Switch segmented control to Sample datasets and load Symptom Analyzer
        at.segmented_control[0].set_value("Sample datasets").run()
        assert not at.exception
        slug = at.session_state["project"]["slug"]
        at.button(key=f"sample_btn_{slug}_symptom_analyzer").click().run()
        assert not at.exception
        assert at.session_state["dataset"] is not None
        assert at.session_state["project"]["target"] == "Disease"

        # Train model via form submit button
        at.form_submit_button[0].click().run()
        assert not at.exception
        assert at.session_state["trained"] is not None
        assert at.session_state["trained"]["symptom_info"]["is_symptom"] is True

        # Switch to Prediction (Symptom Analyzer) page
        at.switch_page("ml_studio/pages/prediction.py").run()
        assert not at.exception
        assert at.title[0].value == "Symptom Analyzer"

        # Test natural language symptom detection + analysis
        at.text_input(key=f"symptom_text_{slug}").set_value("throbbing headache, light sensitivity, nausea").run()
        at.button(key=f"detect_sym_{slug}").click().run()
        assert not at.exception
        at.form_submit_button[0].click().run()
        assert not at.exception
        assert any("Migraine" in s.value for s in at.success)

        # Switch to Evaluation & Explorer pages to ensure no errors
        at.switch_page("ml_studio/pages/evaluation.py").run()
        assert not at.exception
        at.switch_page("ml_studio/pages/explorer.py").run()
        assert not at.exception
    finally:
        # Clean up any temporary project folder created by the test
        after_slugs = {p.name for p in projects_dir.iterdir() if p.is_dir()}
        for new_slug in after_slugs - before_slugs:
            shutil.rmtree(projects_dir / new_slug, ignore_errors=True)
