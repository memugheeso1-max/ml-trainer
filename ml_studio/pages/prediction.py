import re
from typing import Any

import pandas as pd
import streamlit as st

from ml_studio.core.analyzer import detect_symptom_dataset
from ml_studio.core.features import build_feature_schema, coerce_dataframe_for_training, normalize_symptom_token
from ml_studio.ui.components import require_project

if not require_project():
    st.stop()

project = st.session_state.project
slug = project["slug"]
result = st.session_state.trained

if not result:
    st.title("Predict")
    st.info("Train at least one model to use the prediction workspace.")
    st.stop()

df = st.session_state.dataset
features: list[str] = result["features"]

# Backward-compatible schema recovery for projects saved before feature_schema was stored
feature_schema: list[dict[str, Any]] = result.get("feature_schema") or []
if not feature_schema and df is not None:
    present_cols = [c for c in features if c in df.columns]
    if len(present_cols) == len(features):
        _, groups = coerce_dataframe_for_training(df, features)
        feature_schema = build_feature_schema(df, features, groups)

symptom_info: dict[str, Any] = result.get("symptom_info") or (
    detect_symptom_dataset(df, target=result.get("target"), description=project.get("description", ""))
    if df is not None
    else {"is_symptom": False, "mode": "general", "symptom_columns": [], "other_columns": features, "available_symptoms": []}
)
is_symptom = bool(symptom_info.get("is_symptom"))

st.title("Symptom Analyzer" if is_symptom else "Predict")
st.caption(
    f"Using **{result['best_model']}** to predict **{result['target']}** ({result['task']}). "
    "Predictions are model estimates, not guaranteed outcomes."
)

if is_symptom:
    st.info(
        "This tool provides educational machine-learning estimates from your dataset patterns. "
        "It is not a medical diagnosis and should not replace professional medical advice.",
        title="Educational Symptom Analyzer",
    )

mode_options = ["Symptom Analyzer", "Form Input", "Batch CSV"] if is_symptom else ["Form Input", "Batch CSV"]
active_mode = st.segmented_control(
    "Prediction mode",
    mode_options,
    default=mode_options[0],
    key=f"pred_mode_{slug}",
)


def _display_symptom_label(raw: str) -> str:
    return re.sub(r"[_-]+", " ", str(raw)).strip().title()


def _render_prediction_output(sample: pd.DataFrame, selected_labels: list[str] | None = None) -> None:
    pred = result["pipeline"].predict(sample)[0]
    st.success(f"Top prediction for **{result['target']}**: **{pred}**")

    model = result["pipeline"].named_steps["model"]
    if hasattr(model, "predict_proba") and hasattr(result["pipeline"], "classes_"):
        probabilities = result["pipeline"].predict_proba(sample)[0]
        classes = result["pipeline"].classes_
        ranked = sorted(
            [(str(cls), float(prob)) for cls, prob in zip(classes, probabilities)],
            key=lambda item: item[1],
            reverse=True,
        )
        top_prob = ranked[0][1]
        st.metric("Top prediction confidence", f"{top_prob:.1%}")
        if len(ranked) > 1:
            top_k = pd.DataFrame(ranked[:8], columns=[result["target"], "Probability"])
            st.subheader("Top likely outcomes" if is_symptom else "Class probabilities")
            st.dataframe(
                top_k,
                hide_index=True,
                width="stretch",
                alt="Ranked prediction probabilities by outcome",
                column_config={
                    "Probability": st.column_config.ProgressColumn(
                        "Confidence",
                        format="%.1%",
                        min_value=0.0,
                        max_value=1.0,
                    )
                },
            )

    if selected_labels:
        st.caption(f"Matched symptoms ({len(selected_labels)}): {', '.join(selected_labels)}")
    with st.expander("Input row sent to model"):
        st.dataframe(sample, hide_index=True, width="stretch", alt="Feature values used for prediction")


schema_by_name = {item["name"]: item for item in feature_schema if item.get("name") != "__symptom_slots__"}
slot_entry = next((item for item in feature_schema if item.get("kind") == "symptom_slots"), None)


def _render_single_feature_widget(col_container: Any, feat_name: str, key_prefix: str) -> Any:
    item = schema_by_name.get(feat_name)
    if item is None and df is not None and feat_name in df.columns:
        s = df[feat_name]
        if pd.api.types.is_numeric_dtype(s):
            nonnull = pd.to_numeric(s, errors="coerce").dropna()
            item = {"kind": "numeric", "median": float(nonnull.median()) if len(nonnull) else 0.0}
        else:
            opts = sorted(s.dropna().astype(str).unique().tolist())
            item = {"kind": "categorical", "options": opts}
    if item is None:
        return col_container.text_input(feat_name, key=f"{key_prefix}_{feat_name}")

    kind = item["kind"]
    if kind == "binary":
        checked = col_container.toggle(
            _display_symptom_label(feat_name),
            value=bool(item.get("default", False)),
            key=f"{key_prefix}_{feat_name}",
        )
        return item["positive_value"] if checked else item["negative_value"]
    if kind == "numeric":
        return col_container.number_input(
            feat_name,
            value=float(item.get("median", 0.0)),
            key=f"{key_prefix}_{feat_name}",
        )
    if kind == "categorical" and item.get("options"):
        return col_container.selectbox(
            feat_name,
            item["options"],
            key=f"{key_prefix}_{feat_name}",
        )
    return col_container.text_input(
        feat_name,
        value=str(item.get("default", "")),
        key=f"{key_prefix}_{feat_name}",
    )


if active_mode == "Symptom Analyzer":
    sym_mode = symptom_info.get("mode", "binary_columns")
    sym_cols: list[str] = symptom_info.get("symptom_columns", [])
    other_cols: list[str] = [c for c in features if c not in sym_cols]

    if sym_mode == "slot_columns" and slot_entry:
        available_raw = slot_entry.get("symptoms", [])
    elif sym_mode == "text_column":
        text_schema = schema_by_name.get(sym_cols[0], {}) if sym_cols else {}
        available_raw = text_schema.get("suggestions", [])
    else:
        available_raw = [c for c in sym_cols if c in features]

    label_to_raw = {_display_symptom_label(r): r for r in available_raw}
    display_options = sorted(label_to_raw.keys())
    picker_key = f"symptom_picker_{slug}_{result.get('completed_at', '')}"

    with st.container(border=True):
        st.markdown("**Describe symptoms or pick them below**")
        with st.container(horizontal=True, vertical_alignment="bottom"):
            symptom_text = st.text_input(
                "Describe your symptoms",
                placeholder="e.g. fever, dry cough, fatigue, headache",
                key=f"symptom_text_{slug}",
            )
            detect_clicked = st.button("Detect from text", icon=":material/auto_fix_high:", key=f"detect_sym_{slug}")

        if detect_clicked and symptom_text.strip() and display_options:
            norm_input = re.sub(r"[^a-z0-9]+", " ", symptom_text.casefold())
            matched_labels = [
                lbl
                for lbl, raw in label_to_raw.items()
                if re.search(rf"\b{re.escape(normalize_symptom_token(raw))}\b", norm_input)
            ]
            if matched_labels:
                existing = st.session_state.get(picker_key, [])
                st.session_state[picker_key] = sorted(set(existing) | set(matched_labels))
                st.toast(f"Selected {len(matched_labels)} matching symptom(s).")
            else:
                st.warning("No exact symptom names matched that text. Select symptoms from the list below.")

    with st.form(f"symptom_form_{slug}", border=True):
        selected_labels = (
            st.multiselect(
                "Select symptoms you are experiencing",
                options=display_options,
                key=picker_key,
                placeholder="Search and choose symptoms…",
            )
            if display_options
            else []
        )
        free_symptom_note = (
            st.text_input(
                "Symptom description",
                value=symptom_text,
                key=f"free_sym_note_{slug}",
                placeholder="Enter comma-separated symptoms (e.g. fever, cough, sore throat)",
            )
            if sym_mode == "text_column" and not display_options
            else ""
        )

        other_values: dict[str, Any] = {}
        if other_cols:
            st.markdown("**Additional inputs**")
            cols = st.columns(2)
            for idx, feat in enumerate(other_cols):
                other_values[feat] = _render_single_feature_widget(cols[idx % 2], feat, f"sym_other_{slug}")

        analyze_clicked = st.form_submit_button("Analyze symptoms", type="primary", width="stretch", icon=":material/medical_services:")

    if analyze_clicked:
        chosen_raw = [label_to_raw[lbl] for lbl in selected_labels]
        if sym_mode == "binary_columns" and not chosen_raw:
            st.warning("Select at least one symptom before running the analysis.")
        elif sym_mode == "slot_columns" and not chosen_raw:
            st.warning("Select at least one symptom before running the analysis.")
        else:
            row: dict[str, Any] = dict(other_values)
            if sym_mode == "slot_columns":
                for col in sym_cols:
                    row[col] = None
                for i, sym_val in enumerate(chosen_raw):
                    target_col = sym_cols[min(i, len(sym_cols) - 1)]
                    row[target_col] = sym_val if row[target_col] is None else f"{row[target_col]}, {sym_val}"
            elif sym_mode == "text_column":
                combined = ", ".join(chosen_raw) if chosen_raw else free_symptom_note.strip()
                if not combined:
                    st.warning("Enter or select at least one symptom.")
                    st.stop()
                for col in sym_cols:
                    row[col] = combined
            else:
                chosen_set = set(chosen_raw)
                for col in sym_cols:
                    item = schema_by_name.get(col, {})
                    pos_val = item.get("positive_value", 1)
                    neg_val = item.get("negative_value", 0)
                    row[col] = pos_val if col in chosen_set else neg_val
            try:
                sample = pd.DataFrame([row], columns=features)
                _render_prediction_output(sample, selected_labels=selected_labels or None)
            except Exception as exc:
                st.error(f"Could not analyze these symptoms: {exc}")

elif active_mode == "Form Input":
    values: dict[str, Any] = {}
    with st.form(f"prediction_form_{slug}"):
        cols = st.columns(2)
        for index, feature in enumerate(features):
            values[feature] = _render_single_feature_widget(cols[index % 2], feature, f"predict_{slug}_{result.get('completed_at', '')}")
        submit = st.form_submit_button("Predict", type="primary", width="stretch", icon=":material/online_prediction:")
    if submit:
        try:
            sample = pd.DataFrame([values], columns=features)
            _render_prediction_output(sample)
        except Exception as exc:
            st.error(f"The model could not create a prediction from these values: {exc}")

else:  # Batch CSV
    st.markdown("**Batch prediction from CSV**")
    st.caption(f"Upload a CSV containing the required input columns: {', '.join(features[:10])}{'…' if len(features) > 10 else ''}")
    batch_file = st.file_uploader("Upload CSV for batch prediction", type=["csv"], key=f"batch_pred_{slug}")
    if batch_file:
        try:
            batch_df = pd.read_csv(batch_file)
            missing = [c for c in features if c not in batch_df.columns]
            if missing:
                st.error(f"Missing required input columns: {', '.join(missing)}")
            else:
                preds = result["pipeline"].predict(batch_df[features])
                out_df = batch_df.copy()
                out_df[f"Predicted_{result['target']}"] = preds
                model = result["pipeline"].named_steps["model"]
                if hasattr(model, "predict_proba"):
                    probs = result["pipeline"].predict_proba(batch_df[features])
                    out_df["Confidence"] = probs.max(axis=1).round(4)
                st.success(f"Generated predictions for {len(out_df):,} rows.")
                st.dataframe(out_df.head(200), hide_index=True, width="stretch", alt="Batch prediction results")
                st.download_button(
                    "Download predictions CSV",
                    out_df.to_csv(index=False).encode("utf-8"),
                    f"{slug}_predictions.csv",
                    "text/csv",
                    icon=":material/download:",
                )
        except Exception as exc:
            st.error(f"Could not run batch prediction: {exc}")
