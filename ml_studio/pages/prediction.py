import pandas as pd
import streamlit as st

from ml_studio.ui.components import require_project

if not require_project(): st.stop()
st.title("Predict")
result = st.session_state.trained
if not result:
    st.info("Train at least one model to use the prediction workspace.")
    st.stop()
st.caption(f"Using the selected **{result['best_model']}** pipeline. Predictions are estimates, not guaranteed outcomes.")
df = st.session_state.dataset
features = result["features"]
values = {}
with st.form("prediction_form"):
    cols = st.columns(2)
    for index, feature in enumerate(features):
        series = df[feature]
        if pd.api.types.is_numeric_dtype(series):
            nonnull = pd.to_numeric(series, errors="coerce").dropna()
            default = float(nonnull.median()) if len(nonnull) else 0.0
            values[feature] = cols[index % 2].number_input(feature, value=default, key=f"predict_{index}")
        else:
            options = sorted(series.dropna().astype(str).unique().tolist())
            values[feature] = cols[index % 2].selectbox(feature, options, key=f"predict_{index}") if options else cols[index % 2].text_input(feature, key=f"predict_{index}")
    submit = st.form_submit_button("PREDICT", type="primary", width="stretch")
if submit:
    try:
        sample = pd.DataFrame([values], columns=features)
        pred = result["pipeline"].predict(sample)[0]
        st.success(f"Prediction: **{pred}**")
        model = result["pipeline"].named_steps["model"]
        if hasattr(model, "predict_proba"):
            probabilities = result["pipeline"].predict_proba(sample)[0]
            confidence = max(probabilities)
            st.metric("Model confidence estimate", f"{confidence:.1%}")
            st.caption("This probability is the model's estimate for its predicted class; it is not a guarantee.")
        st.subheader("Input values used")
        st.dataframe(sample, hide_index=True, width="stretch")
    except Exception as exc:
        st.error(f"The model could not create a prediction from these values: {exc}")
