from pathlib import Path
import json
import joblib
import streamlit as st

from ml_studio.ui.components import require_project, save_current
from pathlib import Path

if not require_project(): st.stop()
st.title("Models")
project = st.session_state.project
folder = Path(__file__).resolve().parents[1] / "projects" / project["slug"]
result = st.session_state.trained
if not result:
    st.info("No trained model is saved for this project yet.")
    st.stop()
st.success(f"**{result['best_model']}** · {result['task'].title()} · target: {result['target']}")
st.write("The saved artifact contains the fitted preprocessing steps and estimator together in one pipeline.")
if st.button("Save model to project", icon=":material/save:"):
    project["dataset"] = st.session_state.dataset
    project["trained"] = result
    save_current()
    st.success("Saved model, dataset, metadata, and metrics in the local project folder.")
import io
buffer = io.BytesIO()
joblib.dump(result["pipeline"], buffer)
meta = {k: v for k, v in result.items() if k not in {"pipeline"}}
st.download_button("Export model pipeline (.joblib)", buffer.getvalue(), f"{project['slug']}_pipeline.joblib", "application/octet-stream", icon=":material/download:")
st.download_button("Export metrics and model metadata (.json)", json.dumps(meta, indent=2, default=str).encode(), f"{project['slug']}_model_card.json", "application/json")
st.warning("Joblib model files can execute code when loaded. Only load files from sources you trust.")
st.caption(f"Local project folder: {folder}")
