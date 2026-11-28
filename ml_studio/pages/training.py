import streamlit as st

from ml_studio.core.analyzer import problem_type
from ml_studio.core.trainer import train_models
from ml_studio.ui.components import require_project, save_current

if not require_project(): st.stop()
project = st.session_state.project
st.title("Train models")
st.caption("Train small classical machine-learning models locally and compare their held-out results.")
df = st.session_state.dataset
if df is None or df.empty:
    st.warning("Add or import a dataset on the Dataset page before training.")
    st.stop()
target = project.get("target") if project.get("target") in df.columns else None
target = st.selectbox("What should the model predict?", list(df.columns), index=list(df.columns).index(target) if target else 0, key="train_target")
project["target"] = target
task, issue = problem_type(df[target].dropna())
c1, c2 = st.columns(2)
with c1:
    test_percent = st.slider("Test data", 10, 40, 20, 5, help="The test portion is held out from model fitting and used only for evaluation.")
with c2:
    seed = st.number_input("Random state", min_value=0, max_value=99999, value=42, step=1)
model_limit = 6 if task.endswith("classification") else 4
num_models = st.slider("Number of models to compare", min_value=1, max_value=model_limit, value=model_limit)
if issue:
    st.warning(issue)
elif task == "regression":
    st.info("Detected problem: **Regression** — the target is numeric with many distinct values.")
else:
    st.info(f"Detected problem: **{task.title()}** — the target contains {df[target].nunique(dropna=True)} classes.")
st.markdown("### Models to compare")
st.caption("ML Studio chooses a compact set of suitable classical models for the detected task.")
models = ["Logistic Regression", "K-Nearest Neighbors", "Decision Tree", "Random Forest", "Naive Bayes", "Support Vector Machine"] if task.endswith("classification") else ["Linear Regression", "Decision Tree Regressor", "Random Forest Regressor", "KNN Regressor"]
st.write(" · ".join(models))
if st.button("TRAIN MODELS", type="primary", width="stretch", icon=":material/model_training:", disabled=bool(issue)):
    with st.status("Training models on your dataset…", expanded=True) as status:
        try:
            st.write("Analyzing dataset ✓")
            st.write("Preparing missing-value handling, encoding, scaling, and train/test split…")
            result = train_models(df, target, test_percent / 100, int(seed), num_models)
            for row in result["metrics"]:
                st.write(f"{row['Model']} ✓" if "Error" not in row else f"{row['Model']} skipped: {row['Error']}")
            st.write(f"Best model: {result['best_model']} ✓")
            status.update(label="Training complete", state="complete", expanded=False)
            st.session_state.trained = result
            project["target"] = target
            project["dataset"] = df
            save_current()
            st.success(f"{result['best_model']} performed best by {result['selection_metric']} on the held-out test data.")
        except Exception as exc:
            status.update(label="Training could not be completed", state="error", expanded=True)
            st.error(str(exc))
result = st.session_state.trained
if result:
    st.divider()
    st.subheader("Latest training run")
    st.write(f"Best model: **{result['best_model']}** · {result['task'].title()} · {result['train_rows']} training rows / {result['test_rows']} test rows")
    st.dataframe(result["metrics"], hide_index=True, width="stretch")
