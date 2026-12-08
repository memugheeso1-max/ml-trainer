import streamlit as st

from ml_studio.core.analyzer import problem_type, recommend_targets
from ml_studio.core.trainer import train_models
from ml_studio.ui.components import require_project, save_current

if not require_project():
    st.stop()

project = st.session_state.project
slug = project["slug"]
st.title("Train models")
st.caption("Train classical machine-learning models locally and compare their held-out results.")

df = st.session_state.dataset
if df is None or df.empty:
    st.warning("Add, fetch, or import a dataset on the Dataset or Chat page before training.")
    st.stop()

rec = recommend_targets(df, project.get("description", ""))
cols = list(df.columns)
default_target = project.get("target") if project.get("target") in cols else rec["recommended"]
target = st.selectbox(
    "What should the model predict?",
    cols,
    index=cols.index(default_target) if default_target in cols else 0,
    key=f"train_target_{slug}",
)
project["target"] = target

feature_options = [column for column in cols if column != target]
default_features = [c for c in rec["suggested_features"] if c != target] or feature_options
selected_features = st.multiselect(
    "Input columns (symptoms or features)",
    options=feature_options,
    default=default_features,
    key=f"train_features_{slug}_{target}",
    help="Only selected columns are given to the model. To predict a disease, select the symptom columns and leave ID columns unchecked.",
)
st.caption(f"The model will predict **{target}** using {len(selected_features)} selected input column(s).")

task, issue = problem_type(df[target].dropna())
c1, c2 = st.columns(2)
with c1:
    test_percent = st.slider("Test data (%)", 10, 40, 20, 5, key=f"test_pct_{slug}", help="The test portion is held out from model fitting and used only for evaluation.")
with c2:
    seed = st.number_input("Random state", min_value=0, max_value=99999, value=42, step=1, key=f"seed_{slug}")

model_limit = 6 if task.endswith("classification") else 5
num_models = st.slider("Number of models to compare", min_value=1, max_value=model_limit, value=model_limit, key=f"num_models_{slug}")

if issue:
    st.warning(issue)
elif task == "regression":
    st.info("Detected problem: **Regression** — the target is numeric with many distinct values.")
else:
    st.info(f"Detected problem: **{task.title()}** — the target contains {df[target].nunique(dropna=True)} classes.")

st.markdown("### Models to compare")
st.caption("ML Studio chooses a compact set of suitable classical models for the detected task.")
last_model = "Hist Gradient Boosting" if len(df) > 10000 else "Support Vector Machine"
models = (
    ["Logistic Regression", "Random Forest", "Naive Bayes", "Decision Tree", "K-Nearest Neighbors", last_model]
    if task.endswith("classification")
    else ["Linear Regression", "Random Forest Regressor", "Decision Tree Regressor", "KNN Regressor", "Hist Gradient Boosting Regressor"]
)
st.write(" · ".join(models[:num_models]))

if st.button("Train models", type="primary", width="stretch", icon=":material/model_training:", disabled=bool(issue) or not selected_features):
    with st.status("Training models on your dataset…", expanded=True) as status:
        try:
            st.write("Analyzing dataset ✓")
            st.write("Preparing missing-value handling, encoding, scaling, and train/test split…")
            result = train_models(df, target, test_percent / 100, int(seed), num_models, feature_columns=selected_features)
            for row in result["metrics"]:
                st.write(f"{row['Model']} ✓" if "Error" not in row else f"{row['Model']} skipped: {row['Error']}")
            st.write(f"Best model: {result['best_model']} ✓")
            status.update(label="Training complete", state="complete", expanded=False)
            st.session_state.trained = result
            project["target"] = target
            project["target_confirmed"] = True
            project["dataset"] = df
            save_current()
            st.success(f"{result['best_model']} performed best by {result['selection_metric']} on the held-out test data.")
        except Exception as exc:
            status.update(label="Training could not be completed", state="error", expanded=True)
            st.error(str(exc))

result = st.session_state.trained
if result:
    if result.get("target") != target or result.get("features") != selected_features:
        st.info("Your target or input selection changed. Train again to update the saved model.")
        st.stop()
    st.divider()
    st.subheader("Latest training run")
    st.write(f"Best model: **{result['best_model']}** · {result['task'].title()} · {result['train_rows']} training rows / {result['test_rows']} test rows")
    for note in result.get("notes", []):
        st.info(note)
    st.dataframe(result["metrics"], hide_index=True, width="stretch", alt="Trained model evaluation metrics")
