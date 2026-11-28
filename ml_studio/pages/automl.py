import streamlit as st

from ml_studio.core.analyzer import analyze_dataset, problem_type
from ml_studio.ui.components import require_project

if not require_project(): st.stop()
st.title("AutoML")
st.caption("Rule-based dataset analysis and compact classical model recommendations. No LLM is configured.")
df = st.session_state.dataset
if df is None or df.empty:
    st.info("Add data on the Dataset page to get an analysis.")
    st.stop()
summary = analyze_dataset(df)
a, b, c = st.columns(3)
a.metric("Examples", f"{summary['rows']:,}")
b.metric("Numerical columns", len(summary["numeric"]))
c.metric("Categorical columns", len(summary["categorical"]))
st.subheader("Target recommendation")
target = st.session_state.project.get("target")
if target and target in df:
    task, issue = problem_type(df[target].dropna())
    if issue: st.warning(issue)
    else:
        st.success(f"Detected: **{task.title()}** using **{target}**.")
        options = ["Logistic Regression", "K-Nearest Neighbors", "Decision Tree", "Random Forest", "Naive Bayes", "Support Vector Machine"] if task.endswith("classification") else ["Linear Regression", "Decision Tree Regressor", "Random Forest Regressor", "KNN Regressor"]
        st.write("Recommended compact comparison set:")
        for item in options: st.markdown(f"- {item}")
else:
    candidates = summary["candidates"]
    if candidates:
        candidate = candidates[0]
        st.info(f"**{candidate['column']}** is a possible target because it contains {candidate['unique']} repeated values. Set or override it on the Dataset page.")
    else:
        st.info("No obvious target column was found. Choose one manually on the Dataset page.")
st.subheader("Preprocessing plan")
st.markdown("- Numerical fields: median imputation and scaling.\n- Categorical fields: most frequent value imputation and one-hot encoding.\n- Transformations are fitted only on the training split.\n- Unsupervised learning and reinforcement learning are planned, but not enabled in Version 1.")
