import pandas as pd
import plotly.express as px
import streamlit as st

from ml_studio.core.analyzer import analyze_dataset
from ml_studio.ui.components import require_project

if not require_project(): st.stop()
st.title("Data explorer")
df = st.session_state.dataset
if df is None or df.empty:
    st.info("Add data on the Dataset page to explore it.")
    st.stop()
summary = analyze_dataset(df)
st.caption(f"{summary['rows']:,} rows · {summary['columns']} columns · {summary['missing']:,} missing values")
st.subheader("Column overview")
overview = pd.DataFrame([{"Column": c, "Type": str(df[c].dtype), "Missing": int(df[c].isna().sum()), "Unique values": int(df[c].nunique(dropna=True))} for c in df.columns])
st.dataframe(overview, hide_index=True, width="stretch", alt="Dataset column summary overview")
numeric = summary["numeric"]
if numeric:
    feature = st.selectbox("Feature distribution", numeric)
    st.plotly_chart(px.histogram(df, x=feature, title=f"Distribution of {feature}", marginal="box", color_discrete_sequence=["#625df5"]), width="stretch", alt=f"Histogram showing distribution of {feature}")
if summary["missing"]:
    miss = pd.Series(summary["missing_by_column"], name="Missing cells").sort_values(ascending=False).reset_index(names="Column")
    st.plotly_chart(px.bar(miss, x="Column", y="Missing cells", title="Missing values by column", color_discrete_sequence=["#f59e0b"]), width="stretch", alt="Bar chart showing missing cell count by column")
else:
    st.success("No missing values found.")
if len(numeric) >= 2:
    st.subheader("Numerical correlation")
    corr = df[numeric].corr(numeric_only=True)
    st.plotly_chart(px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1), width="stretch", alt="Correlation matrix for numerical columns")
target = st.session_state.project.get("target")
if target in df and df[target].nunique(dropna=True) <= 30:
    st.subheader(f"{target} distribution")
    counts = df[target].astype(str).value_counts(dropna=False).rename_axis(target).reset_index(name="Count")
    st.plotly_chart(px.bar(counts, x=target, y="Count", title="Target value counts", color_discrete_sequence=["#358c78"]), width="stretch", alt=f"Bar chart showing counts of target values in {target}")
