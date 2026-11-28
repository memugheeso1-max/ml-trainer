from io import BytesIO

import pandas as pd
import streamlit as st

from ml_studio.core.analyzer import analyze_dataset, infer_target
from ml_studio.ui.components import require_project, save_current

if not require_project():
    st.stop()
project = st.session_state.project
st.title("Dataset")
st.caption("Bring your data into the workspace, shape it, and choose what the model should learn.")

up, sample = st.columns([2, 1], vertical_alignment="bottom")
with up:
    uploaded = st.file_uploader("Import CSV or Excel", type=["csv", "xlsx", "xls"], help="Files are processed locally by this application.")
    if uploaded:
        try:
            data = pd.read_csv(uploaded) if uploaded.name.lower().endswith(".csv") else pd.read_excel(uploaded)
            if data.empty or data.shape[1] == 0:
                st.error("That file does not contain any data rows and columns.")
            else:
                st.session_state.dataset = data
                st.session_state.trained = None
                st.success(f"Loaded {len(data):,} rows and {len(data.columns)} columns.")
        except Exception as exc:
            st.error(f"Could not read this file. Check that it is a valid CSV or Excel workbook. Details: {exc}")
with sample:
    if st.button("Load example dataset", icon=":material/auto_awesome:"):
        st.session_state.dataset = pd.DataFrame({"Study Hours": [2,5,7,1,4,6,3,8,2,7,5,9,1,6,4,8,3,7,2,9,5,6,4,8], "Attendance": [60,80,90,40,72,88,65,96,55,92,78,98,42,85,70,94,63,89,58,99,81,87,74,95], "Previous Marks": [40,70,82,30,62,78,50,91,38,86,69,95,28,76,60,88,48,84,35,97,72,79,66,93], "Result": ["Fail","Pass","Pass","Fail","Pass","Pass","Fail","Pass","Fail","Pass","Pass","Pass","Fail","Pass","Pass","Pass","Fail","Pass","Fail","Pass","Pass","Pass","Pass","Pass"]})
        st.session_state.trained = None
        st.rerun()

if st.session_state.dataset is None:
    st.session_state.dataset = pd.DataFrame({"Study Hours": [2,5,7,1], "Attendance": [60,80,90,40], "Previous Marks": [40,70,82,30], "Result": ["Fail","Pass","Pass","Fail"]})
    project["dataset"] = st.session_state.dataset
    save_current()
df = st.session_state.dataset
if df.empty or not len(df.columns):
    st.info("Your dataset is empty. Import a file or add columns and rows below.")

stats = analyze_dataset(df)
metrics = st.columns(4)
for col, label, value in zip(metrics, ["Rows", "Columns", "Missing cells", "Input features"], [f"{stats['rows']:,}", f"{stats['columns']:,}", f"{stats['missing']:,}", f"{max(0, stats['columns'] - 1):,}"]):
    col.metric(label, value)
st.subheader("Data grid")
st.caption("Edit cells directly. Use the table toolbar to add or delete rows and columns.")
edited = st.data_editor(df, num_rows="dynamic", width="stretch", height=340, key="data_grid", column_config={c: st.column_config.Column(c, help=f"Detected type: {df[c].dtype}") for c in df.columns})
if not edited.equals(df):
    st.session_state.dataset = edited
    st.session_state.trained = None
    df = edited
    stats = analyze_dataset(df)
controls = st.columns([1, 1, 2])
with controls[0]:
    new_col = st.text_input("New column", placeholder="Column name", label_visibility="collapsed", key="new_col_name")
    if st.button("＋ Add column", key="add_column"):
        name = new_col.strip() or f"Column {len(df.columns)+1}"
        if name in df.columns: st.error("That column name already exists.")
        else:
            df[name] = pd.NA
            st.session_state.dataset = df
            st.session_state.trained = None
            st.rerun()
with controls[1]:
    to_drop = st.selectbox("Column to delete", list(df.columns), key="drop_col", label_visibility="collapsed") if len(df.columns) else None
    if st.button("Delete column", key="delete_column", disabled=not bool(to_drop)):
        st.session_state.dataset = df.drop(columns=[to_drop])
        st.session_state.trained = None
        st.rerun()
with controls[2]:
    st.download_button("Export dataset as CSV", df.to_csv(index=False).encode("utf-8"), f"{project['slug']}_dataset.csv", "text/csv", icon=":material/download:")
with st.expander("Rename a column"):
    rename_cols = st.columns([1, 1, 1], vertical_alignment="bottom")
    old_name = rename_cols[0].selectbox("Column", list(df.columns), key="rename_source") if len(df.columns) else None
    renamed = rename_cols[1].text_input("New name", key="rename_destination")
    if rename_cols[2].button("Rename", disabled=not bool(old_name and renamed.strip()), key="rename_column"):
        new_name = renamed.strip()
        if new_name in df.columns and new_name != old_name:
            st.error("A column with that name already exists.")
        else:
            st.session_state.dataset = df.rename(columns={old_name: new_name})
            if project.get("target") == old_name:
                project["target"] = new_name
            st.session_state.trained = None
            st.rerun()

st.subheader("Target and problem")
description = st.text_input("Describe what you want to learn (optional)", value=project.get("description", ""), placeholder="I want to predict whether a student will pass based on their study history.")
if description != project.get("description", ""):
    project["description"] = description
    inferred = infer_target(description, list(df.columns))
    if inferred:
        project["target"] = inferred
cols = list(df.columns)
suggested = project.get("target") if project.get("target") in cols else (stats["candidates"][0]["column"] if stats["candidates"] else cols[-1] if cols else None)
target = st.selectbox("Target column", cols, index=cols.index(suggested) if suggested in cols else 0, key="target_column", disabled=not cols, help="The value the model should predict. You can always change this selection.") if cols else None
if target:
    project["target"] = target
    n_unique = int(df[target].nunique(dropna=True))
    reason = "You mentioned this column in the project description." if target == infer_target(description, cols) else f"It has {n_unique} distinct value(s), which can be suitable for learning a target."
    st.info(f"Suggested target: **{target}** — {reason}")
    st.caption(f"Detected types: {len(stats['numeric'])} numerical · {len(stats['categorical'])} categorical. Target classes/values: {n_unique}.")
else:
    st.warning("Add at least one column and select a target to continue.")
project["dataset"] = st.session_state.dataset
save_current()

with st.expander("ML Assistant", expanded=False):
    st.write(f"Your dataset currently contains **{len(df):,} examples** and **{len(df.columns)} columns**.")
    if target:
        st.write(f"**{target}** is selected as the value to predict. Preprocessing is fitted on training data only to prevent test data leakage.")
    st.caption("ML Assistant uses local rule-based explanations in this version; no language model is configured.")
