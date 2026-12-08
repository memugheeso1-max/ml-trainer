from hashlib import sha256

import pandas as pd
import streamlit as st

from ml_studio.core.analyzer import analyze_dataset, infer_target, recommend_targets
from ml_studio.core.public_datasets import MAX_DATASET_BYTES, list_public_dataset_files, load_public_table, search_public_datasets
from ml_studio.core.samples import get_sample_catalog, load_sample_dataset
from ml_studio.ui.components import (
    cached_online_fetch,
    cached_online_search,
    require_project,
    save_current,
)

if not require_project():
    st.stop()

project = st.session_state.project
slug = project["slug"]
st.title("Dataset")
st.caption("Import your data, fetch a public dataset online, or pick a built-in sample to shape and train.")


@st.cache_data(ttl="1h", max_entries=40, show_spinner=False)
def cached_public_dataset_search(query: str) -> list[dict]:
    return search_public_datasets(query, limit=50)


@st.cache_data(ttl="1h", max_entries=40, show_spinner=False)
def cached_public_dataset_files(dataset_id: str) -> list[dict]:
    return list_public_dataset_files(dataset_id)


def _format_size(size: int | None) -> str:
    if size is None:
        return "size unknown"
    if size < 1024 * 1024:
        return f"{size / 1024:.0f} KB"
    return f"{size / (1024 * 1024):.1f} MB"


with st.expander("Search full public datasets (Hugging Face)"):
    st.caption("Search up to 50 public Hub datasets, choose a downloadable CSV/TSV/JSON file, and import its full contents (up to 100 MB). This catalog does not cover every dataset website.")
    with st.form(f"public_dataset_search_{slug}", border=False):
        public_query = st.text_input("Dataset topic", placeholder="e.g. disease symptoms, weather, student grades", key=f"public_dataset_query_{slug}")
        public_search_clicked = st.form_submit_button("Search public datasets", type="primary", icon=":material/search:")

    results_key = f"public_dataset_results_{slug}"
    if public_search_clicked:
        if not public_query.strip():
            st.warning("Enter a topic to search for.")
        else:
            try:
                with st.spinner("Searching the public dataset catalog…"):
                    st.session_state[results_key] = cached_public_dataset_search(public_query.strip())
                st.session_state[f"public_dataset_files_{slug}"] = []
                st.session_state[f"public_dataset_files_for_{slug}"] = None
                if not st.session_state[results_key]:
                    st.info("No public datasets matched. Try a shorter or broader search phrase.")
            except Exception as exc:
                st.error(f"Could not search the public catalog: {exc}")

    search_results = st.session_state.get(results_key, [])
    if search_results:
        dataset_by_id = {item["id"]: item for item in search_results}

        def _dataset_label(dataset_id: str) -> str:
            downloads = dataset_by_id[dataset_id].get("downloads", 0) or 0
            return f"{dataset_id} · {downloads:,} downloads"

        public_id = st.selectbox(
            "Search results",
            list(dataset_by_id),
            format_func=_dataset_label,
            key=f"public_dataset_choice_{slug}",
        )
        public_description = (dataset_by_id[public_id].get("description") or "").strip()
        if public_description:
            st.caption(public_description[:300])
        st.link_button("Open dataset page and license", f"https://huggingface.co/datasets/{public_id}", icon=":material/open_in_new:")

        if st.button("Find downloadable data files", key=f"find_public_dataset_files_{slug}", icon=":material/folder_open:"):
            try:
                with st.spinner("Checking dataset files…"):
                    st.session_state[f"public_dataset_files_{slug}"] = cached_public_dataset_files(public_id)
                st.session_state[f"public_dataset_files_for_{slug}"] = public_id
                if not st.session_state[f"public_dataset_files_{slug}"]:
                    st.info("No CSV, TSV, or JSON file was found. This dataset may use another format or a loading script; download/export it from its page and upload it above.")
            except Exception as exc:
                st.error(f"Could not list files for this dataset: {exc}")

        if st.session_state.get(f"public_dataset_files_for_{slug}") == public_id:
            public_files = st.session_state.get(f"public_dataset_files_{slug}", [])
            if public_files:
                file_by_path = {item["path"]: item for item in public_files}
                public_path = st.selectbox(
                    "Choose a data file",
                    list(file_by_path),
                    format_func=lambda path: f"{path} · {_format_size(file_by_path[path].get('size'))}",
                    key=f"public_dataset_file_choice_{slug}_{public_id}",
                )
                file_size = file_by_path[public_path].get("size")
                too_large = file_size is not None and file_size > MAX_DATASET_BYTES
                if too_large:
                    st.info("This file exceeds the 100 MB in-app limit. Download it from the dataset page and upload it above instead.")
                if st.button("Import selected data file", type="primary", key=f"import_public_dataset_{slug}", disabled=too_large, icon=":material/download:"):
                    try:
                        with st.spinner("Downloading and loading the selected file…"):
                            public_df = load_public_table(public_id, public_path)
                        st.session_state.dataset = public_df
                        st.session_state.trained = None
                        rec = recommend_targets(public_df, project.get("description", ""))
                        project["target"] = rec["recommended"]
                        project["target_confirmed"] = not rec["needs_clarification"]
                        project["dataset_source"] = f"Hugging Face: {public_id}/{public_path}"
                        save_current()
                        st.success(f"Imported the full file: {len(public_df):,} rows and {len(public_df.columns)} columns.")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Could not import this file: {exc}")

catalog = get_sample_catalog()
sample_labels = {item["name"]: item["id"] for item in catalog}

up, online_col, sample_col = st.columns([2, 1.5, 2], vertical_alignment="bottom")
with up:
    uploaded = st.file_uploader(
        "Import CSV or Excel",
        type=["csv", "xlsx", "xls"],
        key=f"dataset_uploader_{slug}",
        help="Files are processed locally by this application.",
    )
    if uploaded:
        try:
            raw = uploaded.getvalue()
            sig = f"{slug}:{sha256(raw).hexdigest()}"
            if st.session_state.get("dataset_upload_signature") != sig:
                data = pd.read_csv(uploaded) if uploaded.name.lower().endswith(".csv") else pd.read_excel(uploaded)
                if data.empty or data.shape[1] == 0:
                    st.error("That file does not contain any data rows and columns.")
                else:
                    st.session_state.dataset = data
                    st.session_state.trained = None
                    st.session_state.dataset_upload_signature = sig
                    rec = recommend_targets(data, project.get("description", ""))
                    if rec["recommended"]:
                        project["target"] = rec["recommended"]
                    save_current()
                    st.success(f"Loaded {len(data):,} rows and {len(data.columns)} columns.")
                    st.rerun()
        except Exception as exc:
            st.error(f"Could not read this file. Check that it is a valid CSV or Excel workbook. Details: {exc}")

with online_col:
    online_open = st.popover("Fetch online", icon=":material/travel_explore:", width="stretch")
    with online_open:
        query = st.text_input(
            "Topic or CSV URL",
            value=project.get("description", ""),
            placeholder="e.g. gold prices, titanic, weather",
            key=f"ds_online_query_{slug}",
        )
        if st.button("Search", key=f"ds_online_search_{slug}", type="primary", width="stretch") and query.strip():
            with st.spinner("Searching…"):
                opts, diags = cached_online_search(query.strip())
            st.session_state[f"ds_online_opts_{slug}"] = opts
            st.session_state[f"ds_online_diags_{slug}"] = diags
        for idx, opt in enumerate(st.session_state.get(f"ds_online_opts_{slug}", [])):
            st.markdown(f"**{opt['title']}**")
            st.caption(opt["source"])
            if st.button("Load", key=f"ds_online_load_{slug}_{idx}", width="stretch"):
                try:
                    with st.spinner("Downloading…"):
                        fetched_df, meta = cached_online_fetch(opt)
                    st.session_state.dataset = fetched_df
                    st.session_state.trained = None
                    rec = recommend_targets(fetched_df, project.get("description", ""))
                    project["target"] = meta.get("target_hint") if meta.get("target_hint") in fetched_df.columns else rec["recommended"]
                    save_current()
                    st.rerun()
                except Exception as exc:
                    st.error(f"Failed: {exc}")

with sample_col:
    with st.container(horizontal=True, vertical_alignment="bottom"):
        chosen_sample_name = st.selectbox(
            "Sample dataset",
            list(sample_labels.keys()),
            key=f"sample_select_{slug}",
        )
        if st.button("Load", key=f"load_sample_{slug}", icon=":material/auto_awesome:"):
            sample_df, sample_meta = load_sample_dataset(sample_labels[chosen_sample_name])
            st.session_state.dataset = sample_df
            st.session_state.trained = None
            project["target"] = sample_meta["recommended_target"]
            save_current()
            st.rerun()

df = st.session_state.dataset
if df is None:
    st.info("No dataset is loaded in this project yet. Upload a file, fetch one online, or load a sample dataset above.")
    st.stop()

if df.empty or not len(df.columns):
    st.info("Your dataset is empty. Import a file or add columns and rows below.")

dirty = False
stats = analyze_dataset(df)
metrics = st.columns(4)
for col, label, value in zip(
    metrics,
    ["Rows", "Columns", "Missing cells", "Input features"],
    [f"{stats['rows']:,}", f"{stats['columns']:,}", f"{stats['missing']:,}", f"{max(0, stats['columns'] - 1):,}"],
):
    col.metric(label, value)

st.subheader("Data grid")
st.caption("Edit cells directly. Use the table toolbar to add or delete rows and columns.")
if len(df) > 25000:
    st.caption(f"Showing first 5,000 of {len(df):,} rows in the interactive preview to keep editing responsive.")
    st.dataframe(df.head(5000), hide_index=True, width="stretch", height=340, alt="Dataset preview table")
else:
    edited = st.data_editor(
        df,
        num_rows="dynamic",
        width="stretch",
        height=340,
        key=f"data_grid_{slug}",
        alt="Editable dataset table",
        column_config={c: st.column_config.Column(c, help=f"Detected type: {df[c].dtype}") for c in df.columns},
    )
    if not edited.equals(df):
        st.session_state.dataset = edited
        st.session_state.trained = None
        df = edited
        stats = analyze_dataset(df)
        dirty = True

controls = st.columns([1, 1, 2], vertical_alignment="bottom")
with controls[0]:
    with st.container(horizontal=True, vertical_alignment="bottom"):
        new_col = st.text_input("New column", placeholder="Column name", label_visibility="collapsed", key=f"new_col_name_{slug}")
        if st.button("＋ Add column", key=f"add_column_{slug}"):
            name = new_col.strip() or f"Column {len(df.columns)+1}"
            if name in df.columns:
                st.error("That column name already exists.")
            else:
                df = df.copy()
                df[name] = pd.NA
                st.session_state.dataset = df
                st.session_state.trained = None
                save_current()
                st.rerun()
with controls[1]:
    with st.container(horizontal=True, vertical_alignment="bottom"):
        to_drop = st.selectbox("Column to delete", list(df.columns), key=f"drop_col_{slug}", label_visibility="collapsed") if len(df.columns) else None
        if st.button("Delete column", key=f"delete_column_{slug}", disabled=not bool(to_drop)):
            st.session_state.dataset = df.drop(columns=[to_drop])
            st.session_state.trained = None
            if project.get("target") == to_drop:
                project["target"] = None
            save_current()
            st.rerun()
with controls[2]:
    st.download_button(
        "Export dataset as CSV",
        df.to_csv(index=False).encode("utf-8"),
        f"{slug}_dataset.csv",
        "text/csv",
        icon=":material/download:",
    )

with st.expander("Rename a column"):
    rename_cols = st.columns([1, 1, 1], vertical_alignment="bottom")
    old_name = rename_cols[0].selectbox("Column", list(df.columns), key=f"rename_source_{slug}") if len(df.columns) else None
    renamed = rename_cols[1].text_input("New name", key=f"rename_destination_{slug}")
    if rename_cols[2].button("Rename", disabled=not bool(old_name and renamed.strip()), key=f"rename_column_{slug}"):
        new_name = renamed.strip()
        if new_name in df.columns and new_name != old_name:
            st.error("A column with that name already exists.")
        else:
            st.session_state.dataset = df.rename(columns={old_name: new_name})
            if project.get("target") == old_name:
                project["target"] = new_name
            st.session_state.trained = None
            save_current()
            st.rerun()

st.subheader("Target and problem")
description = st.text_input(
    "Describe what you want to learn (optional)",
    value=project.get("description", ""),
    key=f"dataset_desc_{slug}",
    placeholder="I want to predict disease from symptoms, or predict house prices.",
)
if description != project.get("description", ""):
    project["description"] = description
    inferred = infer_target(description, list(df.columns))
    if inferred:
        project["target"] = inferred
    dirty = True

cols = list(df.columns)
rec = recommend_targets(df, description)
suggested = project.get("target") if project.get("target") in cols else rec["recommended"]
target = (
    st.selectbox(
        "Target column",
        cols,
        index=cols.index(suggested) if suggested in cols else 0,
        key=f"target_column_{slug}",
        disabled=not cols,
        help="The value the model should predict. You can always change this selection.",
    )
    if cols
    else None
)
if target:
    if project.get("target") != target:
        project["target"] = target
        project["target_confirmed"] = True
        dirty = True
    n_unique = int(df[target].nunique(dropna=True))
    reason = "You mentioned this column in the project description." if target == infer_target(description, cols) else f"It has {n_unique} distinct value(s), suitable for learning a target."
    st.info(f"Selected target: **{target}** — {reason}")
    st.caption(f"Detected types: {len(stats['numeric'])} numerical · {len(stats['categorical'])} categorical. Target classes/values: {n_unique}.")
    if rec["ignored_columns"]:
        st.caption(f"Likely ID or constant columns (excluded by default during training): {', '.join(rec['ignored_columns'])}")
else:
    st.warning("Add at least one column and select a target to continue.")

if dirty:
    project["dataset"] = df
    save_current()
