import streamlit as st

from ml_studio.ui.components import require_project, save_current

st.title("General")
if require_project():
    project = st.session_state.project
    with st.form("project_settings"):
        name = st.text_input("Project name", project["name"])
        description = st.text_area("Description", project.get("description", ""))
        if st.form_submit_button("Save project details", type="primary"):
            project["name"], project["description"] = name.strip() or project["name"], description
            save_current()
            st.success("Project details saved.")
st.divider()
st.subheader("About ML Studio")
st.write("ML Studio is a local-first workspace for classical supervised machine learning. It uses pandas and scikit-learn pipelines; it does not train deep learning models or use an LLM in Version 1.")
st.info("Unsupervised clustering and reinforcement learning are planned for a future version.")
