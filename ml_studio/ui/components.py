from pathlib import Path

import streamlit as st


def inject_styles() -> None:
    css = Path(__file__).with_name("styles.css").read_text(encoding="utf-8")
    st.html(f"<style>{css}</style>")


def require_project() -> bool:
    if not st.session_state.project:
        st.info("Create a project from the sidebar to get started.", icon=":material/arrow_back:")
        return False
    return True


def save_current() -> None:
    from ml_studio.core.projects import save_project
    PROJECTS = Path(__file__).resolve().parents[2] / "ml_studio" / "projects"
    project = st.session_state.project
    project["dataset"] = st.session_state.dataset
    project["trained"] = st.session_state.trained
    save_project(PROJECTS, project)
