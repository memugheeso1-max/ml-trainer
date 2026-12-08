from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from ml_studio.core.data_fetcher import OnlineDatasetOption, fetch_online_dataset, search_online_datasets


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

    projects_dir = Path(__file__).resolve().parents[2] / "ml_studio" / "projects"
    project = st.session_state.project
    project["dataset"] = st.session_state.dataset
    project["trained"] = st.session_state.trained
    save_project(projects_dir, project)


def clear_transient_project_state() -> None:
    for key in (
        "chat_upload_signature",
        "dataset_upload_signature",
        "online_search_options",
        "online_search_diagnostics",
        "online_search_query",
        "editing_chat_slug",
    ):
        st.session_state.pop(key, None)


@st.cache_data(ttl="15m", max_entries=32, show_spinner=False)
def cached_online_search(query: str) -> tuple[list[dict[str, Any]], list[str]]:
    options, diagnostics = search_online_datasets(query)
    serialized = [
        {
            "option_id": opt.option_id,
            "title": opt.title,
            "source": opt.source,
            "description": opt.description,
            "url": opt.url,
            "target_hint": opt.target_hint,
            "kind": opt.kind,
            "meta": opt.meta,
        }
        for opt in options
    ]
    return serialized, diagnostics


@st.cache_data(ttl="30m", max_entries=24, show_spinner=False)
def cached_online_fetch(option_dict: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    opt = OnlineDatasetOption(**option_dict)
    return fetch_online_dataset(opt)
