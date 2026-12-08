from pathlib import Path

import streamlit as st

from ml_studio.core.projects import delete_project, delete_trained_model, list_projects, load_project, rename_project
from ml_studio.ui.components import clear_transient_project_state, inject_styles

ROOT = Path(__file__).parent
PROJECTS = ROOT / "ml_studio" / "projects"

st.set_page_config(page_title="ML Studio", page_icon=":material/auto_awesome:", layout="wide", initial_sidebar_state="expanded")
inject_styles()

CHAT_PAGE = st.Page("ml_studio/pages/chat.py", title="New chat", icon=":material/add_comment:", default=True)
SETTINGS_PAGE = st.Page("ml_studio/pages/settings.py", title="Settings", icon=":material/settings:")
DATASET_PAGE = st.Page("ml_studio/pages/dataset.py", title="Dataset", icon=":material/table_chart:")
TRAIN_PAGE = st.Page("ml_studio/pages/training.py", title="Train", icon=":material/model_training:")
EVALUATION_PAGE = st.Page("ml_studio/pages/evaluation.py", title="Evaluate", icon=":material/leaderboard:")
PREDICTION_PAGE = st.Page("ml_studio/pages/prediction.py", title="Predict", icon=":material/online_prediction:")
MODELS_PAGE = st.Page("ml_studio/pages/models.py", title="Model files", icon=":material/inventory_2:")
EXPLORER_PAGE = st.Page("ml_studio/pages/explorer.py", title="Data explorer", icon=":material/analytics:")
AUTOML_PAGE = st.Page("ml_studio/pages/automl.py", title="AutoML guide", icon=":material/auto_awesome:")

pages = {
    "Create": [CHAT_PAGE],
    "Settings": [SETTINGS_PAGE],
    "Workspace": [
        DATASET_PAGE, TRAIN_PAGE, EVALUATION_PAGE, PREDICTION_PAGE,
        MODELS_PAGE, EXPLORER_PAGE, AUTOML_PAGE,
    ],
}
page = st.navigation(pages, position="hidden")

for key, default in {"project": None, "dataset": None, "trained": None, "assistant_messages": []}.items():
    if key not in st.session_state:
        st.session_state[key] = default

with st.sidebar:
    st.markdown("<div class='brand-mark'>✳</div>", unsafe_allow_html=True)
    st.title("ML Studio")
    st.caption("A simpler way to train machine learning")
    if st.button("＋  New chat", key="new_chat", width="stretch", icon=":material/add_comment:"):
        st.session_state.project = None
        st.session_state.dataset = None
        st.session_state.trained = None
        clear_transient_project_state()
        st.switch_page(CHAT_PAGE)

    projects = list_projects(PROJECTS)
    trained_projects = [item for item in projects if item.get("trained")]
    st.markdown("**Your trained ML**")
    if not trained_projects:
        st.caption("Your trained models will appear here.")
    for item in trained_projects[:6]:
        model_col, action_col = st.columns([5, 1], gap="small", vertical_alignment="center")
        with model_col:
            if st.button(item["name"], key=f"trained_{item['slug']}", width="stretch", icon=":material/model_training:"):
                st.session_state.project = load_project(PROJECTS, item["slug"])
                st.session_state.dataset = st.session_state.project.get("dataset")
                st.session_state.trained = st.session_state.project.get("trained")
                clear_transient_project_state()
                st.rerun()
        with action_col:
            model_action = st.menu_button("⋯", ["Remove trained model", "Delete chat"], key=f"trained_actions_{item['slug']}", help="Manage this model")
        if model_action == "Remove trained model":
            delete_trained_model(PROJECTS, item["slug"])
            if st.session_state.project and st.session_state.project.get("slug") == item["slug"]:
                st.session_state.trained = None
                st.session_state.project["trained"] = None
                st.session_state.project.pop("model_summary", None)
                st.session_state.project.pop("metrics", None)
            st.rerun()
        elif model_action == "Delete chat":
            delete_project(PROJECTS, item["slug"])
            if st.session_state.project and st.session_state.project.get("slug") == item["slug"]:
                st.session_state.project = None
                st.session_state.dataset = None
                st.session_state.trained = None
            st.rerun()

    st.markdown("**History**")
    if not projects:
        st.caption("Your chats will appear here.")
    for item in projects[:10]:
        history_col, action_col = st.columns([5, 1], gap="small", vertical_alignment="center")
        with history_col:
            if st.button(item["name"], key=f"history_{item['slug']}", width="stretch", icon=":material/chat_bubble_outline:"):
                st.session_state.project = load_project(PROJECTS, item["slug"])
                st.session_state.dataset = st.session_state.project.get("dataset")
                st.session_state.trained = st.session_state.project.get("trained")
                clear_transient_project_state()
                st.rerun()
        with action_col:
            history_action = st.menu_button("⋯", ["Edit dataset", "Rename chat", "Delete chat"], key=f"history_actions_{item['slug']}", help="Edit or delete this chat")
        if history_action == "Edit dataset":
            st.session_state.project = load_project(PROJECTS, item["slug"])
            st.session_state.dataset = st.session_state.project.get("dataset")
            st.session_state.trained = st.session_state.project.get("trained")
            clear_transient_project_state()
            st.switch_page(DATASET_PAGE)
        elif history_action == "Rename chat":
            st.session_state.editing_chat_slug = item["slug"]
        elif history_action == "Delete chat":
            delete_project(PROJECTS, item["slug"])
            if st.session_state.project and st.session_state.project.get("slug") == item["slug"]:
                st.session_state.project = None
                st.session_state.dataset = None
                st.session_state.trained = None
            st.session_state.pop("editing_chat_slug", None)
            st.rerun()

    editing_slug = st.session_state.get("editing_chat_slug")
    editing_item = next((item for item in projects if item["slug"] == editing_slug), None)
    if editing_item:
        with st.sidebar.form(f"rename_chat_{editing_slug}"):
            updated_name = st.text_input("Chat title", value=editing_item["name"], max_chars=80)
            rename_submitted = st.form_submit_button("Save title", width="stretch")
        if rename_submitted and updated_name.strip():
            rename_project(PROJECTS, editing_slug, updated_name.strip())
            if st.session_state.project and st.session_state.project.get("slug") == editing_slug:
                st.session_state.project["name"] = updated_name.strip()
            st.session_state.pop("editing_chat_slug", None)
            st.rerun()

    st.divider()
    st.page_link(SETTINGS_PAGE)
    if st.session_state.project:
        with st.expander("Workspace tools"):
            for target, label, icon in [
                (DATASET_PAGE, "Dataset", "table_chart"), (TRAIN_PAGE, "Train", "model_training"),
                (EVALUATION_PAGE, "Evaluate", "leaderboard"), (PREDICTION_PAGE, "Predict", "online_prediction"),
                (MODELS_PAGE, "Model files", "inventory_2"), (EXPLORER_PAGE, "Data explorer", "analytics"),
                (AUTOML_PAGE, "AutoML guide", "auto_awesome"),
            ]:
                st.page_link(target, label=label, icon=f":material/{icon}:")

page.run()
