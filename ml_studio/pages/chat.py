from hashlib import sha256
from pathlib import Path
import time

import pandas as pd
import streamlit as st

from ml_studio.core.analyzer import infer_target
from ml_studio.core.projects import create_project, save_project
from ml_studio.core.trainer import train_models

PROJECTS = Path(__file__).resolve().parents[1] / "projects"


def save_active_project() -> None:
    project = st.session_state.project
    project["dataset"] = st.session_state.dataset
    project["trained"] = st.session_state.trained
    save_project(PROJECTS, project)


def starter_data() -> pd.DataFrame:
    return pd.DataFrame({
        "Study Hours": [2, 5, 7, 1, 4, 6, 3, 8, 2, 7, 5, 9, 1, 6, 4, 8, 3, 7, 2, 9, 5, 6, 4, 8],
        "Attendance": [60, 80, 90, 40, 72, 88, 65, 96, 55, 92, 78, 98, 42, 85, 70, 94, 63, 89, 58, 99, 81, 87, 74, 95],
        "Previous Marks": [40, 70, 82, 30, 62, 78, 50, 91, 38, 86, 69, 95, 28, 76, 60, 88, 48, 84, 35, 97, 72, 79, 66, 93],
        "Result": ["Fail", "Pass", "Pass", "Fail", "Pass", "Pass", "Fail", "Pass", "Fail", "Pass", "Pass", "Pass", "Fail", "Pass", "Pass", "Pass", "Fail", "Pass", "Fail", "Pass", "Pass", "Pass", "Pass", "Pass"],
    })


project = st.session_state.project
if project is None:
    st.markdown("<div class='chat-home'>", unsafe_allow_html=True)
    st.markdown("<div class='chat-kicker'>ML STUDIO · YOUR DATA, YOUR MODEL</div>", unsafe_allow_html=True)
    st.markdown("<h1 class='urdu-title' dir='rtl'>آپ کیا بنانا چاہتے ہو؟</h1>", unsafe_allow_html=True)
    st.markdown("<p class='chat-subtitle'>Tell me what you want to predict. We’ll choose your data, target, and training settings together.</p>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)
    goal = st.chat_input("For example: predict which customers may cancel", max_chars=500)
    if goal:
        project = create_project(PROJECTS, goal.strip()[:48], goal.strip())
        project["chat"] = [{"role": "user", "content": goal.strip()}]
        save_project(PROJECTS, project)
        st.session_state.project = project
        st.session_state.dataset = None
        st.session_state.trained = None
        st.rerun()
    st.stop()

st.subheader(project["name"])
for message in project.get("chat", []):
    with st.chat_message(message["role"]):
        st.write(message["content"])

df = st.session_state.dataset
followup = st.chat_input("Ask about your data or describe what you want to predict", max_chars=500)
if followup:
    project.setdefault("chat", []).append({"role": "user", "content": followup.strip()})
    columns_for_prompt = list(df.columns) if df is not None else []
    matched_target = infer_target(followup, columns_for_prompt) if columns_for_prompt else None
    if matched_target:
        project["target"] = matched_target
        st.session_state[f"quick_target_{project['slug']}"] = matched_target
        answer = f"Got it. I’ve selected **{matched_target}** as the value to predict. You can change it in the training form below."
    elif df is None:
        answer = "I’ve noted that. Add your dataset below and I’ll help you choose the column to predict."
    else:
        answer = f"I’ve noted your goal. Your dataset has {len(df):,} rows; choose the answer column below and I’ll train a local model."
    project["chat"].append({"role": "assistant", "content": answer})
    if df is not None:
        save_active_project()
    st.rerun()

if df is None:
    with st.chat_message("assistant"):
        st.write("Great. Add a CSV or Excel file, or try the sample data. Then choose the column you want your model to predict.")
    left, right = st.columns([3, 1], vertical_alignment="bottom")
    with left:
        uploaded = st.file_uploader("Add your dataset", type=["csv", "xlsx", "xls"], key="chat_dataset", help="Your file is processed locally.")
    with right:
        use_example = st.button("Try sample data", icon=":material/auto_awesome:", width="stretch")
    if uploaded:
        try:
            raw = uploaded.getvalue()
            signature = f"{project['slug']}:{sha256(raw).hexdigest()}"
            if st.session_state.get("chat_upload_signature") != signature:
                df = pd.read_csv(uploaded) if uploaded.name.lower().endswith(".csv") else pd.read_excel(uploaded)
                if df.empty or not len(df.columns):
                    st.error("This file has no data rows or columns.")
                else:
                    st.session_state.dataset = df
                    st.session_state.trained = None
                    st.session_state.chat_upload_signature = signature
                    save_active_project()
                    st.rerun()
        except Exception as exc:
            st.error(f"Could not read this file: {exc}")
    if use_example:
        st.session_state.dataset = starter_data()
        st.session_state.trained = None
        save_active_project()
        st.rerun()
    st.stop()

df = st.session_state.dataset
with st.chat_message("assistant"):
    st.write(f"I’ve got **{len(df):,} rows** and **{len(df.columns)} columns**. Pick the answer column, then I’ll train a few suitable models and compare them.")

columns = list(df.columns)
suggested = project.get("target") if project.get("target") in columns else infer_target(project.get("description", ""), columns)
if suggested not in columns:
    suggested = columns[-1]
default_models = 3
max_models = 4

target = st.selectbox(
    "What should the model predict?",
    columns,
    index=columns.index(suggested),
    key=f"quick_target_{project['slug']}",
    help="Choose the answer column. Every other column will be used as an input feature.",
)
roles = pd.DataFrame([
    {"Column": column, "Model role": "Prediction target" if column == target else "Input feature", "Data type": str(df[column].dtype)}
    for column in columns
])
st.markdown("**Confirm the column roles** — the model learns the selected target from all remaining input features.")
st.dataframe(roles, hide_index=True, width="stretch", height=min(220, 38 * (len(roles) + 1)), alt="Dataset columns and their roles in model training")

with st.form("quick_train", border=True):
    test_percent = st.select_slider("Keep aside for a fair test", options=[10, 15, 20, 25, 30], value=20, format_func=lambda x: f"{x}%")
    num_models = st.select_slider("Models to compare", options=list(range(1, max_models + 1)), value=min(default_models, max_models), format_func=lambda x: f"{x} quick models")
    submitted = st.form_submit_button("Train my model", type="primary", icon=":material/model_training:", width="stretch")
if submitted:
    project["target"] = target
    with st.status("Training your models…", expanded=True) as status:
        progress = st.progress(0.03, text="3% complete · Step 1 of 3 · Checking data and preparing the test split")
        try:
            started_at = time.monotonic()
            model_starts: dict[int, float] = {}
            model_durations: list[float] = []

            def format_duration(seconds: float) -> str:
                seconds = max(0, round(seconds))
                return f"{seconds // 60} min {seconds % 60} sec" if seconds >= 60 else f"{seconds} sec"

            def report_model(name: str, outcome: str, index: int, total: int) -> None:
                elapsed = time.monotonic() - started_at
                if outcome == "started":
                    model_starts[index] = time.monotonic()
                    done = len(model_durations)
                    pct = min(95, round(5 + 90 * done / total))
                    estimate = f" · Estimated remaining: about {format_duration((sum(model_durations) / done) * (total - done))}" if done else " · Estimating from the first model…"
                    progress.progress(pct / 100, text=f"{pct}% complete · Training model {index} of {total}{estimate}")
                    status.write(f"Step 2 of 3 · Training {index}/{total}: {name}")
                else:
                    model_durations.append(time.monotonic() - model_starts.get(index, time.monotonic()))
                    done = len(model_durations)
                    pct = min(95, round(5 + 90 * done / total))
                    average = sum(model_durations) / done
                    remaining = average * (total - done)
                    marker = "✓" if outcome == "complete" else "Skipped"
                    progress.progress(pct / 100, text=f"{pct}% complete · {done} of {total} models finished · Elapsed {format_duration(elapsed)} · About {format_duration(remaining)} remaining")
                    status.write(f"{marker} {name} · {done}/{total} models complete")

            result = train_models(df, target, test_percent / 100, 42, num_models, progress_callback=report_model)
            st.session_state.trained = result
            project["target"] = target
            project["description"] = project.get("description", "")
            project.setdefault("chat", []).append({"role": "assistant", "content": f"Your model is ready. **{result['best_model']}** performed best on the held-out data ({result['selection_metric']}: {result['best_score']:.3f})."})
            progress.progress(0.98, text="98% complete · Step 3 of 3 · Saving your trained model and chat")
            save_active_project()
            progress.progress(1.0, text="Complete · 100%")
            status.update(label="Training complete", state="complete", expanded=False)
        except Exception as exc:
            status.update(label="Training could not be completed", state="error")
            st.error(str(exc))

result = st.session_state.trained
if result:
    with st.chat_message("assistant"):
        st.success(f"Your model is ready: **{result['best_model']}** · {result['task'].title()} · target **{result['target']}**")
    st.dataframe(result["metrics"], hide_index=True, width="stretch")
    st.page_link("ml_studio/pages/prediction.py", label="Try a prediction", icon=":material/online_prediction:")
elif df is not None:
    st.caption("Training stays local. Start with three models for a faster first result; compare more from the Train page.")
