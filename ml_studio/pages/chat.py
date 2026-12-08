from hashlib import sha256
from pathlib import Path
import time

import pandas as pd
import streamlit as st

from ml_studio.core.analyzer import (
    infer_target,
    parse_chat_prediction_input,
    problem_type,
    recommend_targets,
)
from ml_studio.core.projects import create_project, save_project
from ml_studio.core.samples import get_sample_catalog, load_sample_dataset, match_sample_for_prompt
from ml_studio.core.trainer import train_models
from ml_studio.ui.components import cached_online_fetch, cached_online_search, clear_transient_project_state

PROJECTS = Path(__file__).resolve().parents[1] / "projects"

_HOME_SUGGESTIONS = {
    ":blue[:material/medical_services:] Symptom analyzer (predict disease)": "Symptom analyzer: predict disease from symptoms",
    ":green[:material/candlestick_chart:] Predict gold prices": "Predict gold prices and next-day trend",
    ":orange[:material/school:] Predict student outcomes": "Predict student pass/fail outcomes",
    ":violet[:material/home:] Predict house prices": "Predict house prices",
    ":red[:material/person_off:] Predict customer churn": "Predict which customers may cancel",
    ":cyan[:material/weather_mix:] Predict rain tomorrow": "Predict weather and rain tomorrow",
}


def save_active_project() -> None:
    project = st.session_state.project
    project["dataset"] = st.session_state.dataset
    project["trained"] = st.session_state.trained
    save_project(PROJECTS, project)


def _apply_loaded_dataset(
    new_df: pd.DataFrame,
    source_label: str,
    target_hint: str | None = None,
) -> None:
    project = st.session_state.project
    st.session_state.dataset = new_df
    st.session_state.trained = None

    rec = recommend_targets(new_df, project.get("description", ""))
    chosen_target = rec["recommended"]
    needs_clarification = rec["needs_clarification"]

    # If the dataset source provided a specific target_hint and user prompt didn't explicitly pick a different column
    if target_hint and target_hint in new_df.columns:
        prompt_target = infer_target(project.get("description", ""), list(new_df.columns))
        if not prompt_target:
            chosen_target = target_hint
            needs_clarification = False

    project["target"] = chosen_target
    project["target_confirmed"] = not needs_clarification
    if chosen_target:
        st.session_state[f"quick_target_{project['slug']}"] = chosen_target

    ignored_note = (
        f" I excluded ID/constant column(s) ({', '.join(rec['ignored_columns'])}) from default inputs."
        if rec["ignored_columns"]
        else ""
    )
    symptom_note = (
        " Symptom Analyzer mode is active for this dataset."
        if rec["symptom_info"].get("is_symptom")
        else ""
    )

    if needs_clarification and rec["question"]:
        msg = f"Loaded **{source_label}** ({len(new_df):,} rows, {len(new_df.columns)} columns).{ignored_note} {rec['question']}"
    elif chosen_target:
        msg = f"Loaded **{source_label}** ({len(new_df):,} rows, {len(new_df.columns)} columns). I selected **{chosen_target}** as the target to predict.{ignored_note}{symptom_note}"
    else:
        msg = f"Loaded **{source_label}** ({len(new_df):,} rows, {len(new_df.columns)} columns). Choose the target column below."

    project.setdefault("chat", []).append({"role": "assistant", "content": msg})
    save_active_project()


def _format_prediction_reply(result: dict, row: dict, matched: list[str]) -> str:
    sample = pd.DataFrame([row], columns=result["features"])
    pred = result["pipeline"].predict(sample)[0]
    lines = [f"**Prediction:** **{pred}** (from {', '.join(matched)})"]
    model = result["pipeline"].named_steps["model"]
    if hasattr(model, "predict_proba") and hasattr(result["pipeline"], "classes_"):
        probs = result["pipeline"].predict_proba(sample)[0]
        classes = result["pipeline"].classes_
        ranked = sorted(zip(classes, probs), key=lambda item: float(item[1]), reverse=True)[:5]
        prob_text = ", ".join(f"{cls} ({prob:.1%})" for cls, prob in ranked)
        lines.append(f"Top probabilities: {prob_text}")
    if result.get("symptom_info", {}).get("is_symptom"):
        lines.append("_Educational estimate only — not a medical diagnosis._")
    return "\n\n".join(lines)


project = st.session_state.project
if project is None:
    st.markdown("<div class='chat-home'>", unsafe_allow_html=True)
    st.markdown("<div class='chat-kicker'>ML STUDIO · YOUR DATA, YOUR MODEL</div>", unsafe_allow_html=True)
    st.markdown("<h1 class='urdu-title' dir='rtl'>آپ کیا بنانا چاہتے ہو؟</h1>", unsafe_allow_html=True)
    st.markdown(
        "<p class='chat-subtitle'>Tell me what you want to predict. Fetch online data, upload your own file, or try a built-in dataset.</p>",
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

    goal = st.chat_input("For example: symptom analyzer, predict gold prices, or predict customer churn", max_chars=500)
    suggestions_slot = st.empty()
    selected_pill = suggestions_slot.pills(
        "Quick start examples",
        list(_HOME_SUGGESTIONS.keys()),
        label_visibility="collapsed",
        key="home_suggestion_pills",
    )
    if selected_pill and not goal:
        goal = _HOME_SUGGESTIONS[selected_pill]
    if goal:
        suggestions_slot.empty()
        clear_transient_project_state()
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
followup = st.chat_input(
    "Name a target column, ask to fetch online data, or enter symptoms/values to predict",
    max_chars=500,
)
if followup:
    text = followup.strip()
    project.setdefault("chat", []).append({"role": "user", "content": text})
    lowered = text.casefold()
    columns_for_prompt = list(df.columns) if df is not None else []
    trained_result = st.session_state.trained

    # 1. Online fetch request in chat
    if any(phrase in lowered for phrase in ("fetch", "online", "search data", "find data", "download data")) or "http://" in lowered or "https://" in lowered:
        with st.spinner("Searching online data sources…"):
            options, diagnostics = cached_online_search(text)
        st.session_state["online_search_query"] = text
        st.session_state["online_search_options"] = options
        st.session_state["online_search_diagnostics"] = diagnostics
        if options:
            answer = f"I found **{len(options)}** online dataset option(s) for `{text}`. Choose one below to load it."
        else:
            diag = f" ({'; '.join(diagnostics)})" if diagnostics else ""
            answer = f"I could not find a matching online CSV right now{diag}. You can pick a built-in sample or upload your own file below."
    # 2. Chat prediction when model is already trained
    elif trained_result is not None and (
        any(w in lowered for w in ("predict", "symptom", "i have", "feeling", "diagnose", "check"))
        or "=" in text
        or ":" in text
    ):
        row, matched = parse_chat_prediction_input(
            text,
            trained_result["features"],
            trained_result.get("feature_schema", []),
            trained_result.get("symptom_info"),
        )
        if row is not None:
            answer = _format_prediction_reply(trained_result, row, matched)
        else:
            matched_target = infer_target(text, columns_for_prompt) if columns_for_prompt else None
            if matched_target:
                project["target"] = matched_target
                project["target_confirmed"] = True
                st.session_state[f"quick_target_{project['slug']}"] = matched_target
                answer = f"Updated prediction target to **{matched_target}**. Re-train below if you want to update the model."
            else:
                feat_hint = ", ".join(trained_result["features"][:6])
                answer = (
                    f"To predict right here in chat, include values like `column=value` (for example `{trained_result['features'][0]}=...`), "
                    f"or open the **Predict** page for the full form. Features: {feat_hint}."
                )
    # 3. Target selection in chat
    elif columns_for_prompt:
        matched_target = infer_target(text, columns_for_prompt)
        if matched_target:
            project["target"] = matched_target
            project["target_confirmed"] = True
            st.session_state[f"quick_target_{project['slug']}"] = matched_target
            answer = f"Got it. I’ve selected **{matched_target}** as the value to predict. Review the input columns and click **Train my model** below."
        else:
            answer = (
                f"Your dataset has **{len(df):,} rows** and columns: {', '.join(columns_for_prompt[:10])}. "
                "Tell me which column name you want to predict, or select it in the dropdown below."
            )
    else:
        answer = "I’ve noted that. Use **Fetch online**, **Upload file**, or **Sample datasets** below to add data."

    project["chat"].append({"role": "assistant", "content": answer})
    save_active_project()
    st.rerun()

if df is None:
    matched_sample_id = match_sample_for_prompt(project.get("description", ""))
    catalog = get_sample_catalog()
    matched_sample = next((item for item in catalog if item["id"] == matched_sample_id), catalog[0])

    with st.chat_message("assistant"):
        st.write(
            "Let’s get data for your model. You can **fetch a dataset online** for your goal, "
            "**upload your own CSV/Excel file**, or **pick from the built-in sample datasets**."
        )

    source_mode = st.segmented_control(
        "Choose how to add data",
        ["Fetch online", "Upload file", "Sample datasets"],
        default="Fetch online",
        key=f"data_source_mode_{project['slug']}",
    )

    if source_mode == "Fetch online":
        with st.container(border=True):
            st.markdown("**Fetch public data online**")
            st.caption("Searches Yahoo Finance / Stooq (stocks, gold, crypto), Open-Meteo (weather), OpenML, Hugging Face, and public ML datasets.")
            with st.container(horizontal=True, vertical_alignment="bottom"):
                search_query = st.text_input(
                    "Topic or dataset URL",
                    value=st.session_state.get("online_search_query", project.get("description", "")),
                    placeholder="e.g. gold prices, weather in Tokyo, heart disease, titanic, or https://.../data.csv",
                    key=f"online_query_input_{project['slug']}",
                )
                do_search = st.button("Search online", type="primary", icon=":material/travel_explore:", key=f"search_online_btn_{project['slug']}")

            if do_search and search_query.strip():
                with st.spinner("Searching online data sources…"):
                    options, diagnostics = cached_online_search(search_query.strip())
                st.session_state["online_search_query"] = search_query.strip()
                st.session_state["online_search_options"] = options
                st.session_state["online_search_diagnostics"] = diagnostics

            online_options = st.session_state.get("online_search_options", [])
            online_diags = st.session_state.get("online_search_diagnostics", [])
            if online_diags:
                st.caption(" · ".join(online_diags))

            if online_options:
                for idx, opt in enumerate(online_options):
                    with st.container(border=True):
                        c_info, c_btn = st.columns([4, 1], vertical_alignment="center")
                        with c_info:
                            st.markdown(f"**{opt['title']}**")
                            st.caption(f"{opt['source']} · {opt['description']}")
                        with c_btn:
                            if st.button("Load", key=f"load_online_{project['slug']}_{idx}", width="stretch", icon=":material/download:"):
                                try:
                                    with st.spinner(f"Downloading {opt['title']}…"):
                                        fetched_df, meta = cached_online_fetch(opt)
                                    _apply_loaded_dataset(fetched_df, meta["title"], target_hint=meta.get("target_hint"))
                                    st.rerun()
                                except Exception as exc:
                                    st.error(f"Could not download this dataset: {exc}")
            elif do_search:
                st.info(
                    f"No online dataset loaded yet. Try refining your search keywords, pasting a direct CSV URL, or load the matching built-in **{matched_sample['name']}** sample below.",
                    title="No online match loaded",
                )

            st.divider()
            with st.container(horizontal=True, vertical_alignment="center"):
                st.caption(f"Instant offline/local option matching your goal: **{matched_sample['name']}**")
                if st.button(f"Use {matched_sample['name']}", key=f"quick_sample_{project['slug']}", icon=matched_sample["icon"]):
                    sample_df, sample_meta = load_sample_dataset(matched_sample["id"])
                    _apply_loaded_dataset(sample_df, sample_meta["name"], target_hint=sample_meta["recommended_target"])
                    st.rerun()

    elif source_mode == "Upload file":
        uploaded = st.file_uploader(
            "Add your dataset (CSV or Excel)",
            type=["csv", "xlsx", "xls"],
            key=f"chat_dataset_{project['slug']}",
            help="Your file is processed locally.",
        )
        if uploaded:
            try:
                raw = uploaded.getvalue()
                signature = f"{project['slug']}:{sha256(raw).hexdigest()}"
                if st.session_state.get("chat_upload_signature") != signature:
                    loaded_df = pd.read_csv(uploaded) if uploaded.name.lower().endswith(".csv") else pd.read_excel(uploaded)
                    if loaded_df.empty or not len(loaded_df.columns):
                        st.error("This file has no data rows or columns.")
                    else:
                        st.session_state.chat_upload_signature = signature
                        _apply_loaded_dataset(loaded_df, uploaded.name)
                        st.rerun()
            except Exception as exc:
                st.error(f"Could not read this file: {exc}")

    else:  # Sample datasets
        st.markdown("**Choose a built-in sample dataset**")
        for item in catalog:
            with st.container(border=True):
                c_info, c_btn = st.columns([4, 1], vertical_alignment="center")
                with c_info:
                    badge = " · :green-badge[Recommended for your goal]" if item["id"] == matched_sample["id"] else ""
                    st.markdown(f"**{item['name']}**{badge}")
                    st.caption(f"{item['category']} · {item['description']}")
                with c_btn:
                    if st.button("Load sample", key=f"sample_btn_{project['slug']}_{item['id']}", width="stretch", icon=item["icon"]):
                        sample_df, sample_meta = load_sample_dataset(item["id"])
                        _apply_loaded_dataset(sample_df, sample_meta["name"], target_hint=sample_meta["recommended_target"])
                        st.rerun()
    st.stop()

df = st.session_state.dataset
columns = list(df.columns)
rec = recommend_targets(df, project.get("description", ""))

with st.chat_message("assistant"):
    st.write(
        f"I’ve got **{len(df):,} rows** and **{len(columns)} columns**. "
        "Confirm what you want to predict and which input columns to use, then I’ll train and compare suitable models."
    )

# Interactive clarification if multiple plausible targets exist and user hasn't confirmed yet
if rec["needs_clarification"] and not project.get("target_confirmed") and rec["candidates"]:
    cand_cols = [c["column"] for c in rec["candidates"][:5]]
    with st.container(border=True):
        st.markdown(f"**Which column should the model predict?**")
        st.caption("Multiple columns look like good prediction targets. Pick one below or type it in the chat:")
        picked = st.pills(
            "Target candidates",
            cand_cols,
            key=f"clarify_target_{project['slug']}",
            label_visibility="collapsed",
        )
        if picked:
            project["target"] = picked
            project["target_confirmed"] = True
            st.session_state[f"quick_target_{project['slug']}"] = picked
            project.setdefault("chat", []).append({"role": "assistant", "content": f"Great — I’ll train models to predict **{picked}**."})
            save_active_project()
            st.rerun()

suggested = project.get("target") if project.get("target") in columns else rec["recommended"]
if suggested not in columns:
    suggested = columns[-1]

target_key = f"quick_target_{project['slug']}"
selectbox_kwargs = {
    "label": "What should the model predict?",
    "options": columns,
    "key": target_key,
    "help": "Choose the answer column first, then select which input columns to use below.",
}
if target_key not in st.session_state or st.session_state[target_key] not in columns:
    selectbox_kwargs["index"] = columns.index(suggested)
target = st.selectbox(**selectbox_kwargs)
if target != project.get("target"):
    project["target"] = target
    project["target_confirmed"] = True

input_options = [column for column in columns if column != target]
default_inputs = [c for c in rec["suggested_features"] if c != target] or input_options
selected_features = st.multiselect(
    "Which columns should the model use as inputs?",
    options=input_options,
    default=default_inputs,
    key=f"quick_features_{project['slug']}_{target}",
    help="ID/constant columns are unchecked automatically. For symptom prediction, keep symptom columns selected.",
)

task, issue = problem_type(df[target].dropna())
symptom_info = rec["symptom_info"]

roles = pd.DataFrame([
    {
        "Column": column,
        "Model role": "Prediction target" if column == target else "Selected input" if column in selected_features else "Not used",
        "Data type": str(df[column].dtype),
    }
    for column in columns
])
st.markdown("**Confirm the column roles** — only selected input columns are used to predict the target.")
if symptom_info.get("is_symptom") or target.casefold() in {"disease", "diagnosis", "condition", "prognosis"}:
    st.info(
        "Symptom Analyzer detected: predictions are educational ML estimates, not a medical diagnosis. Do not use them for treatment decisions.",
        title="Educational model notice",
    )
if issue:
    st.warning(issue)
elif not selected_features:
    st.warning("Choose at least one input column. For symptom prediction, select the symptom columns and leave ID/unused columns unchecked.")
else:
    st.caption(f"Detected problem: **{task.title()}** · {len(selected_features)} input column(s) selected.")

st.dataframe(
    roles,
    hide_index=True,
    width="stretch",
    height=min(220, 38 * (len(roles) + 1)),
    alt="Dataset columns and their roles in model training",
)

max_models = 6 if task.endswith("classification") else 5
default_models = min(4, max_models)

with st.form("quick_train", border=True):
    test_percent = st.select_slider("Keep aside for a fair test", options=[10, 15, 20, 25, 30], value=20, format_func=lambda x: f"{x}%")
    num_models = st.select_slider(
        "Models to compare",
        options=list(range(1, max_models + 1)),
        value=default_models,
        format_func=lambda x: f"{x} model{'s' if x > 1 else ''}",
    )
    submitted = st.form_submit_button(
        "Train my model",
        type="primary",
        icon=":material/model_training:",
        width="stretch",
        disabled=bool(issue) or not selected_features,
    )

if submitted:
    project["target"] = target
    project["target_confirmed"] = True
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

            result = train_models(
                df,
                target,
                test_percent / 100,
                42,
                num_models,
                feature_columns=selected_features,
                progress_callback=report_model,
            )
            st.session_state.trained = result
            project["target"] = target
            project["description"] = project.get("description", "")
            project.setdefault("chat", []).append(
                {
                    "role": "assistant",
                    "content": f"Your model is ready. **{result['best_model']}** performed best on the held-out data ({result['selection_metric']}: {result['best_score']:.3f}).",
                }
            )
            progress.progress(0.98, text="98% complete · Step 3 of 3 · Saving your trained model and chat")
            save_active_project()
            progress.progress(1.0, text="Complete · 100%")
            status.update(label="Training complete", state="complete", expanded=False)
        except Exception as exc:
            status.update(label="Training could not be completed", state="error")
            st.error(str(exc))

result = st.session_state.trained
if result and (result.get("target") != target or result.get("features") != selected_features):
    st.info("Your target or input selection changed. Train again to update the saved model.")
    result = None

if result:
    with st.chat_message("assistant"):
        st.success(f"Your model is ready: **{result['best_model']}** · {result['task'].title()} · target **{result['target']}**")
        for note in result.get("notes", []):
            st.caption(note)
    st.dataframe(result["metrics"], hide_index=True, width="stretch", alt="Trained model comparison metrics")
    pred_label = "Open Symptom Analyzer" if result.get("symptom_info", {}).get("is_symptom") else "Try a prediction"
    with st.container(horizontal=True):
        st.page_link("ml_studio/pages/prediction.py", label=pred_label, icon=":material/online_prediction:")
        st.page_link("ml_studio/pages/evaluation.py", label="Evaluate models", icon=":material/leaderboard:")
elif df is not None:
    st.caption("Training stays local. You can also ask in chat to predict once trained, or switch datasets from the Dataset page.")
