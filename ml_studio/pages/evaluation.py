import pandas as pd
import plotly.express as px
import streamlit as st

from ml_studio.ui.components import require_project

if not require_project(): st.stop()
st.title("Evaluate")
result = st.session_state.trained
if not result:
    st.info("Train models first to see test-set evaluation results.")
    st.stop()
st.caption("Every score below was calculated using the held-out test split from the latest training run.")
data = pd.DataFrame(result["metrics"])
valid = data[data["Model"].notna()]
if "Error" in valid.columns: valid = valid[valid["Error"].isna()]
best = result["best_model"]
st.success(f"Selected model: **{best}** — highest {result['selection_metric']} among models that trained successfully.")
def highlight_selected(row):
    color = "background-color: #e5f5ef; font-weight: 600" if row.get("Model") == best else ""
    return [color] * len(row)

st.dataframe(
    data.style.apply(highlight_selected, axis=1),
    hide_index=True,
    width="stretch",
    alt="Evaluation metrics table for all trained models",
    column_config={c: st.column_config.NumberColumn(c, format="%.3f") for c in data.select_dtypes("number").columns},
)
metric = "F1" if result["task"].endswith("classification") else "R²"
if metric in valid:
    chart = px.bar(valid, x="Model", y=metric, color="Model", title=f"Held-out {metric} comparison", text_auto=".3f", color_discrete_sequence=px.colors.qualitative.Safe)
    chart.update_layout(showlegend=False, yaxis_range=[0, 1] if metric == "F1" else None, margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(chart, width="stretch", alt=f"Bar chart comparing {metric} scores for trained models")
st.subheader("Model card")
cards = st.columns(4)
cards[0].metric("Best model", best)
cards[1].metric("Problem", result["task"].title())
cards[2].metric("Training rows", f"{result['train_rows']:,}")
cards[3].metric("Testing rows", f"{result['test_rows']:,}")
st.write(f"**Features:** {len(result['features'])} · **Target:** {result['target']} · **Selection metric:** {result['selection_metric']} = {result['best_score']:.3f}")
st.caption(f"Training completed: {result.get('completed_at', 'Unknown')} · Pipeline and metrics saved to the local project.")
model = result["pipeline"].named_steps["model"]
if hasattr(model, "feature_importances_"):
    preprocessor = result["pipeline"].named_steps["preprocess"]
    try:
        names = preprocessor.get_feature_names_out()
        imp = pd.DataFrame({"Feature": names, "Importance": model.feature_importances_}).sort_values("Importance", ascending=False).head(15)
        st.subheader("Feature importance")
        st.caption("Tree-based model feature importance; this describes split usage and does not establish causation.")
        st.bar_chart(imp.set_index("Feature"), horizontal=True, alt="Top feature importances from the selected tree model")
    except (ValueError, AttributeError):
        pass
for note in result.get("notes", []):
    st.info(note)

with st.sidebar:
    st.markdown("### ML Assistant")
    st.write(f"I trained {len(valid)} model(s) using {result['train_rows']:,} training examples and {result['test_rows']:,} held-out examples.")
    st.write(f"{best} had the highest test-set {result['selection_metric']} ({result['best_score']:.3f}) in this run.")
    st.caption("This summary is generated from the run results. It is not an LLM explanation.")
