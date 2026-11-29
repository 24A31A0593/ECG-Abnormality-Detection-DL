import json
import os
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.ui_theme import apply_theme, render_hero, plotly_dark_layout

st.set_page_config(page_title="Model Comparison", page_icon="📊", layout="wide")
apply_theme()

render_hero(
    "Deep Learning Model Comparison & Benchmarking",
    "Genuine experimental results evaluated on the independent held-out MIT-BIH test set across all 5 architectures.",
)

comp_path = os.path.join("results", "comparison_summary.json")
if not os.path.exists(comp_path):
    st.warning("No evaluation results found yet. Run `python evaluate.py --model all` after training.")
    st.stop()

with open(comp_path, "r") as f:
    results = json.load(f)

rows = []
for r in results:
    rows.append({
        "Model": r["model_name"],
        "Accuracy (%)": round(r["accuracy"] * 100, 2),
        "Precision (%)": round(r["precision"] * 100, 2),
        "Recall (%)": round(r["recall"] * 100, 2),
        "F1-Score (%)": round(r["f1_score"] * 100, 2),
        "Sensitivity (%)": round(r["sensitivity"] * 100, 2),
        "Specificity (%)": round(r["specificity"] * 100, 2),
        "ROC-AUC": round(r["roc_auc"], 4),
        "Train Time (s)": round(r["training_time_sec"], 1) if r["training_time_sec"] else None,
        "Pred Time (s)": round(r["prediction_time_sec"], 3),
    })

df = pd.DataFrame(rows).sort_values("Accuracy (%)", ascending=False)
st.subheader("Performance Comparison Table")
st.dataframe(df, use_container_width=True, hide_index=True)

col1, col2 = st.columns(2)

with col1:
    fig_metrics = go.Figure()
    for metric, color in [
        ("Accuracy (%)", "#00E5FF"),
        ("F1-Score (%)", "#38BDF8"),
        ("Sensitivity (%)", "#34D399"),
        ("Specificity (%)", "#818CF8"),
    ]:
        fig_metrics.add_trace(go.Bar(name=metric, x=df["Model"], y=df[metric], marker_color=color))
    fig_metrics.update_layout(barmode="group")
    plotly_dark_layout(fig_metrics, title="Classification Metrics Comparison (%)", height=380)
    fig_metrics.update_yaxes(range=[max(0, df[["Accuracy (%)", "F1-Score (%)", "Sensitivity (%)", "Specificity (%)"]].min().min() - 5), 101])
    st.plotly_chart(fig_metrics, use_container_width=True)

with col2:
    fig_roc = go.Figure()
    palette = ["#00E5FF", "#38BDF8", "#34D399", "#A78BFA", "#F472B6"]
    for idx, r in enumerate(results):
        roc = r.get("roc_curve", {})
        if roc:
            fig_roc.add_trace(
                go.Scatter(
                    x=roc["fpr"],
                    y=roc["tpr"],
                    mode="lines",
                    name=f"{r['model_name']} (AUC={r['roc_auc']:.4f})",
                    line=dict(color=palette[idx % len(palette)], width=2.2),
                )
            )
    fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(color="#64748B", dash="dash")))
    plotly_dark_layout(fig_roc, title="ROC Curves (Independent Test Set)", height=380)
    fig_roc.update_xaxes(title_text="False Positive Rate")
    fig_roc.update_yaxes(title_text="True Positive Rate")
    st.plotly_chart(fig_roc, use_container_width=True)

st.subheader("Confusion Matrix & Training Dynamics")
sel_name = st.selectbox("Inspect Model Details", [r["model_name"] for r in results])
sel_r = next(r for r in results if r["model_name"] == sel_name)

c_left, c_right = st.columns(2)
with c_left:
    cm = sel_r["confusion_matrix"]
    fig_cm = px.imshow(
        cm,
        text_auto=True,
        x=["Pred Normal", "Pred Abnormal"],
        y=["True Normal", "True Abnormal"],
        color_continuous_scale="Blues",
    )
    plotly_dark_layout(fig_cm, title=f"Confusion Matrix — {sel_name}", height=340)
    st.plotly_chart(fig_cm, use_container_width=True)

with c_right:
    hist = sel_r.get("history", {})
    if hist and "val_acc" in hist:
        epochs = list(range(1, len(hist["val_acc"]) + 1))
        fig_hist = go.Figure()
        fig_hist.add_trace(go.Scatter(x=epochs, y=[a * 100 for a in hist["val_acc"]], name="Val Accuracy (%)", line=dict(color="#00E5FF", width=2.4)))
        fig_hist.add_trace(go.Scatter(x=epochs, y=[f * 100 for f in hist["val_f1"]], name="Val F1-Score (%)", line=dict(color="#34D399", width=2.2)))
        plotly_dark_layout(fig_hist, title=f"Validation Learning Curve — {sel_name}", height=340)
        fig_hist.update_xaxes(title_text="Epoch")
        fig_hist.update_yaxes(title_text="Score (%)")
        st.plotly_chart(fig_hist, use_container_width=True)
    else:
        st.info("Training history not recorded for this model.")
