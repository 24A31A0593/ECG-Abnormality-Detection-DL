import json
import os
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from utils.ui_theme import apply_theme, render_hero, render_metric_card, plotly_dark_layout

st.set_page_config(
    page_title="ECG Abnormality Detection | Dashboard",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_theme()

with st.sidebar:
    st.markdown("### 🫀 CardioAI Diagnostics")
    st.caption("Deep Learning ECG Abnormality Detection System")
    st.markdown("---")
    st.markdown("**Pipeline**")
    st.markdown("1. Signal Acquisition (MIT-BIH)\n2. Notch + Bandpass Filtering\n3. Multi-Model Deep Learning\n4. 1D Grad-CAM Explainability")

render_hero(
    "ECG ABNORMALITY DETECTION USING DEEP LEARNING",
    "Research-grade cardiac arrhythmia screening powered by 1D-CNN, Bi-LSTM, CNN-LSTM, ResNet-1D, and SE-ResNet + BiGRU architectures.",
)

# Load dataset summary & model comparison results if available
summary_path = os.path.join("data", "processed", "dataset_summary.json")
comp_path = os.path.join("results", "comparison_summary.json")

dataset_summary = {}
if os.path.exists(summary_path):
    with open(summary_path, "r") as f:
        dataset_summary = json.load(f)

comp_results = []
if os.path.exists(comp_path):
    with open(comp_path, "r") as f:
        comp_results = json.load(f)

best_model = max(comp_results, key=lambda x: x["accuracy"]) if comp_results else None

col1, col2, col3, col4 = st.columns(4)
with col1:
    total_beats = f"{dataset_summary.get('total_beats', 0):,}" if dataset_summary else "Pending"
    render_metric_card("Total ECG Beats", total_beats, f"{dataset_summary.get('num_records', 48)} MIT-BIH Records")
with col2:
    best_acc = f"{best_model['accuracy']*100:.2f}%" if best_model else "Pending"
    render_metric_card("Best Test Accuracy", best_acc, f"ROC-AUC: {best_model['roc_auc']:.4f}" if best_model else "Train models to view")
with col3:
    sel_name = best_model["model_name"] if best_model else "Pending"
    render_metric_card("Selected Best Model", sel_name, "Independent Held-Out Test Set")
with col4:
    f1_val = f"{best_model['f1_score']*100:.2f}%" if best_model else "Pending"
    render_metric_card("Best F1-Score", f1_val, f"Sens: {best_model['sensitivity']*100:.1f}% | Spec: {best_model['specificity']*100:.1f}%" if best_model else "")

st.markdown("<br>", unsafe_allow_html=True)

left, right = st.columns([1.35, 1.0])

with left:
    st.subheader("Live ECG Waveform Preview (Test Set Sample)")
    test_x_path = os.path.join("data", "processed", "X_test.npy")
    test_y_path = os.path.join("data", "processed", "y_test.npy")
    if os.path.exists(test_x_path) and os.path.exists(test_y_path):
        X_test = np.load(test_x_path, mmap_mode="r")
        y_test = np.load(test_y_path, mmap_mode="r")
        cls_choice = st.radio("Preview Class", ["Normal Beat (Class 0)", "Abnormal Beat (Class 1)"], horizontal=True)
        target_cls = 0 if "Normal" in cls_choice else 1
        idxs = np.where(y_test == target_cls)[0]
        sample_idx = int(idxs[0]) if len(idxs) > 0 else 0
        sig = X_test[sample_idx]
        t_axis = np.arange(sig.shape[1]) / 360.0

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=t_axis, y=sig[0], mode="lines", name="Lead I / MLII", line=dict(color="#00E5FF", width=2.2)))
        fig.add_trace(go.Scatter(x=t_axis, y=sig[1], mode="lines", name="Lead II / V1-V5", line=dict(color="#38BDF8", width=1.6, dash="dot")))
        plotly_dark_layout(fig, title=f"Preprocessed 2-Lead ECG Beat ({'Normal' if target_cls == 0 else 'Abnormal'})", height=350)
        fig.update_xaxes(title_text="Time (seconds)")
        fig.update_yaxes(title_text="Normalized Amplitude (z-score)")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Processed test data not found yet. Run `python -m data.loader` to prepare the dataset.")

with right:
    st.subheader("System Architecture Overview")
    st.markdown(
        """
        <div class="info-panel">
            <h4 style="margin-top:0; color:#38BDF8;">End-to-End Diagnostic Pipeline</h4>
            <ul style="color:#CBD5E1; line-height:1.7; padding-left:1.2rem;">
                <li><b>Dataset:</b> PhysioNet MIT-BIH Arrhythmia Database (360 Hz, 48 recordings)</li>
                <li><b>Noise Removal:</b> 50 Hz IIR Notch + 0.5–40 Hz Butterworth Band-pass</li>
                <li><b>Models Compared:</b> 1D-CNN, Bi-LSTM, CNN-LSTM, ResNet-1D, SE-ResNet + BiGRU</li>
                <li><b>Anti-Leakage Split:</b> Stratified 70% Train / 15% Validation / 15% Test</li>
                <li><b>Explainability:</b> 1D Grad-CAM morphological attention overlay</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if comp_results:
        names = [r["model_name"] for r in comp_results]
        accs = [r["accuracy"] * 100 for r in comp_results]
        fig_bar = go.Figure(
            go.Bar(
                x=accs,
                y=names,
                orientation="h",
                marker=dict(color=["#00E5FF" if r == best_model else "#0284C7" for r in comp_results]),
                text=[f"{a:.2f}%" for a in accs],
                textposition="inside",
            )
        )
        plotly_dark_layout(fig_bar, title="Test Accuracy Across Models (%)", height=250)
        fig_bar.update_xaxes(range=[max(0, min(accs) - 5), 100.5])
        st.plotly_chart(fig_bar, use_container_width=True)
