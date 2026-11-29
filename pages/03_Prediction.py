import json
import os
from datetime import datetime
import numpy as np
import plotly.graph_objects as go
import streamlit as st
import torch

from models.cnn import CNNModel
from models.lstm import LSTMModel
from models.cnn_lstm import CNNLSTMModel
from models.resnet1d import ResNet1DModel
from models.final_model import FinalModel
from utils.csv_handler import parse_ecg_csv, extract_ecg_features
from utils.ui_theme import apply_theme, render_hero, render_metric_card, plotly_dark_layout

st.set_page_config(page_title="ECG Prediction & Report", page_icon="🩺", layout="wide")
apply_theme()

MODEL_MAP = {
    "final": ("SE-ResNet + BiGRU (Final)", FinalModel),
    "resnet1d": ("ResNet-1D", ResNet1DModel),
    "cnn_lstm": ("CNN-LSTM", CNNLSTMModel),
    "cnn": ("1D-CNN", CNNModel),
    "lstm": ("Bi-LSTM", LSTMModel),
}

render_hero(
    "ECG Abnormality Prediction & Diagnostic Report",
    "Upload a patient ECG CSV file or select a real test-set recording to run inference, inspect confidence scores, and export a report.",
)


@st.cache_resource
def load_trained_model(model_key: str):
    _, cls = MODEL_MAP[model_key]
    model = cls(num_leads=2, seq_len=256, num_classes=2)
    ckpt = os.path.join("saved_models", f"{model_key}.pth")
    if not os.path.exists(ckpt):
        return None
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    model.eval()
    return model


available_models = [k for k in MODEL_MAP if os.path.exists(os.path.join("saved_models", f"{k}.pth"))]
if not available_models:
    st.warning("No trained model checkpoints found in `saved_models/`. Run `train.py` first.")
    st.stop()

col_cfg1, col_cfg2 = st.columns(2)
with col_cfg1:
    selected_key = st.selectbox(
        "Select Deep Learning Model",
        available_models,
        format_func=lambda k: MODEL_MAP[k][0],
    )
with col_cfg2:
    input_mode = st.radio("Input Source", ["Upload CSV File", "Real Test-Set Sample"], horizontal=True)

signal_processed = None
true_label = None
sample_name = "Uploaded_ECG.csv"

if input_mode == "Upload CSV File":
    uploaded = st.file_uploader("Upload ECG CSV (columns or rows as leads)", type=["csv"])
    if uploaded is not None:
        sample_name = uploaded.name
        try:
            _, signal_processed = parse_ecg_csv(uploaded, target_len=256, fs=360)
        except Exception as e:
            st.error(f"Could not parse CSV: {e}")
else:
    test_x_path = os.path.join("data", "processed", "X_test.npy")
    test_y_path = os.path.join("data", "processed", "y_test.npy")
    if os.path.exists(test_x_path) and os.path.exists(test_y_path):
        X_test = np.load(test_x_path, mmap_mode="r")
        y_test = np.load(test_y_path, mmap_mode="r")
        idx = st.number_input("Test Sample Index", min_value=0, max_value=len(X_test) - 1, value=0, step=1)
        signal_processed = np.array(X_test[int(idx)], dtype=np.float32)
        true_label = int(y_test[int(idx)])
        sample_name = f"MITBIH_Test_Beat_{idx}.csv"

if signal_processed is not None:
    model = load_trained_model(selected_key)
    with st.spinner("Running deep learning inference..."):
        tensor_x = torch.tensor(signal_processed, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            logits = model(tensor_x)
            probs = torch.softmax(logits, dim=1).numpy()[0]

    pred_class = int(np.argmax(probs))
    confidence = float(probs[pred_class]) * 100.0
    label_str = "Normal Sinus Beat" if pred_class == 0 else "Abnormal / Arrhythmia Detected"
    badge_cls = "status-badge-normal" if pred_class == 0 else "status-badge-abnormal"

    st.markdown(
        f"""
        <div class="info-panel" style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:1rem;">
            <div>
                <div class="metric-label">Prediction Result ({MODEL_MAP[selected_key][0]})</div>
                <span class="{badge_cls}">{label_str}</span>
            </div>
            <div>
                <div class="metric-label">Confidence Score</div>
                <div class="metric-value">{confidence:.2f}%</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        render_metric_card("P(Normal)", f"{probs[0]*100:.2f}%", "Class 0 Probability")
    with c2:
        render_metric_card("P(Abnormal)", f"{probs[1]*100:.2f}%", "Class 1 Probability")
    with c3:
        gt_text = ("Normal" if true_label == 0 else "Abnormal") if true_label is not None else "External CSV"
        render_metric_card("Ground Truth", gt_text, f"Sample: {sample_name}")

    # Waveform plot
    t_axis = np.arange(signal_processed.shape[1]) / 360.0
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t_axis, y=signal_processed[0], name="Lead 1", line=dict(color="#00E5FF", width=2.2)))
    fig.add_trace(go.Scatter(x=t_axis, y=signal_processed[1], name="Lead 2", line=dict(color="#38BDF8", width=1.6, dash="dot")))
    plotly_dark_layout(fig, title=f"ECG Waveform — {sample_name}", height=340)
    fig.update_xaxes(title_text="Time (s)")
    fig.update_yaxes(title_text="Normalized Amplitude")
    st.plotly_chart(fig, use_container_width=True)

    # Downloadable detailed report
    feats = extract_ecg_features(signal_processed, fs=360)
    report = {
        "timestamp": datetime.now().isoformat(),
        "sample_name": sample_name,
        "model_used": MODEL_MAP[selected_key][0],
        "prediction": label_str,
        "predicted_class": pred_class,
        "confidence_percent": round(confidence, 4),
        "probabilities": {"Normal": round(float(probs[0]), 6), "Abnormal": round(float(probs[1]), 6)},
        "ground_truth": ("Normal" if true_label == 0 else "Abnormal") if true_label is not None else None,
        "signal_features": feats,
        "disclaimer": "For research and educational screening only; not a certified medical device.",
    }
    st.download_button(
        "Download Detailed Prediction Report (JSON)",
        data=json.dumps(report, indent=2),
        file_name=f"ecg_report_{selected_key}.json",
        mime="application/json",
    )
