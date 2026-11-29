import os
import numpy as np
import plotly.graph_objects as go
import streamlit as st
import torch

from models.cnn import CNNModel
from models.lstm import LSTMModel
from models.cnn_lstm import CNNLSTMModel
from models.resnet1d import ResNet1DModel
from models.final_model import FinalModel
from utils.gradcam import generate_gradcam_1d
from utils.ui_theme import apply_theme, render_hero, plotly_dark_layout

st.set_page_config(page_title="Explainable Deep Learning (Grad-CAM)", page_icon="🔍", layout="wide")
apply_theme()

MODEL_MAP = {
    "final": ("SE-ResNet + BiGRU (Final)", FinalModel),
    "resnet1d": ("ResNet-1D", ResNet1DModel),
    "cnn_lstm": ("CNN-LSTM", CNNLSTMModel),
    "cnn": ("1D-CNN", CNNModel),
    "lstm": ("Bi-LSTM (Gradient Saliency)", LSTMModel),
}

render_hero(
    "Explainable Deep Learning (1D Grad-CAM)",
    "Visualize which temporal segments of the ECG waveform (P-wave, QRS complex, ST-T segment) contributed most to the model's decision.",
)

available_models = [k for k in MODEL_MAP if os.path.exists(os.path.join("saved_models", f"{k}.pth"))]
test_x_path = os.path.join("data", "processed", "X_test.npy")
test_y_path = os.path.join("data", "processed", "y_test.npy")

if not available_models or not os.path.exists(test_x_path):
    st.warning("Trained models and processed test data are required for Grad-CAM visualization.")
    st.stop()

X_test = np.load(test_x_path, mmap_mode="r")
y_test = np.load(test_y_path, mmap_mode="r")

col1, col2 = st.columns(2)
with col1:
    model_key = st.selectbox("Model to Explain", available_models, format_func=lambda k: MODEL_MAP[k][0])
with col2:
    sample_idx = st.slider("Test Beat Index", 0, min(1000, len(X_test) - 1), 0)

_, cls = MODEL_MAP[model_key]
model = cls(num_leads=2, seq_len=256, num_classes=2)
model.load_state_dict(torch.load(os.path.join("saved_models", f"{model_key}.pth"), map_location="cpu"))

sig = np.array(X_test[sample_idx], dtype=np.float32)
tensor_x = torch.tensor(sig, dtype=torch.float32).unsqueeze(0)
cam, pred_class, probs = generate_gradcam_1d(model, tensor_x)

gt_label = "Normal" if int(y_test[sample_idx]) == 0 else "Abnormal"
pred_label = "Normal" if pred_class == 0 else "Abnormal"

st.markdown(
    f"""
    <div class="info-panel">
        <b>Ground Truth:</b> {gt_label} &nbsp;|&nbsp;
        <b>Predicted:</b> {pred_label} ({probs[pred_class]*100:.2f}% confidence) &nbsp;|&nbsp;
        <b>Peak Attention Time:</b> {np.argmax(cam)/360.0:.3f} s
    </div>
    """,
    unsafe_allow_html=True,
)

t_axis = np.arange(sig.shape[1]) / 360.0

fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=t_axis,
        y=sig[0],
        mode="lines+markers",
        name="Lead 1 + Importance",
        line=dict(color="rgba(56, 189, 248, 0.45)", width=2),
        marker=dict(
            size=6,
            color=cam,
            colorscale="Turbo",
            showscale=True,
            colorbar=dict(title="Importance"),
        ),
    )
)
plotly_dark_layout(fig, title=f"1D Grad-CAM Morphological Importance — {MODEL_MAP[model_key][0]}", height=400)
fig.update_xaxes(title_text="Time (s)")
fig.update_yaxes(title_text="Normalized Amplitude")
st.plotly_chart(fig, use_container_width=True)

fig_cam = go.Figure(go.Scatter(x=t_axis, y=cam, fill="tozeroy", line=dict(color="#00E5FF", width=2), name="Grad-CAM Weight"))
plotly_dark_layout(fig_cam, title="Normalized Temporal Attention Profile [0, 1]", height=250)
fig_cam.update_xaxes(title_text="Time (s)")
fig_cam.update_yaxes(title_text="Attention")
st.plotly_chart(fig_cam, use_container_width=True)
