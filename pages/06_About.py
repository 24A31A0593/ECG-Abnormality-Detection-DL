import json
import os
import streamlit as st
from utils.ui_theme import apply_theme, render_hero

st.set_page_config(page_title="About & Methodology", page_icon="ℹ️", layout="wide")
apply_theme()

render_hero(
    "About the Project & Methodology",
    "Dataset documentation, signal processing methodology, deep learning architectures, and clinical disclaimer.",
)

summary_path = os.path.join("data", "processed", "dataset_summary.json")
if os.path.exists(summary_path):
    with open(summary_path, "r") as f:
        ds = json.load(f)
else:
    ds = {}

c1, c2 = st.columns(2)
with c1:
    st.markdown(
        """
        <div class="info-panel">
            <h4 style="color:#38BDF8; margin-top:0;">1. Dataset & Labeling</h4>
            <p><b>Source:</b> PhysioNet MIT-BIH Arrhythmia Database (<code>mitdb</code>), 48 half-hour two-channel ambulatory ECG recordings digitized at 360 Hz.</p>
            <p><b>Beat Segmentation:</b> 256-sample (~0.71 s) windows centered on cardiologist-annotated R-peaks.</p>
            <p><b>Classes (AAMI EC57 mapping):</b></p>
            <ul>
                <li><b>Class 0 — Normal:</b> N, L, R, e, j</li>
                <li><b>Class 1 — Abnormal (Arrhythmia):</b> A, a, J, S, V, E, F, /, f, Q</li>
            </ul>
            <p><b>Leakage Prevention:</b> Stratified 70% Train / 15% Validation / 15% Independent Test split with zero shared samples.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with c2:
    st.markdown(
        """
        <div class="info-panel">
            <h4 style="color:#38BDF8; margin-top:0;">2. Deep Learning Architectures</h4>
            <ul>
                <li><b>1D-CNN:</b> 3-stage 1D convolutional feature extractor with BatchNorm and global pooling.</li>
                <li><b>Bi-LSTM:</b> 2-layer bidirectional LSTM capturing temporal rhythm dependencies.</li>
                <li><b>CNN-LSTM:</b> Hybrid local morphological convolutions followed by Bi-LSTM sequence modeling.</li>
                <li><b>ResNet-1D:</b> Deep residual blocks with skip connections for gradient stability.</li>
                <li><b>SE-ResNet + BiGRU (Final):</b> Multi-scale convolutions (kernel 5 & 15) + Squeeze-and-Excitation channel attention + BiGRU context.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

if ds:
    st.subheader("Dataset Statistics")
    st.json(ds)

st.info(
    "**Disclaimer:** This application is a research and educational deep learning demonstration. "
    "It is not FDA-cleared or intended for standalone clinical diagnosis."
)
