import os
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from preprocessing.filters import notch_filter, bandpass_filter, preprocess_signal
from utils.csv_handler import parse_ecg_csv, extract_ecg_features
from utils.ui_theme import apply_theme, render_hero, render_metric_card, plotly_dark_layout

st.set_page_config(page_title="ECG Analysis & Preprocessing", page_icon="📈", layout="wide")
apply_theme()

render_hero(
    "ECG Signal Analysis & Preprocessing",
    "Inspect raw vs. noise-filtered ECG waveforms, frequency spectra (FFT), and extracted morphological & rhythm features.",
)

source_mode = st.radio("Signal Source", ["Sample from MIT-BIH Test Set", "Upload Custom ECG CSV"], horizontal=True)

raw_sig = None
fs = 360

if source_mode == "Upload Custom ECG CSV":
    uploaded = st.file_uploader("Upload ECG CSV file (1, 2, or 12 leads)", type=["csv"])
    fs = st.number_input("Sampling Frequency (Hz)", min_value=100, max_value=1000, value=360, step=10)
    if uploaded is not None:
        raw_sig, _ = parse_ecg_csv(uploaded, target_len=256, fs=int(fs))
else:
    test_x_path = os.path.join("data", "processed", "X_test.npy")
    if os.path.exists(test_x_path):
        X_test = np.load(test_x_path, mmap_mode="r")
        idx = st.slider("Select Test Beat Index", 0, min(500, len(X_test) - 1), 0)
        clean_sig = np.array(X_test[idx], dtype=np.float32)
        # Add realistic 50 Hz powerline + baseline wander noise to demonstrate filter recovery
        t = np.arange(clean_sig.shape[1]) / fs
        noise = 0.25 * np.sin(2 * np.pi * 50.0 * t) + 0.35 * np.sin(2 * np.pi * 0.3 * t)
        raw_sig = clean_sig + noise[np.newaxis, :]
    else:
        st.warning("Processed dataset not found. Please upload a CSV or run data preparation.")

if raw_sig is not None:
    lead_idx = st.selectbox("Select Lead to Inspect", [0, 1], format_func=lambda i: f"Lead {i+1}")
    notch_freq = st.slider("Notch Filter Frequency (Hz)", 45.0, 65.0, 50.0, 5.0)
    lowcut = st.slider("Band-pass Low Cutoff (Hz)", 0.1, 2.0, 0.5, 0.1)
    highcut = st.slider("Band-pass High Cutoff (Hz)", 20.0, 60.0, 40.0, 5.0)

    notched = notch_filter(raw_sig, fs=fs, freq=notch_freq)
    bandpassed = bandpass_filter(notched, fs=fs, lowcut=lowcut, highcut=highcut)
    normalized = preprocess_signal(raw_sig, fs=fs)

    feats = extract_ecg_features(normalized, fs=int(fs))

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card("Samples", f"{feats['samples']}", f"{feats['duration_sec']:.2f} s @ {fs} Hz")
    with c2:
        render_metric_card("RMS Amplitude", f"{feats['rms_amplitude']:.3f}", "Normalized Units")
    with c3:
        render_metric_card("Peak-to-Peak", f"{feats['peak_to_peak']:.3f}", f"Detected Peaks: {feats['detected_peaks']}")
    with c4:
        bpm_str = f"{feats['estimated_bpm']:.1f} BPM" if feats["estimated_bpm"] else "Single Beat Window"
        render_metric_card("Estimated Rate", bpm_str, "R-Peak Interval")

    t_axis = np.arange(raw_sig.shape[1]) / fs
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t_axis, y=raw_sig[lead_idx], name="Raw / Noisy Signal", line=dict(color="#64748B", width=1.4)))
    fig.add_trace(go.Scatter(x=t_axis, y=bandpassed[lead_idx], name="Filtered (Notch + Band-pass)", line=dict(color="#00E5FF", width=2.2)))
    plotly_dark_layout(fig, title=f"Lead {lead_idx+1}: Raw vs. Filtered ECG Waveform", height=380)
    fig.update_xaxes(title_text="Time (s)")
    fig.update_yaxes(title_text="Amplitude")
    st.plotly_chart(fig, use_container_width=True)

    # Frequency spectrum comparison
    freqs = np.fft.rfftfreq(raw_sig.shape[1], d=1.0 / fs)
    fft_raw = np.abs(np.fft.rfft(raw_sig[lead_idx]))
    fft_filt = np.abs(np.fft.rfft(bandpassed[lead_idx]))

    fig_fft = go.Figure()
    fig_fft.add_trace(go.Scatter(x=freqs, y=fft_raw, name="Raw Spectrum", line=dict(color="#94A3B8", width=1.5)))
    fig_fft.add_trace(go.Scatter(x=freqs, y=fft_filt, name="Filtered Spectrum", line=dict(color="#38BDF8", width=2.2)))
    plotly_dark_layout(fig_fft, title="Frequency Spectrum (FFT) — Noise Attenuation", height=320)
    fig_fft.update_xaxes(title_text="Frequency (Hz)", range=[0, min(100, fs / 2)])
    fig_fft.update_yaxes(title_text="Magnitude")
    st.plotly_chart(fig_fft, use_container_width=True)
