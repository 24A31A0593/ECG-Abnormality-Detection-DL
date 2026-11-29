import numpy as np
import pandas as pd
from scipy.signal import resample, find_peaks
from preprocessing.filters import preprocess_signal


def parse_ecg_csv(uploaded_file, target_len=256, fs=360):
    """Parse an uploaded CSV ECG file into raw and preprocessed (2, target_len) arrays.

    Supports:
    - Single-column or multi-column numeric CSV (with or without headers)
    - Wide format (channels x samples) or tall format (samples x channels)
    """
    try:
        df = pd.read_csv(uploaded_file)
    except Exception:
        uploaded_file.seek(0)
        df = pd.read_csv(uploaded_file, header=None)

    # Keep only numeric columns
    num_df = df.select_dtypes(include=[np.number])
    if num_df.empty:
        uploaded_file.seek(0)
        num_df = pd.read_csv(uploaded_file, header=None).apply(pd.to_numeric, errors="coerce").dropna(axis=1, how="all")

    arr = num_df.dropna().to_numpy(dtype=np.float32)
    if arr.size == 0:
        raise ValueError("Uploaded CSV does not contain valid numeric ECG samples.")

    # Orient as (channels, samples)
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]
    elif arr.shape[0] > arr.shape[1] and arr.shape[1] <= 12:
        arr = arr.T

    # Ensure 2 leads for model compatibility
    if arr.shape[0] == 1:
        arr = np.repeat(arr, 2, axis=0)
    elif arr.shape[0] > 2:
        arr = arr[:2, :]

    raw_signal = arr.copy()

    # Resample to target_len if needed
    if arr.shape[1] != target_len:
        arr = resample(arr, target_len, axis=1).astype(np.float32)

    # Preprocess (notch + bandpass + z-score)
    if arr.shape[1] >= 36:
        processed = preprocess_signal(arr, fs=fs).astype(np.float32)
    else:
        mean = arr.mean(axis=-1, keepdims=True)
        std = arr.std(axis=-1, keepdims=True) + 1e-8
        processed = ((arr - mean) / std).astype(np.float32)

    return raw_signal, processed


def extract_ecg_features(signal_2d: np.ndarray, fs: int = 360):
    """Compute interpretable signal statistics from a (2, N) ECG array."""
    lead0 = signal_2d[0]
    peaks, _ = find_peaks(lead0, distance=max(int(0.3 * fs), 10), prominence=0.4 * np.std(lead0))
    if len(peaks) >= 2:
        rr_sec = np.diff(peaks) / fs
        est_hr = float(60.0 / np.mean(rr_sec))
        rr_std_ms = float(np.std(rr_sec) * 1000.0)
    else:
        est_hr = None
        rr_std_ms = None

    return {
        "samples": int(lead0.shape[0]),
        "duration_sec": float(lead0.shape[0] / fs),
        "rms_amplitude": float(np.sqrt(np.mean(lead0 ** 2))),
        "peak_to_peak": float(np.ptp(lead0)),
        "mean": float(np.mean(lead0)),
        "std": float(np.std(lead0)),
        "detected_peaks": int(len(peaks)),
        "estimated_bpm": est_hr,
        "hrv_sdnn_ms": rr_std_ms,
    }
