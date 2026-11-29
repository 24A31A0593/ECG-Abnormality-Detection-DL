import numpy as np
from scipy import signal

def notch_filter(ecg_signal, fs=500, freq=50.0, quality=30.0):
    """Apply a notch (band‑stop) filter to remove power‑line interference.
    Parameters
    ----------
    ecg_signal : np.ndarray
        Shape (12, N) or (N,) array.
    fs : float
        Sampling frequency in Hz.
    freq : float
        Frequency to be notched out (default 50 Hz).
    quality : float
        Quality factor; higher means narrower notch.
    """
    b, a = signal.iirnotch(freq, quality, fs)
    return signal.filtfilt(b, a, ecg_signal, axis=-1)

def bandpass_filter(ecg_signal, fs=500, lowcut=0.5, highcut=40.0, order=5):
    """Band‑pass filter to retain typical ECG frequencies.
    Returns filtered signal with same shape.
    """
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = signal.butter(order, [low, high], btype='band')
    return signal.filtfilt(b, a, ecg_signal, axis=-1)

def preprocess_signal(ecg_signal, fs=500):
    """Full preprocessing pipeline: notch -> band‑pass -> normalization.
    The input is expected as a NumPy array of shape (12, N).
    """
    # Remove power‑line noise
    filtered = notch_filter(ecg_signal, fs=fs)
    # Keep ECG band
    filtered = bandpass_filter(filtered, fs=fs)
    # Normalize per‑lead to zero mean, unit variance
    mean = filtered.mean(axis=-1, keepdims=True)
    std = filtered.std(axis=-1, keepdims=True) + 1e-8
    normalized = (filtered - mean) / std
    return normalized
