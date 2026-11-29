import os
import json
import numpy as np
import wfdb
from sklearn.model_selection import train_test_split
from preprocessing.filters import preprocess_signal

DATA_DIR = os.path.join(os.path.dirname(__file__), "mitdb")
PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "processed")

# AAMI EC57 beat annotation mapping to binary classes:
# 0 = Normal (N, L, R, e, j)
# 1 = Abnormal / Arrhythmia (A, a, J, S, V, E, F, /, f, Q)
NORMAL_SYMBOLS = {"N", "L", "R", "e", "j"}
ABNORMAL_SYMBOLS = {"A", "a", "J", "S", "V", "E", "F", "/", "f", "Q"}

WINDOW_HALF = 128  # 256 samples total (~0.71 s at 360 Hz)


def get_record_list(data_dir=DATA_DIR):
    """Return sorted list of available MIT-BIH record IDs."""
    records = []
    if not os.path.isdir(data_dir):
        return records
    for fname in os.listdir(data_dir):
        if fname.endswith(".hea"):
            records.append(os.path.splitext(fname)[0])
    return sorted(records)


def extract_beats_from_record(record_id, data_dir=DATA_DIR, window_half=WINDOW_HALF):
    """Load a single MIT-BIH record, preprocess signal, and extract beat windows."""
    rec_path = os.path.join(data_dir, record_id)
    record = wfdb.rdrecord(rec_path)
    ann = wfdb.rdann(rec_path, "atr")

    sig = record.p_signal.T.astype(np.float32)  # (channels, N)
    if sig.shape[0] == 1:
        sig = np.repeat(sig, 2, axis=0)
    elif sig.shape[0] > 2:
        sig = sig[:2]

    # Replace any NaNs/Infs before filtering
    sig = np.nan_to_num(sig, nan=0.0, posinf=0.0, neginf=0.0)
    sig = preprocess_signal(sig, fs=record.fs)

    beats = []
    labels = []
    total_len = sig.shape[1]

    for sample_idx, sym in zip(ann.sample, ann.symbol):
        if sym in NORMAL_SYMBOLS:
            label = 0
        elif sym in ABNORMAL_SYMBOLS:
            label = 1
        else:
            continue

        start = sample_idx - window_half
        end = sample_idx + window_half
        if start < 0 or end > total_len:
            continue

        beat = sig[:, start:end]
        # Per-beat z-score normalization for amplitude invariance
        mean = beat.mean(axis=-1, keepdims=True)
        std = beat.std(axis=-1, keepdims=True) + 1e-8
        beat = (beat - mean) / std
        beats.append(beat.astype(np.float32))
        labels.append(label)

    return beats, labels


def prepare_dataset(max_beats_per_class=None):
    """Extract beats from MIT-BIH records and create stratified train/val/test splits."""
    records = get_record_list()
    if not records:
        raise FileNotFoundError(f"No MIT-BIH records found in {DATA_DIR}. Run download first.")

    all_beats = []
    all_labels = []
    record_counts = {}

    for rec_id in records:
        beats, labels = extract_beats_from_record(rec_id)
        all_beats.extend(beats)
        all_labels.extend(labels)
        record_counts[rec_id] = len(beats)

    X = np.stack(all_beats)  # (N, 2, 256)
    y = np.array(all_labels, dtype=np.int64)

    if max_beats_per_class is not None:
        rng = np.random.default_rng(42)
        keep_idx = []
        for cls in [0, 1]:
            cls_idx = np.where(y == cls)[0]
            if len(cls_idx) > max_beats_per_class:
                cls_idx = rng.choice(cls_idx, size=max_beats_per_class, replace=False)
            keep_idx.append(cls_idx)
        keep_idx = np.concatenate(keep_idx)
        rng.shuffle(keep_idx)
        X = X[keep_idx]
        y = y[keep_idx]

    # 70% train, 15% val, 15% test (stratified, zero overlap)
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=42
    )

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    np.save(os.path.join(PROCESSED_DIR, "X_train.npy"), X_train)
    np.save(os.path.join(PROCESSED_DIR, "y_train.npy"), y_train)
    np.save(os.path.join(PROCESSED_DIR, "X_val.npy"), X_val)
    np.save(os.path.join(PROCESSED_DIR, "y_val.npy"), y_val)
    np.save(os.path.join(PROCESSED_DIR, "X_test.npy"), X_test)
    np.save(os.path.join(PROCESSED_DIR, "y_test.npy"), y_test)

    summary = {
        "dataset": "MIT-BIH Arrhythmia Database (PhysioNet mitdb)",
        "sampling_rate_hz": 360,
        "window_samples": WINDOW_HALF * 2,
        "num_leads": 2,
        "num_records": len(records),
        "total_beats": int(len(y)),
        "normal_beats": int((y == 0).sum()),
        "abnormal_beats": int((y == 1).sum()),
        "train_samples": int(len(y_train)),
        "val_samples": int(len(y_val)),
        "test_samples": int(len(y_test)),
        "classes": {"0": "Normal (N)", "1": "Abnormal (Arrhythmia: S, V, F, Q)"},
    }
    with open(os.path.join(PROCESSED_DIR, "dataset_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("Dataset prepared:", json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    prepare_dataset()
