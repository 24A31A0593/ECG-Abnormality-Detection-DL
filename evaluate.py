import argparse
import json
import os
import time
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
)

from models.cnn import CNNModel
from models.lstm import LSTMModel
from models.cnn_lstm import CNNLSTMModel
from models.resnet1d import ResNet1DModel
from models.final_model import FinalModel

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_MAP = {
    "cnn": CNNModel,
    "lstm": LSTMModel,
    "cnn_lstm": CNNLSTMModel,
    "resnet1d": ResNet1DModel,
    "final": FinalModel,
}

DISPLAY_NAMES = {
    "cnn": "1D-CNN",
    "lstm": "Bi-LSTM",
    "cnn_lstm": "CNN-LSTM",
    "resnet1d": "ResNet-1D",
    "final": "SE-ResNet + BiGRU (Final)",
}


def load_test_data(batch_size=128):
    base = os.path.join(os.path.dirname(__file__), "data", "processed")
    X_test = np.load(os.path.join(base, "X_test.npy"))
    y_test = np.load(os.path.join(base, "y_test.npy"))
    ds = TensorDataset(torch.tensor(X_test, dtype=torch.float32), torch.tensor(y_test, dtype=torch.long))
    return DataLoader(ds, batch_size=batch_size, shuffle=False), X_test.shape[1], X_test.shape[2]


def evaluate_model(model_name, batch_size=128):
    loader, num_leads, seq_len = load_test_data(batch_size=batch_size)
    model = MODEL_MAP[model_name](num_leads=num_leads, seq_len=seq_len, num_classes=2).to(DEVICE)

    ckpt_path = os.path.join("saved_models", f"{model_name}.pth")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
    model.eval()

    all_preds = []
    all_probs = []
    all_targets = []

    start_time = time.perf_counter()
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(DEVICE)
            logits = model(xb)
            probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_probs.extend(probs.tolist())
            all_preds.extend(preds.tolist())
            all_targets.extend(yb.numpy().tolist())
    pred_time_sec = time.perf_counter() - start_time

    y_true = np.array(all_targets)
    y_pred = np.array(all_preds)
    y_prob = np.array(all_probs)

    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    sensitivity = float(tp / (tp + fn + 1e-12))
    specificity = float(tn / (tn + fp + 1e-12))
    fpr, tpr, _ = roc_curve(y_true, y_prob)

    # Load training time if available
    train_log_path = os.path.join("results", f"{model_name}_metrics.json")
    training_time_sec = None
    best_val_acc = None
    history = {}
    if os.path.exists(train_log_path):
        with open(train_log_path, "r") as f:
            train_log = json.load(f)
            training_time_sec = train_log.get("training_time_sec")
            best_val_acc = train_log.get("best_val_accuracy")
            history = train_log.get("history", {})

    metrics = {
        "model_key": model_name,
        "model_name": DISPLAY_NAMES[model_name],
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "confusion_matrix": cm.tolist(),
        "training_time_sec": training_time_sec,
        "prediction_time_sec": float(pred_time_sec),
        "ms_per_sample": float((pred_time_sec / len(y_true)) * 1000.0),
        "best_val_accuracy": best_val_acc,
        "test_samples": int(len(y_true)),
        "roc_curve": {
            "fpr": [float(x) for x in fpr[::max(1, len(fpr) // 100)]],
            "tpr": [float(x) for x in tpr[::max(1, len(tpr) // 100)]],
        },
        "history": history,
    }

    os.makedirs("results", exist_ok=True)
    with open(os.path.join("results", f"{model_name}_eval.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print(
        f"[{DISPLAY_NAMES[model_name]}] Acc: {metrics['accuracy']*100:.2f}% | "
        f"F1: {metrics['f1_score']*100:.2f}% | AUC: {metrics['roc_auc']:.4f} | "
        f"Sens: {metrics['sensitivity']*100:.2f}% | Spec: {metrics['specificity']*100:.2f}%"
    )
    return metrics


def evaluate_all():
    all_results = []
    for name in MODEL_MAP:
        ckpt = os.path.join("saved_models", f"{name}.pth")
        if os.path.exists(ckpt):
            all_results.append(evaluate_model(name))

    if all_results:
        with open(os.path.join("results", "comparison_summary.json"), "w") as f:
            json.dump(all_results, f, indent=2)

        # Write markdown comparison report
        lines = [
            "# ECG Abnormality Detection — Model Comparison Report\n",
            "| Model | Accuracy | Precision | Recall | F1-Score | Sensitivity | Specificity | ROC-AUC | Train Time (s) | Pred Time (s) |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for r in all_results:
            t_train = f"{r['training_time_sec']:.1f}" if r["training_time_sec"] is not None else "N/A"
            lines.append(
                f"| {r['model_name']} | {r['accuracy']*100:.2f}% | {r['precision']*100:.2f}% | "
                f"{r['recall']*100:.2f}% | {r['f1_score']*100:.2f}% | {r['sensitivity']*100:.2f}% | "
                f"{r['specificity']*100:.2f}% | {r['roc_auc']:.4f} | {t_train} | {r['prediction_time_sec']:.3f} |"
            )
        with open(os.path.join("results", "comparison_report.md"), "w") as f:
            f.write("\n".join(lines) + "\n")
    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate trained ECG models")
    parser.add_argument("--model", type=str, default="all", choices=list(MODEL_MAP.keys()) + ["all"])
    args = parser.parse_args()
    if args.model == "all":
        evaluate_all()
    else:
        evaluate_model(args.model)
