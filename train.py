import argparse
import json
import os
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import f1_score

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


def load_split(split="train"):
    base = os.path.join(os.path.dirname(__file__), "data", "processed")
    X = np.load(os.path.join(base, f"X_{split}.npy"))
    y = np.load(os.path.join(base, f"y_{split}.npy"))
    return TensorDataset(torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long)), y


def train_model(model, train_loader, val_loader, class_weights, epochs, lr, model_name):
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(DEVICE))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_f1 = -1.0
    best_val_acc = 0.0
    history = {"train_loss": [], "val_loss": [], "val_acc": [], "val_f1": []}

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(xb)
            loss = criterion(outputs, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            epoch_loss += loss.item() * xb.size(0)
        scheduler.step()
        avg_loss = epoch_loss / len(train_loader.dataset)

        # Validation
        model.eval()
        val_loss = 0.0
        all_preds = []
        all_targets = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                outputs = model(xb)
                loss = criterion(outputs, yb)
                val_loss += loss.item() * xb.size(0)
                preds = torch.argmax(outputs, dim=1)
                all_preds.extend(preds.cpu().numpy().tolist())
                all_targets.extend(yb.cpu().numpy().tolist())

        avg_val_loss = val_loss / len(val_loader.dataset)
        y_true = np.array(all_targets)
        y_pred = np.array(all_preds)
        val_acc = float((y_true == y_pred).mean())
        val_f1 = float(f1_score(y_true, y_pred, zero_division=0))

        history["train_loss"].append(float(avg_loss))
        history["val_loss"].append(float(avg_val_loss))
        history["val_acc"].append(val_acc)
        history["val_f1"].append(val_f1)

        print(
            f"[{model_name}] Epoch {epoch:02d}/{epochs} | "
            f"Train Loss: {avg_loss:.4f} | Val Loss: {avg_val_loss:.4f} | "
            f"Val Acc: {val_acc*100:.2f}% | Val F1: {val_f1*100:.2f}%"
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_val_acc = val_acc
            torch.save(model.state_dict(), os.path.join("saved_models", f"{model_name}.pth"))

    return history, best_val_acc, best_val_f1


def main():
    parser = argparse.ArgumentParser(description="Train ECG Abnormality Detection model")
    parser.add_argument("--model", type=str, required=True, choices=MODEL_MAP.keys())
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    os.makedirs("saved_models", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    train_dataset, y_train = load_split("train")
    val_dataset, _ = load_split("val")

    # Compute inverse-frequency class weights for balanced optimization
    counts = np.bincount(y_train, minlength=2).astype(np.float32)
    weights = counts.sum() / (2.0 * np.maximum(counts, 1.0))
    class_weights = torch.tensor(weights, dtype=torch.float32)

    num_leads = train_dataset.tensors[0].shape[1]
    seq_len = train_dataset.tensors[0].shape[2]

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    model = MODEL_MAP[args.model](num_leads=num_leads, seq_len=seq_len, num_classes=2).to(DEVICE)

    start = time.perf_counter()
    history, best_val_acc, best_val_f1 = train_model(
        model, train_loader, val_loader, class_weights, args.epochs, args.lr, args.model
    )
    duration = time.perf_counter() - start

    log = {
        "model": args.model,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "best_val_accuracy": best_val_acc,
        "best_val_f1": best_val_f1,
        "training_time_sec": float(duration),
        "history": history,
    }
    with open(os.path.join("results", f"{args.model}_metrics.json"), "w") as f:
        json.dump(log, f, indent=2)
    print(f"Training complete for {args.model} in {duration:.1f}s. Best Val Acc: {best_val_acc*100:.2f}%")


if __name__ == "__main__":
    main()
