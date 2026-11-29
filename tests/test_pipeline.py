import os
import sys
import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models import CNNModel, LSTMModel, CNNLSTMModel, ResNet1DModel, FinalModel
from preprocessing.filters import preprocess_signal
from utils.gradcam import generate_gradcam_1d


def test_models_forward_and_gradcam():
    x = torch.randn(2, 2, 256)
    for cls in [CNNModel, LSTMModel, CNNLSTMModel, ResNet1DModel, FinalModel]:
        model = cls(num_leads=2, seq_len=256, num_classes=2)
        out = model(x)
        assert out.shape == (2, 2), f"{cls.__name__} output shape mismatch: {out.shape}"
        cam, pred, probs = generate_gradcam_1d(model, x[:1])
        assert cam.shape == (256,), f"Grad-CAM shape mismatch for {cls.__name__}: {cam.shape}"
        assert np.isclose(probs.sum(), 1.0, atol=1e-4)


def test_preprocessing():
    raw = np.random.randn(2, 256).astype(np.float32)
    proc = preprocess_signal(raw, fs=360)
    assert proc.shape == (2, 256)
    assert np.all(np.isfinite(proc))


if __name__ == "__main__":
    test_preprocessing()
    test_models_forward_and_gradcam()
    print("All pipeline unit tests passed!")
