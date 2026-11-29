import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _find_last_conv1d(model: nn.Module):
    last_conv = None
    for module in model.modules():
        if isinstance(module, nn.Conv1d):
            last_conv = module
    return last_conv


def generate_gradcam_1d(model: nn.Module, signal_tensor: torch.Tensor, target_class: int = None):
    """Compute 1D Grad-CAM importance map aligned to input signal length.

    Parameters
    ----------
    model : nn.Module
        Trained PyTorch ECG model.
    signal_tensor : torch.Tensor
        Input tensor of shape (1, num_leads, seq_len).
    target_class : int, optional
        Class index to explain. Defaults to predicted class.

    Returns
    -------
    cam : np.ndarray
        Normalized 1D importance scores in [0, 1] of shape (seq_len,).
    pred_class : int
        Predicted class index.
    probs : np.ndarray
        Softmax probabilities across classes.
    """
    target_layer = _find_last_conv1d(model)
    seq_len = signal_tensor.shape[-1]

    if target_layer is None:
        # Fallback for recurrent-only models (e.g. LSTM): input gradient saliency
        inp = signal_tensor.clone().detach().requires_grad_(True)
        model.eval()
        out = model(inp)
        probs = F.softmax(out, dim=1).detach().cpu().numpy()[0]
        pred_class = int(np.argmax(probs))
        cls_idx = pred_class if target_class is None else target_class
        model.zero_grad()
        out[0, cls_idx].backward()
        sal = inp.grad.abs().mean(dim=1).squeeze(0).detach().cpu().numpy()
        sal = (sal - sal.min()) / (sal.max() - sal.min() + 1e-8)
        return sal, pred_class, probs

    activations = []
    gradients = []

    def fwd_hook(_, __, output):
        activations.append(output.detach())

    def bwd_hook(_, __, grad_output):
        gradients.append(grad_output[0].detach())

    h_fwd = target_layer.register_forward_hook(fwd_hook)
    h_bwd = target_layer.register_full_backward_hook(bwd_hook)

    try:
        model.eval()
        out = model(signal_tensor)
        probs = F.softmax(out, dim=1).detach().cpu().numpy()[0]
        pred_class = int(np.argmax(probs))
        cls_idx = pred_class if target_class is None else target_class

        model.zero_grad()
        out[0, cls_idx].backward()

        act = activations[0]  # (1, C, T')
        grad = gradients[0]   # (1, C, T')
        weights = grad.mean(dim=-1, keepdim=True)  # (1, C, 1)
        cam = F.relu((weights * act).sum(dim=1, keepdim=True))  # (1, 1, T')
        cam = F.interpolate(cam, size=seq_len, mode="linear", align_corners=False)
        cam_np = cam.squeeze().cpu().numpy()
        cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min() + 1e-8)
        return cam_np, pred_class, probs
    finally:
        h_fwd.remove()
        h_bwd.remove()
