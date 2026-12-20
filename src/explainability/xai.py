"""1D Grad-CAM, Integrated Gradients, Saliency, Lead Occlusion & Stability Evaluation.

Important scientific note: Attribution maps indicate model sensitivity, NOT proof
that the model relies on true pathophysiological causation. Always assess stability
and check for shortcut learning.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils import STANDARD_LEADS


def _prepare_tensor(x: np.ndarray, device: torch.device) -> torch.Tensor:
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    return torch.from_numpy(arr.copy()).to(device)


def compute_gradcam_1d(
    model: nn.Module,
    x: np.ndarray,
    target_class: int,
    device: Optional[torch.device] = None,
) -> np.ndarray:
    """Compute normalized 1D Grad-CAM temporal attribution map of shape (T,)."""
    dev = device or next(model.parameters()).device
    model.eval()
    target_layer = model.get_gradcam_target_layer()

    activations: List[torch.Tensor] = []
    gradients: List[torch.Tensor] = []

    def fwd_hook(_m, _inp, out):
        activations.append(out.detach())

    def bwd_hook(_m, _gin, gout):
        gradients.append(gout[0].detach())

    h1 = target_layer.register_forward_hook(fwd_hook)
    h2 = target_layer.register_full_backward_hook(bwd_hook)
    try:
        xt = _prepare_tensor(x, dev).requires_grad_(True)
        model.zero_grad(set_to_none=True)
        logits = model(xt)
        score = logits[0, target_class]
        score.backward()

        act = activations[0]  # (1, C, L)
        grad = gradients[0]   # (1, C, L)
        weights = grad.mean(dim=-1, keepdim=True)  # (1, C, 1)
        cam = torch.relu((weights * act).sum(dim=1, keepdim=True))  # (1, 1, L)
        cam = F.interpolate(cam, size=xt.shape[-1], mode="linear", align_corners=False)
        cam_np = cam.squeeze().cpu().numpy()
        mx = float(cam_np.max())
        if mx > 1e-8:
            cam_np = cam_np / mx
        return cam_np.astype(np.float32)
    finally:
        h1.remove()
        h2.remove()


def compute_integrated_gradients(
    model: nn.Module,
    x: np.ndarray,
    target_class: int,
    steps: int = 24,
    baseline: Optional[np.ndarray] = None,
    device: Optional[torch.device] = None,
) -> np.ndarray:
    """Compute Integrated Gradients attribution map of shape (12, T)."""
    dev = device or next(model.parameters()).device
    model.eval()
    xt = _prepare_tensor(x, dev)
    if baseline is None:
        base = torch.zeros_like(xt)
    else:
        base = _prepare_tensor(baseline, dev)

    alphas = torch.linspace(0.0, 1.0, steps + 1, device=dev)
    total_grad = torch.zeros_like(xt)
    diff = xt - base

    for alpha in alphas:
        inp = (base + alpha * diff).detach().requires_grad_(True)
        model.zero_grad(set_to_none=True)
        logits = model(inp)
        logits[0, target_class].backward()
        if inp.grad is not None:
            total_grad += inp.grad.detach()

    avg_grad = total_grad / float(len(alphas))
    ig = (diff * avg_grad).squeeze(0).cpu().numpy()
    return ig.astype(np.float32)


def compute_saliency(
    model: nn.Module,
    x: np.ndarray,
    target_class: int,
    device: Optional[torch.device] = None,
) -> np.ndarray:
    """Compute Input x Gradient absolute saliency map of shape (12, T)."""
    dev = device or next(model.parameters()).device
    model.eval()
    xt = _prepare_tensor(x, dev).requires_grad_(True)
    model.zero_grad(set_to_none=True)
    logits = model(xt)
    logits[0, target_class].backward()
    grad = xt.grad.detach()
    sal = (xt.detach() * grad).abs().squeeze(0).cpu().numpy()
    return sal.astype(np.float32)


def compute_lead_occlusion_importance(
    model: nn.Module,
    x: np.ndarray,
    target_class: int,
    device: Optional[torch.device] = None,
) -> Dict[str, float]:
    """SHAP-inspired single-lead occlusion delta in predicted probability (all 12 leads)."""
    dev = device or next(model.parameters()).device
    model.eval()
    arr = np.asarray(x, dtype=np.float32)
    n_leads = arr.shape[0]
    with torch.no_grad():
        base_prob = float(torch.sigmoid(model(_prepare_tensor(arr, dev)))[0, target_class].item())
        occluded = np.repeat(arr[None, :, :], n_leads, axis=0)
        for i in range(n_leads):
            occluded[i, i, :] = 0.0
        occ_probs = torch.sigmoid(model(torch.from_numpy(occluded).to(dev)))[:, target_class].cpu().numpy()

    deltas = base_prob - occ_probs  # positive = removing lead lowered class confidence
    abs_sum = float(np.sum(np.abs(deltas))) + 1e-8
    out: Dict[str, float] = {}
    for i in range(n_leads):
        name = STANDARD_LEADS[i] if i < len(STANDARD_LEADS) else f"L{i+1}"
        out[name] = round(float(deltas[i]), 5)
    # Also attach normalized relative scores via caller if desired
    return out


def compute_explanation_bundle(
    model: nn.Module,
    x: np.ndarray,
    target_class: int,
    class_name: str,
    fs: float = 100.0,
    ig_steps: int = 20,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Compute unified multi-method explainability payload for visualization & API."""
    gradcam = compute_gradcam_1d(model, x, target_class, device=device)
    ig = compute_integrated_gradients(model, x, target_class, steps=ig_steps, device=device)
    sal = compute_saliency(model, x, target_class, device=device)
    lead_occ = compute_lead_occlusion_importance(model, x, target_class, device=device)

    ig_abs = np.abs(ig)
    ig_lead_raw = ig_abs.mean(axis=1)
    ig_lead_norm = ig_lead_raw / (float(ig_lead_raw.sum()) + 1e-8)

    # Combined temporal importance (average of normalized Grad-CAM & IG magnitude)
    ig_temp = ig_abs.mean(axis=0)
    if float(ig_temp.max()) > 1e-8:
        ig_temp = ig_temp / float(ig_temp.max())
    sal_temp = sal.mean(axis=0)
    if float(sal_temp.max()) > 1e-8:
        sal_temp = sal_temp / float(sal_temp.max())

    combined_temp = 0.5 * gradcam + 0.5 * ig_temp

    # Top salient temporal regions (1-second segments)
    n_samples = x.shape[1]
    win = max(1, int(fs * 0.5))  # 0.5s windows
    windows = []
    for start in range(0, n_samples, win):
        end = min(n_samples, start + win)
        windows.append({
            "start_sec": round(start / fs, 2),
            "end_sec": round(end / fs, 2),
            "importance": round(float(combined_temp[start:end].mean()), 4),
        })
    top_windows = sorted(windows, key=lambda d: -d["importance"])[:5]

    # Per-lead attribution heatmap (downsampled to 200 points for compact API transport)
    step = max(1, n_samples // 200)
    per_lead_ig = {}
    lead_ig_importance = {}
    for i in range(x.shape[0]):
        name = STANDARD_LEADS[i] if i < len(STANDARD_LEADS) else f"L{i+1}"
        lead_max = float(ig_abs[i].max()) + 1e-8
        per_lead_ig[name] = [round(float(v), 4) for v in (ig_abs[i] / lead_max)[::step]]
        lead_ig_importance[name] = round(float(ig_lead_norm[i]), 4)

    return {
        "target_class": class_name,
        "target_class_index": int(target_class),
        "methods": ["gradcam_1d", "integrated_gradients", "input_x_gradient_saliency", "lead_occlusion"],
        "gradcam_1d": [round(float(v), 4) for v in gradcam],
        "ig_temporal": [round(float(v), 4) for v in ig_temp],
        "saliency_temporal": [round(float(v), 4) for v in sal_temp],
        "combined_temporal": [round(float(v), 4) for v in combined_temp],
        "lead_ig_importance": lead_ig_importance,
        "lead_occlusion_delta_prob": lead_occ,
        "per_lead_ig_heatmap": per_lead_ig,
        "heatmap_stride": step,
        "top_temporal_windows": top_windows,
        "note": (
            "Attribution maps show input sensitivity of the trained model for the selected ECG "
            "diagnostic label. They are NOT causal clinical proof and should be reviewed alongside "
            "raw 12-lead waveforms."
        ),
    }


def evaluate_explanation_stability(
    model: nn.Module,
    signals: np.ndarray,
    class_indices: np.ndarray,
    noise_std: float = 0.03,
    n_samples: int = 16,
    device: Optional[torch.device] = None,
) -> Dict[str, float]:
    """Measure Pearson/cosine stability of Grad-CAM & IG maps under tiny sensor noise."""
    from scipy.stats import spearmanr

    dev = device or next(model.parameters()).device
    n = min(n_samples, len(signals))
    rng = np.random.default_rng(42)
    gc_corrs: List[float] = []
    sal_corrs: List[float] = []

    for i in range(n):
        x = signals[i]
        cls = int(class_indices[i])
        x_pert = x + rng.normal(0.0, noise_std, size=x.shape).astype(np.float32)

        gc1 = compute_gradcam_1d(model, x, cls, device=dev)
        gc2 = compute_gradcam_1d(model, x_pert, cls, device=dev)
        if np.std(gc1) > 1e-7 and np.std(gc2) > 1e-7:
            c = float(spearmanr(gc1, gc2).statistic)
            if np.isfinite(c):
                gc_corrs.append(c)

        s1 = compute_saliency(model, x, cls, device=dev).mean(axis=0)
        s2 = compute_saliency(model, x_pert, cls, device=dev).mean(axis=0)
        if np.std(s1) > 1e-7 and np.std(s2) > 1e-7:
            c2 = float(spearmanr(s1, s2).statistic)
            if np.isfinite(c2):
                sal_corrs.append(c2)

    return {
        "n_evaluated": n,
        "noise_std": noise_std,
        "gradcam_spearman_mean": round(float(np.mean(gc_corrs)), 4) if gc_corrs else 0.0,
        "gradcam_spearman_std": round(float(np.std(gc_corrs)), 4) if gc_corrs else 0.0,
        "saliency_spearman_mean": round(float(np.mean(sal_corrs)), 4) if sal_corrs else 0.0,
        "saliency_spearman_std": round(float(np.std(sal_corrs)), 4) if sal_corrs else 0.0,
    }
