import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score


def macro_auc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Competition metric: mean AUC across the 12 labels. Labels with only
    one class present (common in small batches/folds) are skipped."""
    aucs = []
    for i in range(y_true.shape[1]):
        if len(np.unique(y_true[:, i])) < 2:
            continue
        aucs.append(roc_auc_score(y_true[:, i], y_pred[:, i]))
    return float(np.mean(aucs)) if aucs else float("nan")


def masked_bce_loss(logits, targets, mask):
    """BCE that ignores entries where mask == 0 - needed because weak
    labels from report_labeler.py leave most (study, label) pairs unknown
    rather than guessing, and those must not be punished as negatives."""
    per_element = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    denom = mask.sum().clamp(min=1.0)
    return (per_element * mask).sum() / denom


def augment_volumes(x):
    """Light intensity + translation jitter on (B, 1, N, H, W) or
    (B, P, 1, N, H, W) batches in [0, 1]. No flips: mirroring swaps
    anterior/posterior (or medial/lateral) anatomy. All-zero volumes
    (missing planes) stay zero."""
    b = x.size(0)
    stat_shape = (b,) + (1,) * (x.dim() - 1)
    blank = x.amax(dim=(-4, -3, -2, -1), keepdim=True) == 0
    scale = 1 + 0.15 * torch.randn(stat_shape, device=x.device)
    shift = 0.05 * torch.randn(stat_shape, device=x.device)
    x = (x * scale + shift).clamp(0, 1)
    dy, dx = np.random.randint(-8, 9, size=2)
    x = torch.roll(x, shifts=(int(dy), int(dx)), dims=(-2, -1))
    return x.masked_fill(blank, 0)


def random_affine(x, max_rot_deg=10.0, scale=(0.9, 1.1), max_shift=0.12):
    """One random rotation/zoom/shift per sample, applied identically to every
    slice and channel of that sample (so the stack stays geometrically
    consistent). x is (B, C, N, H, W); max_shift is in normalized [-1, 1] units."""
    b = x.size(0)
    shape = x.shape
    flat = x.reshape(b, -1, shape[-2], shape[-1])
    ang = (torch.rand(b, device=x.device) * 2 - 1) * max_rot_deg * math.pi / 180
    zoom = torch.empty(b, device=x.device).uniform_(*scale)
    tx = (torch.rand(b, device=x.device) * 2 - 1) * max_shift
    ty = (torch.rand(b, device=x.device) * 2 - 1) * max_shift
    cos, sin = ang.cos() / zoom, ang.sin() / zoom
    theta = torch.stack([torch.stack([cos, -sin, tx], dim=1), torch.stack([sin, cos, ty], dim=1)], dim=1)
    grid = F.affine_grid(theta, flat.shape, align_corners=False)
    out = F.grid_sample(flat, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return out.reshape(shape)


def train_one_epoch(model, loader, optimizer, device, scaler=None, scheduler=None, augment=True,
                    strong_aug=False, ema=None):
    model.train()
    use_amp = scaler is not None and device.type == "cuda"
    total_loss = 0.0
    for volumes, targets, mask in loader:
        volumes, targets, mask = volumes.to(device), targets.to(device), mask.to(device)
        if augment:
            volumes = augment_volumes(volumes)
            if strong_aug:
                volumes = random_affine(volumes)
        optimizer.zero_grad()
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(volumes)
        loss = masked_bce_loss(logits.float(), targets, mask)
        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        if scheduler is not None:
            scheduler.step()
        if ema is not None:
            ema.update_parameters(model)
        total_loss += loss.item() * volumes.size(0)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, device):
    """Assumes the loader's labels are fully known (mask all 1s) - true for
    a validation split built only from ground-truth studies."""
    model.eval()
    use_amp = device.type == "cuda"
    all_targets, all_preds = [], []
    for volumes, targets, _mask in loader:
        volumes = volumes.to(device)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(volumes)
        preds = torch.sigmoid(logits.float()).cpu().numpy()
        all_preds.append(preds)
        all_targets.append(targets.numpy())
    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_targets)
    return macro_auc(y_true, y_pred), y_true, y_pred


def per_label_auc(y_true, y_pred, label_names):
    out = {}
    for i, name in enumerate(label_names):
        out[name] = roc_auc_score(y_true[:, i], y_pred[:, i]) if len(np.unique(y_true[:, i])) > 1 else float("nan")
    return out
