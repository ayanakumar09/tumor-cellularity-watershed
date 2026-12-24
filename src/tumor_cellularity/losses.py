"""Focal + Dice for the two segmentation heads, MSE for the distance and density heads."""
import torch
import torch.nn.functional as F

LAMBDAS = (1.0, 1.0, 0.4, 0.2)      # tumor, all nuclei, distance, density


def focal_loss(logits, target, alpha=0.75, gamma=2.0):
    p = torch.sigmoid(logits)
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    pt = torch.where(target > 0.5, p, 1 - p)
    at = torch.where(target > 0.5, torch.full_like(p, alpha), torch.full_like(p, 1 - alpha))
    return (at * (1 - pt) ** gamma * bce).mean()


def dice_loss(logits, target, eps=1.0):
    p = torch.sigmoid(logits).flatten(1); t = target.flatten(1)
    return (1 - (2 * (p * t).sum(1) + eps) / (p.sum(1) + t.sum(1) + eps)).mean()


def total_loss(out, tum, cell, marker, dens):
    lt = focal_loss(out[0], tum) + dice_loss(out[0], tum)
    lc = focal_loss(out[1], cell) + dice_loss(out[1], cell)
    m = cell > 0.5                                         # marker MSE only on nuclei pixels
    pm = torch.sigmoid(out[2])
    lm = ((pm - marker) ** 2)[m].mean() if m.any() else pm.mean() * 0
    ld = F.mse_loss(torch.sigmoid(out[3]), dens)
    return LAMBDAS[0] * lt + LAMBDAS[1] * lc + LAMBDAS[2] * lm + LAMBDAS[3] * ld
