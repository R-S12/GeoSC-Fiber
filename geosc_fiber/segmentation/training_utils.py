"""Shared seed, device, and training-loss primitives."""
import os
import random

import numpy as np


def bce_dice_loss(logits, target):
    """BCE on logits + per-image soft Dice with smoothing 1, equal weights."""
    import torch
    from torch.nn import functional as F
    probabilities = torch.sigmoid(logits)
    dims = tuple(range(1, probabilities.ndim))
    dice = (2 * (probabilities * target).sum(dims) + 1) / (probabilities.sum(dims) + target.sum(dims) + 1)
    return F.binary_cross_entropy_with_logits(logits, target) + (1 - dice).mean()


def seed_everything(seed: int):
    # Set before CUDA BLAS initialization; do not silently change deterministic policy.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def synchronize(torch, device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
