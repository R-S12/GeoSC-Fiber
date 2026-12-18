"""Opt-in supervision near coarse pseudo-label boundaries."""

from __future__ import annotations

import math
from numbers import Real

import torch
from torch.nn import functional as F

from .training_utils import bce_dice_loss


_PATCH_DEFAULTS = {
    "name": "patch_boundary",
    "band_radius": 6,
    "boundary_weight": 0.25,
    "edge_weight": 1.0,
    "edge_sigma": 0.08,
    "gray_smoothing": 3,
}

_PARTITION_DEFAULTS = {
    "name": "partition_refine",
    "soft_weight": 0.5,
    "soft_confidence_min": 0.2,
}


def normalize_loss_config(options=None) -> dict:
    """Resolve an opt-in loss configuration and reject misspelled settings."""
    if options is None:
        return {"name": "bce_dice"}
    if not isinstance(options, dict):
        raise ValueError("Loss configuration must be a dictionary or None")
    name = options.get("name", "bce_dice")
    if name not in ("bce_dice", "patch_boundary", "partition_refine"):
        raise ValueError("Loss name must be bce_dice, patch_boundary or partition_refine")
    defaults = _PARTITION_DEFAULTS if name == "partition_refine" else _PATCH_DEFAULTS
    allowed = {"name", "use_valid_roi", "exclude_bottom_fraction"} if name == "bce_dice" else set(defaults)
    unknown = set(options) - allowed
    if unknown:
        raise ValueError(f"Unknown {name} loss settings: {', '.join(sorted(map(str, unknown)))}")
    if name == "bce_dice":
        use_roi = options.get("use_valid_roi", False)
        bottom = options.get("exclude_bottom_fraction", 0.0)
        if not isinstance(use_roi, bool) or isinstance(bottom, bool) or not isinstance(bottom, Real) or not 0 <= bottom < 1:
            raise ValueError("bce_dice expects a Boolean use_valid_roi and 0 <= exclude_bottom_fraction < 1")
        if bottom and not use_roi:
            raise ValueError("exclude_bottom_fraction requires bce_dice.use_valid_roi")
        return dict(name=name, use_valid_roi=True, exclude_bottom_fraction=float(bottom)) if use_roi else {"name": name}

    if name == "partition_refine":
        config = {**_PARTITION_DEFAULTS, **options}
        for key in ("soft_weight", "soft_confidence_min"):
            value = config[key]
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError(f"{key} must be a finite number")
            config[key] = float(value)
        if config["soft_weight"] < 0:
            raise ValueError("soft_weight must be nonnegative")
        if not 0 <= config["soft_confidence_min"] <= 1:
            raise ValueError("soft_confidence_min must be between 0 and 1")
        return config

    config = {**_PATCH_DEFAULTS, **options}
    radius = config["band_radius"]
    smoothing = config["gray_smoothing"]
    if isinstance(radius, bool) or not isinstance(radius, int) or radius < 0:
        raise ValueError("band_radius must be a nonnegative integer")
    if isinstance(smoothing, bool) or not isinstance(smoothing, int) or smoothing < 1 or smoothing % 2 == 0:
        raise ValueError("gray_smoothing must be a positive odd integer")
    for key in ("boundary_weight", "edge_weight", "edge_sigma"):
        value = config[key]
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            raise ValueError(f"{key} must be a finite number")
        config[key] = float(value)
    if not 0 <= config["boundary_weight"] <= 1:
        raise ValueError("boundary_weight must be between 0 and 1")
    if config["edge_weight"] < 0:
        raise ValueError("edge_weight must be nonnegative")
    if config["edge_sigma"] <= 0:
        raise ValueError("edge_sigma must be positive")
    return config


def _semantic_terms(logits, target, weights):
    # Float32 accumulation avoids half-precision overflow on full-size masks.
    dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
    probabilities = torch.sigmoid(logits).to(dtype)
    truth = target.to(dtype)
    weights = weights.to(dtype)
    dims = (1, 2, 3)
    per_pixel_bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none").to(dtype)
    bce = ((per_pixel_bce * weights).sum(dims) / weights.sum(dims).clamp_min(1)).mean()
    intersection = (probabilities * truth * weights).sum(dims)
    denominator = ((probabilities + truth) * weights).sum(dims)
    dice = (1 - (2 * intersection + 1) / (denominator + 1)).mean()
    return bce, dice


def _partition_tensor(value, name, logits, binary=False):
    """Validate frozen supervision without silently treating bad values as masks."""
    if not isinstance(value, torch.Tensor):
        raise ValueError(f"{name} must be a tensor")
    if value.ndim == 3:
        value = value.unsqueeze(1)
    if value.shape != logits.shape:
        raise ValueError(f"{name} must have Bx1xHxW or BxHxW shape matching logits")
    if value.device != logits.device:
        raise ValueError(f"{name} must be on the same device as logits")
    if value.is_complex() or not torch.isfinite(value).all():
        raise ValueError(f"{name} must contain finite real values")
    if binary:
        if not ((value == 0) | (value == 1)).all():
            raise ValueError(f"{name} must contain only zero/one values")
    elif not ((value >= 0) & (value <= 1)).all():
        raise ValueError(f"{name} must be between zero and one")
    # Labels are generated before training, never learned through the objective.
    return value.detach()


def _mean_present(values, counts):
    present = (counts > 0).to(values.dtype)
    return (values * present).sum() / present.sum().clamp_min(1)


def _partition_refine_loss(logits, coarse_target, valid, supervision, config):
    if not isinstance(supervision, dict):
        raise ValueError("partition_refine requires a supervision dictionary from image refinement")
    required = {"seed_target", "seed_mask", "soft_target", "soft_weight"}
    if not required.issubset(supervision):
        raise ValueError("partition_refine supervision requires seed_target, seed_mask, soft_target and soft_weight")
    if not logits.is_floating_point() or not torch.isfinite(logits).all():
        raise ValueError("partition_refine logits must contain finite floating-point values")
    seed_target = _partition_tensor(supervision["seed_target"], "seed_target", logits, binary=True)
    seed_mask = _partition_tensor(supervision["seed_mask"], "seed_mask", logits, binary=True).bool()
    soft_target = _partition_tensor(supervision["soft_target"], "soft_target", logits)
    confidence = _partition_tensor(supervision["soft_weight"], "supervision soft_weight", logits)
    validity = torch.ones_like(logits, dtype=torch.bool)
    if valid is not None:
        validity &= _partition_tensor(valid, "valid", logits, binary=True).bool()
    if "valid" in supervision:
        validity &= _partition_tensor(supervision["valid"], "supervision valid", logits, binary=True).bool()
    seeds = seed_mask & validity
    soft = (validity & ~seeds & (confidence > 0) &
            (confidence >= config["soft_confidence_min"]))
    dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
    stable_logits = logits.to(dtype)
    probabilities = torch.sigmoid(stable_logits)
    seed_truth = seed_target.to(dtype)
    seed_weights = seeds.to(dtype)
    dims = (1, 2, 3)
    seed_counts = seed_weights.sum(dims)
    seed_pixel_bce = F.binary_cross_entropy_with_logits(stable_logits, seed_truth, reduction="none")
    seed_bce_per_image = (seed_pixel_bce * seed_weights).sum(dims) / seed_counts.clamp_min(1)
    intersection = (probabilities * seed_truth * seed_weights).sum(dims)
    denominator = ((probabilities + seed_truth) * seed_weights).sum(dims)
    seed_dice_per_image = 1 - (2 * intersection + 1) / (denominator + 1)
    seed_bce = _mean_present(seed_bce_per_image, seed_counts)
    seed_dice = _mean_present(seed_dice_per_image, seed_counts)

    soft_weights = confidence.to(dtype) * soft.to(dtype)
    soft_counts = soft_weights.sum(dims)
    soft_pixel_bce = F.binary_cross_entropy_with_logits(stable_logits, soft_target.to(dtype), reduction="none")
    soft_bce_per_image = ((soft_pixel_bce * soft_weights).sum(dims) /
                          soft_counts.clamp_min(torch.finfo(dtype).eps))
    soft_bce = _mean_present(soft_bce_per_image, soft_counts)
    total = seed_bce + seed_dice + config["soft_weight"] * soft_bce

    valid_counts = validity.sum(dims)
    divisor = valid_counts.clamp_min(1).to(dtype)
    seed_fraction = _mean_present(seeds.sum(dims).to(dtype) / divisor, valid_counts)
    soft_fraction = _mean_present(soft.sum(dims).to(dtype) / divisor, valid_counts)
    ignored_fraction = _mean_present((validity & ~seeds & ~soft).sum(dims).to(dtype) / divisor, valid_counts)
    # The old coarse mask is diagnostic only. It never anchors corrected pixels.
    with torch.no_grad():
        reference_target = _partition_tensor(coarse_target, "coarse target", logits)
        reference_bce, reference_dice = _semantic_terms(stable_logits.detach(), reference_target.to(dtype), validity)
        reference = reference_bce + reference_dice
    return total, dict(seed_bce=seed_bce, seed_dice=seed_dice, soft_bce=soft_bce,
                       seed_fraction=seed_fraction, soft_fraction=soft_fraction,
                       ignored_fraction=ignored_fraction, reference_bce_dice=reference)


def _uncertain_band(target, valid, radius):
    foreground = target >= 0.5
    horizontal = ((foreground[..., 1:] != foreground[..., :-1]) &
                  valid[..., 1:] & valid[..., :-1])
    vertical = ((foreground[..., 1:, :] != foreground[..., :-1, :]) &
                valid[..., 1:, :] & valid[..., :-1, :])
    seeds = torch.zeros_like(valid)
    seeds[..., 1:] |= horizontal
    seeds[..., :-1] |= horizontal
    seeds[..., 1:, :] |= vertical
    seeds[..., :-1, :] |= vertical
    # Square Chebyshev-radius band around both endpoints of valid 4-neighbor
    # disagreements. Padding and invalid ROI pixels never create label edges.
    dilated = F.max_pool2d(seeds.float(), radius * 2 + 1, stride=1, padding=radius) > 0
    return dilated & valid


def _image_smoothness(logits, images, valid, band, config, mean, std):
    if images is None:
        if config["edge_weight"] > 0:
            raise ValueError("patch_boundary with a positive edge_weight requires normalized images")
        return logits.new_zeros(())
    if images.shape != (logits.shape[0], 3, *logits.shape[-2:]) or images.device != logits.device:
        raise ValueError("images must be Bx3xHxW on the same device as logits")
    if (len(mean) != 3 or len(std) != 3 or
            any(not math.isfinite(float(value)) for value in (*mean, *std)) or
            any(float(value) <= 0 for value in std)):
        raise ValueError("Image normalization requires three finite means and positive standard deviations")
    image_mean = images.new_tensor(mean, dtype=torch.float32).reshape(1, 3, 1, 1)
    image_std = images.new_tensor(std, dtype=torch.float32).reshape(1, 3, 1, 1)
    original = images.detach().float() * image_std + image_mean
    gray = (original * original.new_tensor((0.299, 0.587, 0.114)).reshape(1, 3, 1, 1)).sum(1, keepdim=True)
    smoothing = config["gray_smoothing"]
    if smoothing > 1:
        # Masked averaging prevents invalid ROI values from changing the guide
        # for valid pairs. For all-valid images this is ordinary local averaging.
        valid_float = valid.float()
        numerator = F.avg_pool2d(gray * valid_float, smoothing, stride=1, padding=smoothing // 2,
                                 count_include_pad=False)
        denominator = F.avg_pool2d(valid_float, smoothing, stride=1, padding=smoothing // 2,
                                   count_include_pad=False)
        gray = numerator / denominator.clamp_min(torch.finfo(gray.dtype).eps)

    probabilities = torch.sigmoid(logits).float()
    horizontal = valid[..., 1:] & valid[..., :-1] & (band[..., 1:] | band[..., :-1])
    vertical = valid[..., 1:, :] & valid[..., :-1, :] & (band[..., 1:, :] | band[..., :-1, :])
    gray_dx = gray[..., 1:] - gray[..., :-1]
    gray_dy = gray[..., 1:, :] - gray[..., :-1, :]
    sigma_squared = 2 * config["edge_sigma"] ** 2
    affinity_x = torch.exp(-gray_dx.square() / sigma_squared)
    affinity_y = torch.exp(-gray_dy.square() / sigma_squared)
    cost_x = (probabilities[..., 1:] - probabilities[..., :-1]).abs() * affinity_x * horizontal
    cost_y = (probabilities[..., 1:, :] - probabilities[..., :-1, :]).abs() * affinity_y * vertical
    total = cost_x.flatten(1).sum(1) + cost_y.flatten(1).sum(1)
    pairs = horizontal.flatten(1).sum(1) + vertical.flatten(1).sum(1)
    return (total / pairs.clamp_min(1)).mean()


def segmentation_loss(logits, target, images=None, valid=None, options=None,
                      mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), supervision=None):
    """Return total loss and scalar tensor diagnostics for binary segmentation.

    The baseline preserves the existing all-valid BCE+Dice calculation exactly.
    Patch-boundary mode reduces semantic weights in a dilated label-edge band
    and adds an image-guided smoothness penalty only for valid pairs touching it.
    Partition-refine mode uses BCE+Dice on reliable seed pixels and an independently
    normalized, confidence-weighted soft BCE on the remaining eligible pixels.
    """
    config = normalize_loss_config(options)
    if logits.ndim != 4 or logits.shape[1] != 1 or logits.shape != target.shape:
        raise ValueError("logits and target must have identical Bx1xHxW shapes")
    if logits.device != target.device:
        raise ValueError("logits and target must be on the same device")
    if config["name"] == "partition_refine":
        return _partition_refine_loss(logits, target, valid, supervision, config)
    if valid is None:
        validity = torch.ones_like(target, dtype=torch.bool)
        all_valid = True
    else:
        if valid.ndim == 3:
            valid = valid.unsqueeze(1)
        if valid.shape != target.shape:
            raise ValueError("valid must have Bx1xHxW or BxHxW shape matching target")
        validity = valid.to(device=logits.device, dtype=torch.bool)
        all_valid = bool(validity.all())
    if all_valid:
        probabilities = torch.sigmoid(logits)
        dims = (1, 2, 3)
        dice = ((2 * (probabilities * target).sum(dims) + 1) /
                (probabilities.sum(dims) + target.sum(dims) + 1))
        reference_bce = F.binary_cross_entropy_with_logits(logits, target)
        reference_dice = (1 - dice).mean()
        reference = bce_dice_loss(logits, target)
    else:
        reference_bce, reference_dice = _semantic_terms(logits, target, validity)
        reference = reference_bce + reference_dice
    zero = logits.new_zeros(())
    if config["name"] == "bce_dice":
        return reference, dict(semantic_bce=reference_bce, semantic_dice=reference_dice,
                               image_smooth=zero, boundary_fraction=zero, reference_bce_dice=reference)

    band = _uncertain_band(target, validity, config["band_radius"])
    weights = validity.float() * torch.where(band, config["boundary_weight"], 1.0)
    semantic_bce, semantic_dice = _semantic_terms(logits, target, weights)
    smoothness = _image_smoothness(logits, images, validity, band, config, mean, std)
    boundary_fraction = (band.flatten(1).sum(1) / validity.flatten(1).sum(1).clamp_min(1)).mean()
    total = semantic_bce + semantic_dice + config["edge_weight"] * smoothness
    return total, dict(semantic_bce=semantic_bce, semantic_dice=semantic_dice,
                       image_smooth=smoothness, boundary_fraction=boundary_fraction,
                       reference_bce_dice=reference)
