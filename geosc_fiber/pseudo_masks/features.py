"""Frozen DINOv2 features and shared image preprocessing."""
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
from PIL import Image

from ..shared import sha
from .partition import normalize_rows


def apply_roi(image, row):
    """Zero invalid original-image pixels; return a copied RGB PIL image."""
    if not row.get('roi_path'): return image
    with Image.open(row['roi_path']) as handle:
        roi=np.asarray(handle.convert('L'))>0
    if roi.shape!=(image.height,image.width): raise ValueError('ROI dimensions differ from original image')
    pixels=np.asarray(image.convert('RGB')).copy(); pixels[~roi]=0
    return Image.fromarray(pixels)


class OfflineDINOv2:
    """Frozen official ViT-S/14 loaded from an existing local hub checkout/weights."""

    def __init__(self, repo: str | Path, weights: str | Path, device: str = "cuda"):
        self.repo, self.weights = Path(repo).resolve(), Path(weights).resolve()
        if not (self.repo / "hubconf.py").is_file() or not self.weights.is_file():
            raise FileNotFoundError("Supply an existing DINOv2 repo/hubconf.py and local ViT-S/14 weights")
        import torch
        self.torch = torch
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable; choose --device cpu")
        self.device = torch.device(device)

        def blocked(*args, **kwargs):
            raise RuntimeError("Network access is disabled: use a complete local DINOv2 checkout and weights")

        with patch("torch.hub.download_url_to_file", blocked), patch("torch.hub.load_state_dict_from_url", blocked), \
                patch("urllib.request.urlopen", blocked), patch("socket.create_connection", blocked), \
                patch("socket.socket.connect", blocked):
            self.model = torch.hub.load(str(self.repo), "dinov2_vits14", source="local", pretrained=False)
            state = torch.load(str(self.weights), map_location="cpu", weights_only=True)
        for container in ("state_dict", "model", "teacher"):
            if isinstance(state, dict) and container in state and isinstance(state[container], dict):
                state = state[container]
                break
        if not isinstance(state, dict):
            raise ValueError("Expected a tensor state dictionary for official dinov2_vits14")
        clean = {}
        for key, value in state.items():
            for prefix in ("module.", "backbone."):
                if key.startswith(prefix):
                    key = key[len(prefix):]
            clean[key] = value
        self.model.load_state_dict(clean, strict=True)
        patch_size = self.model.patch_embed.patch_size
        if isinstance(patch_size, int):
            patch_size = (patch_size, patch_size)
        if tuple(patch_size) != (14, 14) or self.model.embed_dim != 384:
            raise ValueError("Only DINOv2 ViT-S/14 (384 dimensions, patch14, no registers) is supported")
        self.model.to(self.device).eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.weights_sha256 = sha(self.weights)

    def synchronize(self):
        if self.device.type == "cuda":
            self.torch.cuda.synchronize(self.device)

    def extract(self, image: Image.Image, long_edge: int = 448):
        if long_edge < 14 or long_edge % 14:
            raise ValueError("--long-edge must be a positive multiple of 14")
        w, h = image.size
        factor = long_edge / max(w, h)
        # Round both dimensions to patch multiples, documenting any small distortion.
        rh = max(14, round(h * factor / 14) * 14)
        rw = max(14, round(w * factor / 14) * 14)
        resized = image.convert("RGB").resize((rw, rh), Image.Resampling.BICUBIC)
        array = np.asarray(resized, dtype=np.float32) / 255
        array = (array - np.array([.485, .456, .406], np.float32)) / np.array([.229, .224, .225], np.float32)
        tensor = self.torch.from_numpy(array.transpose(2, 0, 1).copy()).unsqueeze(0).to(self.device)
        self.synchronize()
        start = time.perf_counter()
        with self.torch.inference_mode():
            output = self.model.forward_features(tensor)["x_norm_patchtokens"]
        self.synchronize()
        elapsed = time.perf_counter() - start
        features = normalize_rows(output[0].float().cpu().numpy())
        grid = (rh // 14, rw // 14)
        gray = np.asarray(resized.convert("L"), dtype=np.float32).reshape(grid[0], 14, grid[1], 14).mean(axis=(1, 3)) / 255
        return features, grid, gray, elapsed
