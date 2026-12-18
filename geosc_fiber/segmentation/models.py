"""Segmentation learners used by the GeoSC-Fiber experiments.

The U-Net+DecoderFPN architecture follows the source supplied by the user:
four encoder stages, a 16b bridge, transposed-convolution upsampling, and
four decoder projections concatenated before two 3x3 convolutions. ASPP,
CBAM and attention-gate variants are explicit experimental additions.

SegFormer and Mask2Former are the actual Hugging Face implementations, not
convolutional substitutes. Their weights/configurations are local-only.
Mask2Former here uses a differentiable two-class semantic aggregation and
the experiment runner's BCE+Dice objective. This is an *adapted semantic
training protocol*, not its original Hungarian/query-matching objective.

Every forward returns Bx1xHxW logits. Input tensors must already be normalized
using model.input_mean/model.input_std (the supplied source uses ImageNet
normalization). There is no download or dataset access in this module.

Primary implementation references checked 2026-11-05:
https://huggingface.co/docs/transformers/model_doc/segformer
https://huggingface.co/docs/transformers/model_doc/mask2former
https://github.com/huggingface/transformers/blob/main/src/transformers/models/mask2former/image_processing_mask2former.py
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

UNET_VARIANTS = ("unet", "decoderfpn", "aspp", "cbam", "attention_gate")
NAMES = (*UNET_VARIANTS, "segformer", "mask2former")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class DecoderFPNFusion(nn.Module):
    def __init__(self, in_channels_list, out_channels):
        super().__init__()
        self.laterals = nn.ModuleList([
            nn.Sequential(nn.Conv2d(ch, out_channels, 1, bias=False),
                          nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True))
            for ch in in_channels_list
        ])
        self.fuse = nn.Sequential(
            nn.Conv2d(out_channels * len(in_channels_list), out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
        )

    def forward(self, features):
        if len(features) != len(self.laterals):
            raise ValueError("FPN needs exactly the configured decoder feature stages")
        target_size = features[-1].shape[-2:]
        projected = []
        for feature, lateral in zip(features, self.laterals):
            feature = lateral(feature)
            if feature.shape[-2:] != target_size:
                feature = F.interpolate(feature, size=target_size, mode="bilinear", align_corners=False)
            projected.append(feature)
        return self.fuse(torch.cat(projected, dim=1))


class ASPP(nn.Module):
    """Explicit bottleneck ASPP addition, rates (6,12,18), plus image pooling.

    The 1x1 pooled branch intentionally has no BatchNorm: its spatial size is
    1x1, so BatchNorm would fail during training with batch_size=1.
    """
    def __init__(self, channels, rates=(6, 12, 18)):
        super().__init__()
        inner = max(4, channels // 4)
        self.branches = nn.ModuleList([
            nn.Sequential(nn.Conv2d(channels, inner, 1, bias=False),
                          nn.BatchNorm2d(inner), nn.ReLU(inplace=True))
        ] + [nn.Sequential(nn.Conv2d(channels, inner, 3, padding=rate, dilation=rate, bias=False),
                           nn.BatchNorm2d(inner), nn.ReLU(inplace=True)) for rate in rates])
        self.image_pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, inner, 1), nn.ReLU(inplace=True))
        self.project = nn.Sequential(nn.Conv2d(inner * (len(rates) + 2), channels, 1, bias=False),
                                     nn.BatchNorm2d(channels), nn.ReLU(inplace=True))

    def forward(self, x):
        pooled = F.interpolate(self.image_pool(x), size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.project(torch.cat([branch(x) for branch in self.branches] + [pooled], dim=1))


class CBAM(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.channel_mlp = nn.Sequential(nn.Conv2d(channels, hidden, 1), nn.ReLU(inplace=True),
                                         nn.Conv2d(hidden, channels, 1))
        self.spatial = nn.Conv2d(2, 1, 7, padding=3, bias=False)

    def forward(self, x):
        average = F.adaptive_avg_pool2d(x, 1)
        maximum = F.adaptive_max_pool2d(x, 1)
        x = x * torch.sigmoid(self.channel_mlp(average) + self.channel_mlp(maximum))
        spatial = torch.cat([x.mean(dim=1, keepdim=True), x.amax(dim=1, keepdim=True)], dim=1)
        return x * torch.sigmoid(self.spatial(spatial))


class AttentionGate(nn.Module):
    """Additive gating of the encoder skip, conditioned on upsampled decoder."""
    def __init__(self, channels):
        super().__init__()
        hidden = max(1, channels // 2)
        self.gate = nn.Conv2d(channels, hidden, 1, bias=False)
        self.skip = nn.Conv2d(channels, hidden, 1, bias=False)
        self.score = nn.Conv2d(hidden, 1, 1)

    def forward(self, decoder, skip):
        attention = torch.sigmoid(self.score(F.relu(self.gate(decoder) + self.skip(skip))))
        return skip * attention


class UNetFamily(nn.Module):
    def __init__(self, variant="decoderfpn", base_channels=32):
        super().__init__()
        if variant not in UNET_VARIANTS or not isinstance(base_channels, int) or base_channels < 1:
            raise ValueError("Unknown U-Net variant or nonpositive integer base_channels")
        b = base_channels
        self.variant = variant
        self.base_channels = b
        self.enc1 = DoubleConv(3, b)
        self.enc2 = DoubleConv(b, b * 2)
        self.enc3 = DoubleConv(b * 2, b * 4)
        self.enc4 = DoubleConv(b * 4, b * 8)
        self.pool = nn.MaxPool2d(2)
        self.bridge = DoubleConv(b * 8, b * 16)
        self.up4 = nn.ConvTranspose2d(b * 16, b * 8, 2, stride=2)
        self.dec4 = DoubleConv(b * 16, b * 8)
        self.up3 = nn.ConvTranspose2d(b * 8, b * 4, 2, stride=2)
        self.dec3 = DoubleConv(b * 8, b * 4)
        self.up2 = nn.ConvTranspose2d(b * 4, b * 2, 2, stride=2)
        self.dec2 = DoubleConv(b * 4, b * 2)
        self.up1 = nn.ConvTranspose2d(b * 2, b, 2, stride=2)
        self.dec1 = DoubleConv(b * 2, b)
        if variant == "decoderfpn":
            self.decoder_fpn = DecoderFPNFusion([b * 8, b * 4, b * 2, b], b)
        if variant == "aspp":
            self.aspp = ASPP(b * 16)
        if variant == "cbam":
            self.cbam = CBAM(b)
        if variant == "attention_gate":
            self.attention_gates = nn.ModuleList([AttentionGate(ch) for ch in (b * 8, b * 4, b * 2, b)])
        self.output = nn.Conv2d(b, 1, 1)
        self.input_mean = IMAGENET_MEAN
        self.input_std = IMAGENET_STD
        self.experiment_info = {
            "model": variant, "base_channels": b, "pretrained": False,
            "source_alignment": "user supplied enc1..enc4, bridge, ConvTranspose2d and DecoderFPNFusion",
            "variant_definition": {
                "unet": "same source U-Net, final d1 output, no DecoderFPN",
                "decoderfpn": "source U-Net plus four-stage DecoderFPN",
                "aspp": "same U-Net, ASPP after bridge, final d1 output, no DecoderFPN",
                "cbam": "plain U-Net with channel and spatial attention on the last decoder stage",
                "attention_gate": "plain U-Net with additive gates at the four skip connections",
            }[variant],
            "odd_size_handling": "bilinear align transposed-convolution result to encoder skip only if needed",
        }

    @staticmethod
    def _align(up, skip):
        return up if up.shape[-2:] == skip.shape[-2:] else F.interpolate(up, size=skip.shape[-2:], mode="bilinear", align_corners=False)

    def _stage(self, up, skip, decoder, index):
        up = self._align(up, skip)
        if self.variant == "attention_gate":
            skip = self.attention_gates[index](up, skip)
        return decoder(torch.cat((up, skip), dim=1))

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != 3 or min(x.shape[-2:]) < 16:
            raise ValueError("Expected Bx3xHxW, H/W>=16; use >=32 for batch1 training with bridge BatchNorm")
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        bridge = self.bridge(self.pool(e4))
        if self.variant == "aspp":
            bridge = self.aspp(bridge)
        d4 = self._stage(self.up4(bridge), e4, self.dec4, 0)
        d3 = self._stage(self.up3(d4), e3, self.dec3, 1)
        d2 = self._stage(self.up2(d3), e2, self.dec2, 2)
        d1 = self._stage(self.up1(d2), e1, self.dec1, 3)
        features = self.decoder_fpn([d4, d3, d2, d1]) if self.variant == "decoderfpn" else d1
        if self.variant == "cbam":
            features = self.cbam(features)
        return self.output(features)


def mask2former_binary_logits(class_logits, masks_logits, target_size):
    """Differentiable official-style query aggregation retaining both classes.

    Class indices 0/1 are background/fibre, index 2 is no-object. Null remains
    in the query softmax normalization before its channel is removed. Query
    masks are weighted for BOTH background and fibre; the output is log(score
    fibre)-log(score background). It has the official semantic score argmax at
    threshold .5 while being compatible with a binary BCE+Dice objective.
    """
    if class_logits.ndim != 3 or class_logits.shape[-1] != 3:
        raise ValueError("Mask2Former binary adaptation requires background, fibre and no-object query logits")
    if masks_logits.ndim != 4 or masks_logits.shape[:2] != class_logits.shape[:2]:
        raise ValueError("Class and mask query dimensions differ")
    mask_logits = F.interpolate(masks_logits, size=target_size, mode="bilinear", align_corners=False)
    # Accumulate scores in float32 when the runner uses mixed precision, keeping
    # small no-object/semantic probabilities from underflowing prematurely.
    classes = class_logits.float().softmax(dim=-1)[..., :2]
    scores = torch.einsum("bqc,bqhw->bchw", classes, mask_logits.float().sigmoid())
    epsilon = torch.finfo(scores.dtype).tiny
    binary = scores[:, 1:2].clamp_min(epsilon).log() - scores[:, :1].clamp_min(epsilon).log()
    # Numerical absence of both semantic classes is an explicit background tie.
    return torch.where(scores.sum(dim=1, keepdim=True) > epsilon, binary, torch.full_like(binary, -20.0))


def _local_processor_stats(path):
    mean, std = IMAGENET_MEAN, IMAGENET_STD
    processor = Path(path) / "preprocessor_config.json" if path else None
    if processor is not None and processor.is_file():
        data = json.loads(processor.read_text(encoding="utf-8"))
        mean, std = tuple(data.get("image_mean", mean)), tuple(data.get("image_std", std))
    if len(mean) != 3 or len(std) != 3 or any(not math.isfinite(float(v)) for v in (*mean, *std)) or any(float(s) <= 0 for s in std):
        raise ValueError("Local image processor must define three channels with positive std")
    return tuple(map(float, mean)), tuple(map(float, std))


def _build_hf(name, local_model=None, pretrained=False):
    path = Path(local_model).expanduser().resolve() if local_model else None
    if path is not None and not (path.is_dir() and (path / "config.json").is_file()):
        raise FileNotFoundError(f"{name}: supply a LOCAL model directory containing config.json: {path}")
    if pretrained and path is None:
        raise ValueError(f"{name}: pretrained=True requires an explicit LOCAL directory; model IDs are not downloaded")
    if pretrained:
        files = list(path.glob("*.safetensors")) + list(path.glob("pytorch_model*.bin"))
        if not files:
            raise FileNotFoundError(f"No local Hugging Face weights in {path}")
    try:
        if name == "segformer":
            from transformers import SegformerConfig, SegformerForSemanticSegmentation
        else:
            from transformers import Mask2FormerConfig, Mask2FormerForUniversalSegmentation
    except (ImportError, RuntimeError) as exc:
        raise RuntimeError("SegFormer/Mask2Former require a compatible transformers installation in the experiment environment. No package or checkpoint was downloaded.") from exc
    if name == "segformer":
        config = SegformerConfig.from_pretrained(str(path), local_files_only=True) if path else SegformerConfig()
        model_class = SegformerForSemanticSegmentation
    else:
        config = Mask2FormerConfig.from_pretrained(str(path), local_files_only=True) if path else Mask2FormerConfig()
        # The whole model checkpoint is the only permitted source of pretrained
        # weights. Never allow an internal timm/backbone loader to fetch another.
        config.use_pretrained_backbone = False
        config.use_timm_backbone = False
        if getattr(config, 'backbone_config', None) is None:
            raise ValueError("Mask2Former requires a locally serialized backbone_config; remote backbone IDs are not resolved")
        config.backbone = None
        model_class = Mask2FormerForUniversalSegmentation
    config.num_labels = 2
    config.id2label = {0: "background", 1: "fiber"}
    config.label2id = {"background": 0, "fiber": 1}
    # Constructing from config is crucial during checkpoint restoration: it must
    # not load pretrained weights again before state_dict restoration.
    backbone = (model_class.from_pretrained(str(path), config=config, local_files_only=True,
                                            ignore_mismatched_sizes=True)
                if pretrained else model_class(config))

    class BinarySemanticAdapter(nn.Module):
        def __init__(self, network):
            super().__init__()
            self.network = network
            self.input_mean, self.input_std = _local_processor_stats(path)
            self.experiment_info = {
                "model": name, "architecture": network.__class__.__name__,
                "implementation": "actual Hugging Face architecture; binary semantic training adaptation",
                "local_model": str(path) if path else None, "pretrained": bool(pretrained),
                "task_labels": {0: "background", 1: "fiber"},
                "pretrained_task_head_may_be_reinitialized": bool(pretrained),
                "training_objective": "experiment runner BCE+Dice, not Mask2Former original query-matching loss",
                "normalization": {"mean": self.input_mean, "std": self.input_std},
                "local_config": config.to_dict(),
            }

        def forward(self, x):
            output = self.network(pixel_values=x, return_dict=True)
            if name == "segformer":
                logits = output.logits
                if logits.shape[1] != 2:
                    raise ValueError("SegFormer must output background and fibre logits")
                return F.interpolate(logits[:, 1:2] - logits[:, :1], size=x.shape[-2:], mode="bilinear", align_corners=False)
            return mask2former_binary_logits(output.class_queries_logits, output.masks_queries_logits, x.shape[-2:])

    return BinarySemanticAdapter(backbone)


def build_model(name, base_channels=32, local_model=None, pretrained=False):
    """Return an actual model, never silently substituting a different family.

    local_model is a local HF directory for SegFormer/Mask2Former. With
    pretrained=False only its config is used (checkpoint restoration mode).
    No local directory for those families means a random default HF config.
    A runner should save the config and keep its local directory available.
    """
    if name not in NAMES:
        raise ValueError(f"Unknown model {name!r}; choose {NAMES}")
    if name in UNET_VARIANTS:
        if pretrained or local_model:
            raise ValueError("U-Net variants are initialized from scratch; restore trained state_dict explicitly")
        return UNetFamily(name, base_channels)
    return _build_hf(name, local_model, pretrained)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=NAMES, required=True)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--local-model")
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--size", type=int, default=64)
    args = parser.parse_args()
    model = build_model(args.model, args.base_channels, args.local_model, args.pretrained).eval()
    with torch.inference_mode():
        shape = tuple(model(torch.zeros(1, 3, args.size, args.size)).shape)
    print(json.dumps({"output_shape": shape, "parameters": sum(p.numel() for p in model.parameters()),
                      "input_mean": model.input_mean, "input_std": model.input_std,
                      "experiment_info": model.experiment_info}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
