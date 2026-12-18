"""Recognize the native 1280×960 Hitachi SU5000 scale overlay used in this dataset."""

from __future__ import annotations

import base64
import zlib

import cv2
import numpy as np
from PIL import Image


_SIZE = (1280, 960)
_LABEL_ORIGIN = (1122, 917)
_LABEL_SHAPE = (36, 122)
_TICK_TOP = 900
_TICK_HEIGHT = 12
_TICK_WIDTH = 4
_RIGHT_TICK = 1248
_TICK_COUNT = 11

# Packed one-bit overlay glyphs, captured at native size from the development images.
# Labels share two suffix layouts: "0.0µm" and "00µm".
_FIRST_DIGITS = {
    1: "eJxjMGCQYJBhkGOQZ/jfUHtA4QFDAYMFUICPgZ2BuYHxAAMeAQBjIwsq",
    2: "eJxjPMD+h/0/O+NxhmIGyQb+A+wMzA2MDQwHGB4wJDAUQOEHIA8BCxjq/4PABwBHexdK",
    3: "eJxjbGD/wf6fnbGdIZnBsEGGgY+BnYGZgbmBuUGegb+B/QODDJDLeIDhAUMdgz2DbAPfAz4LPv5/zP8YLBgAkfsNqw==",
    5: "eJyz/y//v///MQZmBsYGhgMMCQwFDBYJsv/4/7czPGawYOBhYGdghkjUMdgzyDbwPOCz4OP/x/yPwYABAFuPEbY=",
}
_DECIMAL_SUFFIX = (
    "eJxNkEFqxDAMRb9RiTfBmWUWprlCllqUtkfJEQzdNxq66LU0NxHMBXKAQKs4CUQgzDP2f7bQ"
    "Auhx1Id6ywkLMNsBnIFynuMGGNMBPQmYDshQ9EF3aDHVrtWAkTAy3R+4kR+M6HPQ5/JNkuCdYF"
    "/rfNeIoDGivDefk3m20Y/wa9CxeG4JD80JmhnmgWYpYkoZxQNLiSRjTFXELtKefqsou8ja8Kii1k"
    "WlgVVR4yJ/fJn8AxORcA7CHASjX6+i1q2+uYuif68JWrpN5JmZRN+6TSSzJfzpsC4u0sEiBu1W3k"
    "RBSAjx9rKJ9mHQOeOtznHtZVcoV+Ar5CukK8R9+QcLY1CU"
)
_INTEGER_SUFFIX = (
    "eJxN0DFqAzEQheE3TJAIiE1KFQu+gkqlia+iI+gGHpMix8hVJvgiWlKkdZnKm9FimZ1m+VmYTww"
    "CUHCf16PSbQSOV1plRJ5J2yMcaRoRWTSMmKHNjQgolccGh5zoW4N7goAxR7Tm+HD+A8sUkCrT188"
    "NpN4hZpLrGwONPxFsZ30hRaWLuAkleXtxxqLskSIjmVobfUgMJBGTQegQ7Fm+Q8UgFAfqUDVIku3"
    "uUDZIIwkKs8wGlQBFprOGDjmDAmlxA/LQ7FjyBtlBJk/tfYNwarxi/b10CIeGFadl2SBbH5AlbdD9"
    "SruZ9uH38bhdn2fd/2r7qPvI9+8/SFZM7g=="
)


def _unpack_bitmap(encoded: str, height: int, width: int) -> np.ndarray:
    packed = np.frombuffer(zlib.decompress(base64.b64decode(encoded)), dtype=np.uint8)
    return np.unpackbits(packed, count=height * width).reshape(height, width).astype(bool)


def _label_templates() -> dict[int, np.ndarray]:
    decimal = _unpack_bitmap(_DECIMAL_SUFFIX, 36, 105)
    integer = _unpack_bitmap(_INTEGER_SUFFIX, 36, 105)
    digits = {digit: _unpack_bitmap(bitmap, 28, 17) for digit, bitmap in _FIRST_DIGITS.items()}
    templates = {}
    for value, digit in [(10, 1), (30, 3), (100, 1), (200, 2), (500, 5)]:
        template = np.zeros(_LABEL_SHAPE, dtype=bool)
        template[:28, :17] = digits[digit]
        template[:, 17:] = decimal if value < 100 else integer
        templates[value] = template
    return templates


_LABEL_TEMPLATES = _label_templates()


def _read_label(ink: np.ndarray) -> tuple[int | None, str, dict]:
    left, top = _LABEL_ORIGIN
    height, width = _LABEL_SHAPE
    observed = ink[top:top + height, left:left + width]
    coverage = {
        value: float(observed[template].mean()) for value, template in _LABEL_TEMPLATES.items()
    }
    best = max(coverage, key=coverage.__getitem__)
    expected = _LABEL_TEMPLATES[best]
    overlap = np.count_nonzero(observed & expected)
    dice = float(2 * overlap / (np.count_nonzero(observed) + np.count_nonzero(expected)))
    # Compare only pixels that differ between labels. This separates digits even if
    # bright specimen pixels overlap the shared suffix or the digit bounding box.
    margin = min(
        float(observed[expected & ~other].mean() - observed[other & ~expected].mean())
        for value, other in _LABEL_TEMPLATES.items() if value != best
    )
    diagnostics = {
        "label_coverage": coverage[best],
        "label_dice": dice,
        "label_margin": margin,
    }
    if coverage[best] < 0.96 or dice < 0.70:
        return None, "label_template_mismatch", diagnostics
    if margin < 0.55:
        return None, "label_template_ambiguous", diagnostics

    # A preceding isolated character may be part of a longer unsupported label
    # with the same suffix. Check for a glyph on the same native text baseline.
    prefix = ink[top - 4:top + 32, left - 52:left].astype(np.uint8)
    _, _, components, _ = cv2.connectedComponentsWithStats(prefix, connectivity=8)
    if any(3 <= y <= 5 and 27 <= h <= 29 and 6 <= w <= 19 and area >= 70
           for _, y, w, h, area in components[1:]):
        return None, "additional_label_glyph", diagnostics
    return best, "", diagnostics


def _find_ticks(ink: np.ndarray) -> tuple[list[int] | None, str]:
    strip = ink[_TICK_TOP:_TICK_TOP + _TICK_HEIGHT]
    columns = strip.sum(axis=0)
    window = np.ones(_TICK_WIDTH, dtype=int)
    # The overlay stamps solid 255 rectangles. Specimen may extend beyond an
    # interior tick, so require clean shoulders only at the two measured endpoints.
    starts = np.flatnonzero(np.convolve(columns, window, mode="valid") == _TICK_HEIGHT * _TICK_WIDTH)

    def clean_shoulders(start: int) -> bool:
        end = start + _TICK_WIDTH
        adjacent = columns[start - 2:start].sum() + columns[end:end + 2].sum()
        return adjacent <= _TICK_HEIGHT

    if _RIGHT_TICK not in starts or not clean_shoulders(_RIGHT_TICK):
        return None, "right_tick_missing_or_obscured"

    matches = []
    # Search a generous native interval range around the reference frames. Both
    # endpoint positions must be observed, regardless of the recognized text.
    for first in starts[(_RIGHT_TICK - 600 <= starts) & (starts <= _RIGHT_TICK - 250)]:
        if not clean_shoulders(first):
            continue
        fitted = [int(first)]
        for expected in np.linspace(first, _RIGHT_TICK, _TICK_COUNT)[1:-1]:
            nearby = starts[np.abs(starts - expected) <= 2.1]
            if nearby.size == 0:
                break
            fitted.append(int(nearby[np.argmin(np.abs(nearby - expected))]))
        if len(fitted) == _TICK_COUNT - 1:
            matches.append([*fitted, _RIGHT_TICK])

    if len(matches) != 1:
        reason = "tick_pattern_ambiguous" if matches else "tick_pattern_missing"
        return None, reason
    return matches[0], ""


def recognize_scale(image: Image.Image) -> dict:
    """Return original-raster µm/px or a review status for unsupported overlays.

    Supported labels are 10, 30, 100, 200 and 500 µm in the native overlay profile.
    The measured span is between the centers of the first and last of eleven
    ticks. Boxes use half-open pixel coordinates. Cropped, resized, compressed,
    obscured or differently formatted overlays may require manual calibration.
    """
    result = {
        "status": "review",
        "label_um": None,
        "bar_length_px": None,
        "um_per_px": None,
        "bar_points_px": None,
        "label_box_px": None,
        "reason": "unsupported_image_size",
        "diagnostics": {},
    }
    if image.size != _SIZE:
        return result

    ink = np.asarray(image.convert("L")) == 255
    label, reason, diagnostics = _read_label(ink)
    result["diagnostics"] = diagnostics
    if label is None:
        result["reason"] = reason
        return result

    ticks, reason = _find_ticks(ink)
    if ticks is None:
        result["reason"] = reason
        return result

    center_y = _TICK_TOP + (_TICK_HEIGHT - 1) / 2
    points = [[start + (_TICK_WIDTH - 1) / 2, center_y] for start in ticks]
    span = points[-1][0] - points[0][0]
    label_y, label_x = np.nonzero(_LABEL_TEMPLATES[label])
    left, top = _LABEL_ORIGIN
    result.update(
        status="recognized",
        label_um=label,
        bar_length_px=span,
        um_per_px=label / span,
        bar_points_px=[points[0], points[-1]],
        label_box_px=[
            left + int(label_x.min()), top + int(label_y.min()),
            left + int(label_x.max()) + 1, top + int(label_y.max()) + 1,
        ],
        reason="matched_su5000_label_and_ticks",
    )
    diagnostics["tick_count"] = len(ticks)
    diagnostics["tick_points_px"] = points
    return result
