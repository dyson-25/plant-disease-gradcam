"""Heuristic leaf severity for a single leaf on a contrasting background.

HSV color gates and Otsu segmentation estimate visible lesion area, not a
validated diagnosis. Shadows, green lesions, unusual leaf colors, overlapping
leaves, and cluttered backgrounds can produce inaccurate masks. Default display
bands match the UI: Low <15%, Moderate 15–40%, High >40%.
"""

from __future__ import annotations

import math
from typing import Literal, TypedDict

import cv2
import numpy as np
from PIL import Image


class SeverityResult(TypedDict):
    severity_percent: float
    severity_level: Literal["Low", "Moderate", "High"]
    lesion_overlay: Image.Image


def _severity_level(
    percent: float, low_threshold: float, high_threshold: float,
) -> Literal["Low", "Moderate", "High"]:
    if percent < low_threshold:
        return "Low"
    if percent <= high_threshold:
        return "Moderate"
    return "High"


def _segment_masks(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return boolean leaf/lesion masks, with lesions confined to the leaf."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hue, saturation, value = cv2.split(hsv)
    _, foreground = cv2.threshold(
        saturation, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )
    leaf_colors = cv2.inRange(hsv, (5, 40, 20), (100, 255, 255))
    candidate = cv2.bitwise_and(foreground, leaf_colors)
    kernel = np.ones((3, 3), dtype=np.uint8)
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, kernel)
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(candidate, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("No usable leaf detected; use one leaf on a contrasting background")
    leaf_mask = np.zeros(hue.shape, dtype=np.uint8)
    cv2.drawContours(leaf_mask, [max(contours, key=cv2.contourArea)], -1, 255, cv2.FILLED)
    leaf = leaf_mask.astype(bool)
    if np.count_nonzero(leaf) < max(16, math.ceil(leaf.size * 0.001)):
        raise ValueError("Detected leaf is too small for a reliable area estimate")

    lesion_colors = (((hue <= 35) & (saturation >= 45) & (value >= 20))
                     | (value < 60)) & leaf
    # Red-versus-green contrast separates brown/yellow tissue from green tissue;
    # compute Otsu only on leaf pixels so background cannot set this threshold.
    score = np.clip(
        128 + rgb[:, :, 0].astype(np.int16) - rgb[:, :, 1].astype(np.int16), 0, 255,
    ).astype(np.uint8)
    leaf_scores = score[leaf]
    if int(leaf_scores.max()) == int(leaf_scores.min()):
        lesion = lesion_colors
    else:
        threshold, _ = cv2.threshold(
            leaf_scores.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU,
        )
        lesion = lesion_colors & ((score > threshold) | (value < 60))
    lesion_mask = cv2.morphologyEx(lesion.astype(np.uint8) * 255, cv2.MORPH_OPEN, kernel)
    return leaf, (lesion_mask > 0) & leaf


def estimate_severity(
    image: Image.Image,
    *,
    low_threshold: float = 15.0,
    high_threshold: float = 40.0,
    overlay_alpha: float = 0.4,
) -> SeverityResult:
    """Return area percentage, display band, and an original-size RGB overlay.

    Raises ValueError for invalid thresholds/alpha or an undetectable leaf, and
    TypeError for non-PIL/non-RGB input. Background and non-lesion pixels remain
    unchanged. Thresholds are configurable display rules, not clinical cutoffs.
    """
    if not isinstance(image, Image.Image) or image.mode != "RGB":
        raise TypeError("image must be a PIL RGB image")
    if min(image.size) < 3:
        raise ValueError("image must be at least 3 pixels wide and high")
    if not all(math.isfinite(v) for v in (low_threshold, high_threshold, overlay_alpha)):
        raise ValueError("Thresholds and overlay_alpha must be finite")
    if not 0 <= low_threshold < high_threshold <= 100:
        raise ValueError("Require 0 <= low_threshold < high_threshold <= 100")
    if not 0 <= overlay_alpha <= 1:
        raise ValueError("overlay_alpha must be between 0 and 1")
    rgb = np.array(image, dtype=np.uint8, copy=True)
    leaf, lesion = _segment_masks(rgb)
    percent = float(np.clip(100.0 * np.count_nonzero(lesion) / np.count_nonzero(leaf), 0, 100))
    overlay = rgb.copy()
    color = np.array([200, 45, 45], dtype=np.float32)
    overlay[lesion] = np.rint(
        (1 - overlay_alpha) * rgb[lesion].astype(np.float32) + overlay_alpha * color,
    ).clip(0, 255).astype(np.uint8)
    return {
        "severity_percent": percent,
        "severity_level": _severity_level(percent, low_threshold, high_threshold),
        "lesion_overlay": Image.fromarray(overlay),
    }
