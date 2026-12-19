"""Training-free artifact scoring for 2D endoscopic images."""

from typing import Dict

import cv2
import numpy as np


def compute_specular_highlight(
    image_bgr: np.ndarray,
    mask_bin: np.ndarray,
    v_thresh: int = 230,
    s_thresh: int = 40,
) -> float:
    """Fraction of bright, low-saturation specular pixels inside/around the mask (or full image if empty)."""
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    s_chan, v_chan = hsv[:, :, 1], hsv[:, :, 2]
    specular = (v_chan >= v_thresh) & (s_chan <= s_thresh)

    mask_u8 = (mask_bin > 0).astype(np.uint8)
    if mask_u8.sum() > 0:
        roi = cv2.dilate(mask_u8, np.ones((15, 15), np.uint8)) > 0
    else:
        roi = np.ones(specular.shape, dtype=bool)

    return float(np.mean(specular[roi]))


def compute_motion_blur(image_bgr: np.ndarray) -> float:
    """Image-level blur score: inverse-scaled Laplacian variance (higher = blurrier)."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return float(1.0 / (1.0 + lap_var / 100.0))


def compute_low_contrast(image_bgr: np.ndarray, mask_bin: np.ndarray, ring_px: int = 15) -> float:
    """Mask-dependent low-contrast score: inverse Lab color distance between lesion and outer ring."""
    mask_u8 = (mask_bin > 0).astype(np.uint8)
    if mask_u8.sum() == 0:
        return 0.0

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ring_px + 1, 2 * ring_px + 1))
    outer_ring = (cv2.dilate(mask_u8, kernel) - mask_u8) > 0
    inner = mask_u8 > 0
    if not np.any(outer_ring):
        return 0.0

    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    inner_mean = lab[inner].mean(axis=0)
    outer_mean = lab[outer_ring].mean(axis=0)
    dist = float(np.linalg.norm(inner_mean - outer_mean))
    return float(1.0 / (1.0 + dist / 20.0))


def score_endoscopy_artifacts(image_bgr: np.ndarray, mask_bin: np.ndarray) -> Dict[str, float]:
    """Compute all three endoscopy artifact scores for one image-mask pair."""
    return {
        "specular_highlight": compute_specular_highlight(image_bgr, mask_bin),
        "motion_blur": compute_motion_blur(image_bgr),
        "low_contrast": compute_low_contrast(image_bgr, mask_bin),
    }
