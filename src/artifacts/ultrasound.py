"""Training-free artifact scoring for 2D ultrasound images."""

from typing import Dict

import cv2
import numpy as np


def _to_gray_float(image_bgr: np.ndarray) -> np.ndarray:
    """Convert BGR or grayscale image to float32 in [0, 255]."""
    if image_bgr.ndim == 3:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = image_bgr
    return gray.astype(np.float32)


def compute_speckle(image_bgr: np.ndarray, window_size: int = 15) -> float:
    """Image-level speckle index: median local coefficient of variation (std / mean)."""
    gray = _to_gray_float(image_bgr)
    mean = cv2.blur(gray, (window_size, window_size))
    sq_mean = cv2.blur(gray * gray, (window_size, window_size))
    var = np.maximum(sq_mean - mean * mean, 0.0)
    std = np.sqrt(var)
    valid = mean > 10.0  # ignore near-black background borders
    if not np.any(valid):
        return 0.0
    cv = std[valid] / (mean[valid] + 1e-6)
    return float(np.median(cv))


def compute_acoustic_shadow(image_bgr: np.ndarray, mask_bin: np.ndarray) -> float:
    """Mask-dependent acoustic shadow score: 1 - (intensity below lesion / lateral intensity).

    Higher values indicate stronger posterior acoustic shadowing beneath the mask.
    """
    ys, xs = np.where(mask_bin > 0)
    if len(xs) == 0:
        return 0.0

    gray = _to_gray_float(image_bgr)
    h, w = gray.shape
    x1, x2 = int(xs.min()), int(xs.max())
    y2 = int(ys.max())
    bw = max(1, x2 - x1 + 1)

    below_y1 = min(h - 1, y2 + 1)
    below_y2 = min(h, y2 + max(10, bw // 2))
    if below_y2 <= below_y1:
        return 0.0

    below_region = gray[below_y1:below_y2, x1 : x2 + 1]
    left_x1 = max(0, x1 - bw // 2)
    right_x2 = min(w, x2 + 1 + bw // 2)

    lateral_parts = []
    if x1 > left_x1:
        lateral_parts.append(gray[below_y1:below_y2, left_x1:x1])
    if right_x2 > x2 + 1:
        lateral_parts.append(gray[below_y1:below_y2, x2 + 1 : right_x2])
    if not lateral_parts:
        return 0.0

    below_mean = float(np.mean(below_region))
    lateral_mean = float(np.mean(np.concatenate([p.ravel() for p in lateral_parts])))
    if lateral_mean < 1e-6:
        return 0.0
    ratio = below_mean / lateral_mean
    return float(np.clip(1.0 - ratio, 0.0, 1.0))


def compute_blurred_boundary(image_bgr: np.ndarray, mask_bin: np.ndarray) -> float:
    """Mask-dependent boundary blurriness: inverse of mean Sobel gradient along mask contour."""
    mask_u8 = (mask_bin > 0).astype(np.uint8)
    if mask_u8.sum() == 0:
        return 0.0

    gray = _to_gray_float(image_bgr)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx * gx + gy * gy)

    kernel = np.ones((3, 3), np.uint8)
    boundary = cv2.dilate(mask_u8, kernel) - cv2.erode(mask_u8, kernel)
    pts = boundary > 0
    if not np.any(pts):
        return 0.0

    mean_grad = float(np.mean(grad_mag[pts]))
    return float(1.0 / (1.0 + mean_grad / 20.0))


def score_ultrasound_artifacts(image_bgr: np.ndarray, mask_bin: np.ndarray) -> Dict[str, float]:
    """Compute all three ultrasound artifact scores for one image-mask pair."""
    return {
        "speckle": compute_speckle(image_bgr),
        "acoustic_shadow": compute_acoustic_shadow(image_bgr, mask_bin),
        "blurred_boundary": compute_blurred_boundary(image_bgr, mask_bin),
    }
