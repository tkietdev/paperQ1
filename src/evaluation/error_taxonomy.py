"""Pseudo-label quality metrics and failure-mode error taxonomy (E1)."""

from typing import Dict

import numpy as np


def classify_pseudo_label_error(
    pred_bin: np.ndarray,
    gt_bin: np.ndarray,
    good_dice_thresh: float = 0.70,
) -> Dict[str, object]:
    """Compute Dice, IoU, precision, recall, and error category for one pseudo-label."""
    p = pred_bin > 0
    g = gt_bin > 0

    p_sum = int(p.sum())
    g_sum = int(g.sum())
    inter = int(np.logical_and(p, g).sum())
    union = int(np.logical_or(p, g).sum())

    if p_sum == 0 and g_sum == 0:
        return {
            "pseudo_dice": 1.0,
            "pseudo_iou": 1.0,
            "precision": 1.0,
            "recall": 1.0,
            "error_type": "good",
        }

    dice = (2.0 * inter) / max(1e-6, p_sum + g_sum)
    iou = inter / max(1e-6, union)
    precision = inter / max(1e-6, p_sum) if p_sum > 0 else 0.0
    recall = inter / max(1e-6, g_sum) if g_sum > 0 else 0.0

    if dice >= good_dice_thresh:
        err = "good"
    elif inter == 0:
        err = "wrong_object"
    elif recall < 0.5 and precision >= 0.7:
        err = "under_segment"
    elif precision < 0.5 and recall >= 0.7:
        err = "over_segment"
    else:
        err = "boundary_shift"

    return {
        "pseudo_dice": float(dice),
        "pseudo_iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
        "error_type": err,
    }
