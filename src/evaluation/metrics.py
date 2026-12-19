"""Binary segmentation metrics and bounding-box prompt extraction for SAM."""

from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch


def compute_binary_metrics(
    logits: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute batch-averaged Dice and IoU, plus separate empty/non-empty Dice."""
    probs = torch.sigmoid(logits)
    preds = (probs >= threshold).float()
    targs = (targets >= 0.5).float()

    batch_size = preds.shape[0]
    dice_all: List[float] = []
    iou_all: List[float] = []
    dice_non_empty: List[float] = []
    dice_empty: List[float] = []

    for i in range(batch_size):
        p = preds[i].view(-1)
        t = targs[i].view(-1)
        inter = (p * t).sum().item()
        p_sum = p.sum().item()
        t_sum = t.sum().item()
        union = p_sum + t_sum - inter

        if t_sum == 0 and p_sum == 0:
            dice = 1.0
            iou = 1.0
        else:
            dice = (2.0 * inter) / max(1e-6, p_sum + t_sum)
            iou = inter / max(1e-6, union)

        dice_all.append(dice)
        iou_all.append(iou)
        if t_sum > 0:
            dice_non_empty.append(dice)
        else:
            dice_empty.append(dice)

    return {
        "dice": float(np.mean(dice_all)),
        "iou": float(np.mean(iou_all)),
        "dice_non_empty": float(np.mean(dice_non_empty)) if dice_non_empty else float("nan"),
        "dice_empty": float(np.mean(dice_empty)) if dice_empty else float("nan"),
    }


def extract_perturbed_boxes(
    mask_prob: np.ndarray,
    num_boxes: int = 5,
    jitter: float = 0.10,
    threshold: float = 0.5,
    seed: int = 42,
    use_largest_component: bool = True,
    min_component_area: int = 16,
) -> List[Tuple[int, int, int, int]]:
    """Extract [x1, y1, x2, y2] from a predicted probability map plus jittered variants.

    When ``use_largest_component`` is True, keeps only the largest connected component
    (if it meets ``min_component_area``) so scattered false-positive pixels do not
    inflate the SAM prompt box to span the entire image.
    """
    h, w = mask_prob.shape
    binary = (mask_prob >= threshold).astype(np.uint8)

    if use_largest_component and binary.any():
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        if num_labels > 1:
            areas = stats[1:, cv2.CC_STAT_AREA]
            best_label = 1 + int(np.argmax(areas))
            if int(stats[best_label, cv2.CC_STAT_AREA]) >= min_component_area:
                binary = (labels == best_label).astype(np.uint8)

    ys, xs = np.where(binary > 0)
    if len(xs) == 0:
        # Fallback to center box if model predicts empty mask
        x1, y1, x2, y2 = w // 4, h // 4, (3 * w) // 4, (3 * h) // 4
    else:
        x1, x2 = int(xs.min()), int(xs.max())
        y1, y2 = int(ys.min()), int(ys.max())

    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    boxes: List[Tuple[int, int, int, int]] = [(x1, y1, x2, y2)]

    rng = np.random.default_rng(seed)
    for _ in range(max(0, num_boxes - 1)):
        dx1 = int(rng.uniform(-jitter, jitter) * bw)
        dy1 = int(rng.uniform(-jitter, jitter) * bh)
        dx2 = int(rng.uniform(-jitter, jitter) * bw)
        dy2 = int(rng.uniform(-jitter, jitter) * bh)
        nx1 = max(0, min(w - 2, x1 + dx1))
        ny1 = max(0, min(h - 2, y1 + dy1))
        nx2 = max(nx1 + 1, min(w - 1, x2 + dx2))
        ny2 = max(ny1 + 1, min(h - 1, y2 + dy2))
        boxes.append((nx1, ny1, nx2, ny2))
    return boxes
