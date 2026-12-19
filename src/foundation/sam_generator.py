"""Offline pseudo-label generation using SAM with multi-prompt perturbation."""

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from segment_anything import SamPredictor, sam_model_registry


def _pairwise_mean_iou(masks: List[np.ndarray]) -> float:
    """Compute mean pairwise IoU across a list of binary masks."""
    if len(masks) < 2:
        return 1.0
    ious: List[float] = []
    for i in range(len(masks)):
        for j in range(i + 1, len(masks)):
            inter = np.logical_and(masks[i], masks[j]).sum()
            union = np.logical_or(masks[i], masks[j]).sum()
            ious.append(1.0 if union == 0 else float(inter / union))
    return float(np.mean(ious))


def _binary_entropy(prob_map: np.ndarray) -> float:
    """Compute mean pixel-wise binary entropy of a probability map in [0, 1]."""
    p = np.clip(prob_map, 1e-6, 1.0 - 1e-6)
    ent = -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))
    return float(np.mean(ent))


class SAMPseudoLabeler:
    """Generates consensus pseudo-labels, prompt consistency, and uncertainty via SAM."""

    def __init__(
        self,
        checkpoint_path: Path | str,
        model_type: str = "vit_b",
        device: str | None = None,
    ) -> None:
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        sam = sam_model_registry[model_type](checkpoint=str(checkpoint_path))
        sam.to(device=device)
        sam.eval()
        self.predictor = SamPredictor(sam)

    @torch.no_grad()
    def predict_from_boxes(
        self,
        image_rgb: np.ndarray,
        boxes_xyxy: List[Tuple[int, int, int, int]],
    ) -> Dict[str, object]:
        """Run SAM for multiple perturbed boxes on one image and aggregate metrics."""
        self.predictor.set_image(image_rgb)
        masks: List[np.ndarray] = []
        sam_scores: List[float] = []

        for box in boxes_xyxy:
            box_arr = np.array(box, dtype=np.float32)
            pred_masks, iou_preds, _ = self.predictor.predict(
                box=box_arr[None, :],
                multimask_output=False,
            )
            masks.append(pred_masks[0].astype(bool))
            sam_scores.append(float(iou_preds[0]))

        prob_map = np.mean(np.stack(masks, axis=0).astype(np.float32), axis=0)
        consensus_mask = (prob_map >= 0.5).astype(np.uint8)

        return {
            "consensus_mask": consensus_mask,
            "consistency_iou": _pairwise_mean_iou(masks),
            "entropy": _binary_entropy(prob_map),
            "sam_iou_pred": float(np.mean(sam_scores)),
        }
