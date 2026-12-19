"""Unified dispatcher for modality-specific artifact scoring."""

from typing import Dict

import numpy as np

from src.artifacts.endoscopy import score_endoscopy_artifacts
from src.artifacts.ultrasound import score_ultrasound_artifacts


def compute_artifact_scores(
    image_bgr: np.ndarray,
    mask_bin: np.ndarray,
    modality: str,
) -> Dict[str, float]:
    """Compute artifact scores for either 'ultrasound' or 'endoscopy'."""
    if modality == "ultrasound":
        return score_ultrasound_artifacts(image_bgr, mask_bin)
    if modality == "endoscopy":
        return score_endoscopy_artifacts(image_bgr, mask_bin)
    raise ValueError(f"Unsupported modality: {modality}")
