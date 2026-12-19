"""Unit tests for SAM bounding-box prompt extraction."""

import numpy as np

from src.evaluation.metrics import extract_perturbed_boxes


def test_largest_component_ignores_scattered_noise() -> None:
    prob = np.zeros((100, 100), dtype=np.float32)
    # Main object in center-left: [20:50, 20:50]
    prob[20:50, 20:50] = 0.9
    # Small false-positive blob in far bottom-right corner: [90:92, 90:92]
    prob[90:92, 90:92] = 0.9

    boxes = extract_perturbed_boxes(prob, num_boxes=5, jitter=0.1, seed=42)
    assert len(boxes) == 5
    x1, y1, x2, y2 = boxes[0]
    assert (x1, y1, x2, y2) == (20, 20, 49, 49)


def test_empty_mask_falls_back_to_center_box() -> None:
    prob = np.zeros((100, 100), dtype=np.float32)
    boxes = extract_perturbed_boxes(prob, num_boxes=3, seed=42)
    assert len(boxes) == 3
    assert boxes[0] == (25, 25, 75, 75)


def test_disable_largest_component_keeps_full_extent() -> None:
    prob = np.zeros((100, 100), dtype=np.float32)
    prob[20:50, 20:50] = 0.9
    prob[90:92, 90:92] = 0.9

    boxes = extract_perturbed_boxes(
        prob, num_boxes=1, use_largest_component=False, seed=42
    )
    assert boxes[0] == (20, 20, 91, 91)
