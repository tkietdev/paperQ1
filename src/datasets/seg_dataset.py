"""PyTorch Dataset for Ultrasound Nerve Segmentation and Kvasir-SEG."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import albumentations as A
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


def build_transforms(img_size: int, is_train: bool) -> A.Compose:
    """Create Albumentations transform pipeline for segmentation."""
    if is_train:
        return A.Compose(
            [
                A.Resize(img_size, img_size),
                A.HorizontalFlip(p=0.5),
                A.ShiftScaleRotate(
                    shift_limit=0.05,
                    scale_limit=0.1,
                    rotate_limit=15,
                    border_mode=cv2.BORDER_CONSTANT,
                    p=0.5,
                ),
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ]
        )
    return A.Compose(
        [
            A.Resize(img_size, img_size),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )


class SegmentationDataset(Dataset):
    """Loads images and binary masks from a pre-generated split manifest."""

    def __init__(
        self,
        dataset_root: Path,
        split_file: Path,
        split: str = "train",
        img_size: int = 256,
        seed: Optional[int] = None,
        labeled_ratio: Optional[float] = None,
        subset: Optional[str] = None,
        is_train: Optional[bool] = None,
    ) -> None:
        super().__init__()
        self.dataset_root = Path(dataset_root)
        with open(split_file, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        items: List[Dict[str, Any]] = manifest["splits"][split]

        # Filter to labeled or unlabeled SSL subset when requested
        if split == "train" and subset is not None:
            if seed is None or labeled_ratio is None:
                raise ValueError("seed and labeled_ratio are required when subset is set")
            ratio_key = f"{int(labeled_ratio * 100)}pct"
            allowed_ids = set(manifest["ssl_subsets"][str(seed)][ratio_key][subset])
            items = [item for item in items if item["id"] in allowed_ids]

        self.items = items
        train_mode = (split == "train") if is_train is None else is_train
        self.transform = build_transforms(img_size=img_size, is_train=train_mode)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        item = self.items[idx]
        img_path = self.dataset_root / item["image"]
        mask_path = self.dataset_root / item["mask"]

        image = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Failed to read image: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Failed to read mask: {mask_path}")
        mask_bin = (mask > 127).astype(np.float32)

        augmented = self.transform(image=image, mask=mask_bin)
        img_t = torch.from_numpy(augmented["image"].transpose(2, 0, 1)).float()
        mask_t = torch.from_numpy(augmented["mask"]).unsqueeze(0).float()
        return img_t, mask_t, item["id"]
