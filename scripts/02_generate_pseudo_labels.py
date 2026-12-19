"""Offline pseudo-label generation using a warm-up U-Net box prompt + SAM."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.metrics import extract_perturbed_boxes
from src.foundation.sam_generator import SAMPseudoLabeler
from src.ssl.unet import UNet
from src.utils.config import load_yaml, resolve_path


@torch.no_grad()
def predict_unet_prob(
    model: UNet,
    image_rgb: np.ndarray,
    device: torch.device,
    img_size: int = 128,
) -> np.ndarray:
    """Run warm-up U-Net on one RGB image and return probability map resized to original HxW."""
    orig_h, orig_w = image_rgb.shape[:2]
    resized = cv2.resize(image_rgb, (img_size, img_size)).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    normed = ((resized - mean) / std).transpose(2, 0, 1)
    tensor = torch.from_numpy(normed).unsqueeze(0).to(device)
    prob_small = torch.sigmoid(model(tensor))[0, 0].cpu().numpy()
    return cv2.resize(prob_small, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate offline SAM pseudo-labels.")
    parser.add_argument("--dataset", choices=["ultrasound_nerve", "kvasir_seg"], required=True)
    parser.add_argument("--unet-ckpt", type=Path, required=True, help="Path to warm-up U-Net .pt")
    parser.add_argument("--sam-ckpt", type=Path, default=Path("checkpoints/sam_vit_b_01ec64.pth"))
    parser.add_argument("--sam-type", default="vit_b", choices=["vit_b", "vit_l", "vit_h"])
    parser.add_argument("--unet-img-size", type=int, default=256, help="Must match --img-size used when training warm-up U-Net")
    parser.add_argument("--num-boxes", type=int, default=5)
    parser.add_argument("--split", default="train", choices=["train", "val", "test"])
    parser.add_argument("--max-samples", type=int, default=0, help="0 = all samples")
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    args = parser.parse_args()

    root = args.project_root.resolve()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds_cfg = load_yaml(root / "configs" / "datasets" / f"{args.dataset}.yaml")["dataset"]
    ds_root = resolve_path(ds_cfg["root_dir"], root)
    split_file = resolve_path(ds_cfg["split_file"], root)
    with open(split_file, "r", encoding="utf-8") as f:
        items: List[Dict[str, Any]] = json.load(f)["splits"][args.split]
    if args.max_samples > 0:
        items = items[: args.max_samples]

    unet = UNet(in_channels=3, out_channels=1, base_channels=32).to(device)
    unet_ckpt = resolve_path(str(args.unet_ckpt), root)
    unet.load_state_dict(torch.load(unet_ckpt, map_location=device))
    unet.eval()

    sam_ckpt = resolve_path(str(args.sam_ckpt), root)
    labeler = SAMPseudoLabeler(checkpoint_path=sam_ckpt, model_type=args.sam_type, device=str(device))

    out_dir = root / "outputs" / "pseudo_labels" / args.dataset / f"sam_{args.sam_type}"
    mask_dir = out_dir / "masks"
    mask_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    for item in tqdm(items, desc=f"SAM {args.sam_type} ({args.dataset})"):
        img_bgr = cv2.imread(str(ds_root / item["image"]), cv2.IMREAD_COLOR)
        if img_bgr is None:
            continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        prob_map = predict_unet_prob(unet, img_rgb, device, img_size=args.unet_img_size)
        boxes = extract_perturbed_boxes(prob_map, num_boxes=args.num_boxes)
        res = labeler.predict_from_boxes(img_rgb, boxes)

        cv2.imwrite(str(mask_dir / f"{item['id']}.png"), res["consensus_mask"] * 255)
        rows.append(
            {
                "id": item["id"],
                "image": item["image"],
                "gt_mask": item["mask"],
                "pseudo_mask": f"masks/{item['id']}.png",
                "consistency_iou": res["consistency_iou"],
                "entropy": res["entropy"],
                "sam_iou_pred": res["sam_iou_pred"],
            }
        )

    meta_path = out_dir / "metadata.csv"
    meta_df = pd.DataFrame(rows)
    meta_df.to_csv(meta_path, index=False)
    print(f"Saved {len(rows)} pseudo-labels -> {out_dir}")
    if len(meta_df) > 0:
        print(
            f"  mean consistency_iou={meta_df['consistency_iou'].mean():.4f} | "
            f"entropy={meta_df['entropy'].mean():.4f} | "
            f"sam_iou_pred={meta_df['sam_iou_pred'].mean():.4f}"
        )


if __name__ == "__main__":
    main()
