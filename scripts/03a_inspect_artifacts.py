"""Compute and summarize modality-specific artifact scores across a dataset split."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.artifacts.scorer import compute_artifact_scores
from src.utils.config import load_yaml, resolve_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect artifact score distributions.")
    parser.add_argument("--dataset", choices=["ultrasound_nerve", "kvasir_seg"], required=True)
    parser.add_argument("--split", choices=["train", "val", "test"], default="train")
    parser.add_argument("--max-samples", type=int, default=0, help="0 = process all samples")
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    args = parser.parse_args()

    root = args.project_root.resolve()
    ds_cfg = load_yaml(root / "configs" / "datasets" / f"{args.dataset}.yaml")["dataset"]
    ds_root = resolve_path(ds_cfg["root_dir"], root)
    split_file = resolve_path(ds_cfg["split_file"], root)
    modality = ds_cfg["modality"]

    with open(split_file, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    items: List[Dict[str, Any]] = manifest["splits"][args.split]
    if args.max_samples > 0:
        items = items[: args.max_samples]

    rows: List[Dict[str, Any]] = []
    for item in tqdm(items, desc=f"[{args.dataset}/{args.split}] Artifacts"):
        img = cv2.imread(str(ds_root / item["image"]), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(ds_root / item["mask"]), cv2.IMREAD_GRAYSCALE)
        if img is None or mask is None:
            continue
        mask_bin = (mask > 127).astype(np.uint8)
        scores = compute_artifact_scores(img, mask_bin, modality=modality)
        rows.append({"id": item["id"], "has_mask": int(mask_bin.sum() > 0), **scores})

    df = pd.DataFrame(rows)
    out_csv = root / "outputs" / "artifacts" / f"{args.dataset}_{args.split}_artifacts.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)

    print(f"\nSaved artifact scores -> {out_csv} ({len(df)} samples)")
    print(df.drop(columns=["id"]).describe().round(4))


if __name__ == "__main__":
    main()
