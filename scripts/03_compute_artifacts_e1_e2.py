"""Run E1 (error taxonomy) & E2 (artifact-error correlation + decision gate)."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.artifacts.scorer import compute_artifact_scores
from src.evaluation.error_taxonomy import classify_pseudo_label_error
from src.utils.config import load_yaml, resolve_path


def main() -> None:
    parser = argparse.ArgumentParser(description="E1-E2: Error taxonomy & artifact correlation.")
    parser.add_argument("--dataset", choices=["ultrasound_nerve", "kvasir_seg"], required=True)
    parser.add_argument("--pseudo-dir", type=Path, required=True, help="Dir containing metadata.csv & masks/")
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    args = parser.parse_args()

    root = args.project_root.resolve()
    ds_cfg = load_yaml(root / "configs" / "datasets" / f"{args.dataset}.yaml")["dataset"]
    ds_root = resolve_path(ds_cfg["root_dir"], root)
    modality = ds_cfg["modality"]

    e_cfg = load_yaml(root / "configs" / "experiments" / "e1_e2_artifact_analysis.yaml")
    min_r = e_cfg["decision_gate"]["min_correlation_r"]
    max_p = e_cfg["decision_gate"]["max_p_value"]

    pseudo_dir = resolve_path(str(args.pseudo_dir), root)
    meta = pd.read_csv(pseudo_dir / "metadata.csv")

    rows: List[Dict[str, Any]] = []
    for _, row in tqdm(meta.iterrows(), total=len(meta), desc=f"E1-E2 ({args.dataset})"):
        img = cv2.imread(str(ds_root / row["image"]), cv2.IMREAD_COLOR)
        gt = cv2.imread(str(ds_root / row["gt_mask"]), cv2.IMREAD_GRAYSCALE)
        pred = cv2.imread(str(pseudo_dir / row["pseudo_mask"]), cv2.IMREAD_GRAYSCALE)
        if img is None or gt is None or pred is None:
            continue

        gt_bin = (gt > 127).astype(np.uint8)
        pred_bin = (pred > 127).astype(np.uint8)

        err_info = classify_pseudo_label_error(pred_bin, gt_bin)
        art_scores = compute_artifact_scores(img, pred_bin, modality=modality)

        rows.append(
            {
                "id": row["id"],
                "consistency_iou": row["consistency_iou"],
                "entropy": row["entropy"],
                "sam_iou_pred": row["sam_iou_pred"],
                "pseudo_error": 1.0 - err_info["pseudo_dice"],
                **err_info,
                **art_scores,
            }
        )

    df = pd.DataFrame(rows)
    out_dir = root / "outputs" / "e1_e2"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{args.dataset}_e1_e2.csv", index=False)

    # E1 summary
    taxonomy_counts = df["error_type"].value_counts().to_dict()
    print(f"\n[E1] Error Taxonomy ({args.dataset}, n={len(df)}): {taxonomy_counts}")
    print(f"[E1] Mean Pseudo Dice: {df['pseudo_dice'].mean():.4f} | Mean SAM IoU Pred: {df['sam_iou_pred'].mean():.4f}")

    # E2 correlation with pseudo_error
    artifact_cols = [c for c in df.columns if c in {
        "speckle", "acoustic_shadow", "blurred_boundary",
        "specular_highlight", "motion_blur", "low_contrast",
        "consistency_iou", "entropy",
    }]
    correlations: Dict[str, Dict[str, float]] = {}
    gate_passed = False

    print("\n[E2] Correlation with pseudo_error (1 - Dice):")
    for col in artifact_cols:
        if df[col].nunique() <= 1:
            continue
        sp_r, sp_p = spearmanr(df[col], df["pseudo_error"])
        pe_r, pe_p = pearsonr(df[col], df["pseudo_error"])
        correlations[col] = {
            "spearman_r": float(sp_r),
            "spearman_p": float(sp_p),
            "pearson_r": float(pe_r),
            "pearson_p": float(pe_p),
        }
        print(f"  {col:20s} | spearman r={sp_r:+.4f} (p={sp_p:.2e}) | pearson r={pe_r:+.4f} (p={pe_p:.2e})")
        if col not in {"consistency_iou", "entropy"} and abs(sp_r) >= min_r and sp_p <= max_p:
            gate_passed = True

    summary = {
        "dataset": args.dataset,
        "n_samples": len(df),
        "mean_pseudo_dice": float(df["pseudo_dice"].mean()),
        "mean_sam_iou_pred": float(df["sam_iou_pred"].mean()),
        "error_taxonomy": taxonomy_counts,
        "correlations": correlations,
        "decision_gate": {
            "min_r": min_r,
            "max_p": max_p,
            "passed": gate_passed,
        },
    }
    summary_path = out_dir / f"{args.dataset}_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[Decision Gate] Passed = {gate_passed} (min |r|>={min_r}, p<={max_p}) | Saved -> {summary_path}")


if __name__ == "__main__":
    main()
