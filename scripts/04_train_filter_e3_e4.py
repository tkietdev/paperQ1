"""Run E3 (filter vs baselines at matched retention) & E4 (feature ablation)."""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.filtering.artifact_filter import ArtifactAwareFilter
from src.utils.config import load_yaml, resolve_path


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error for binary pseudo-label quality prediction."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(probs)
    for i in range(n_bins):
        mask = (probs >= bins[i]) & (probs < bins[i + 1] if i < n_bins - 1 else probs <= bins[i + 1])
        if not np.any(mask):
            continue
        acc = float(np.mean(labels[mask]))
        conf = float(np.mean(probs[mask]))
        ece += (np.sum(mask) / max(1, n)) * abs(acc - conf)
    return float(ece)


def eval_at_retention(
    scores: np.ndarray,
    dices: np.ndarray,
    y_good: np.ndarray,
    retention_rates: List[float],
) -> Dict[str, float]:
    """Compute mean pseudo-label Dice at fixed retention rates + ECE."""
    n = len(scores)
    order = np.argsort(-scores)
    res: Dict[str, float] = {"ece": compute_ece(np.clip(scores, 0.0, 1.0), y_good)}
    for r in retention_rates:
        k = max(1, int(round(n * r)))
        res[f"dice@{int(r * 100)}pct"] = float(np.mean(dices[order[:k]]))
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="E3 & E4: Filter evaluation and ablation.")
    parser.add_argument("--dataset", choices=["ultrasound_nerve", "kvasir_seg"], required=True)
    parser.add_argument("--e1-e2-csv", type=Path, required=True, help="CSV output from 03_compute_artifacts_e1_e2.py")
    parser.add_argument("--ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true", help="Allow 50/50 fallback split on small pilot CSVs to smoke-test the pipeline")
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    args = parser.parse_args()

    root = args.project_root.resolve()
    ds_cfg = load_yaml(root / "configs" / "datasets" / f"{args.dataset}.yaml")
    split_file = resolve_path(ds_cfg["dataset"]["split_file"], root)
    artifact_cols: List[str] = ds_cfg["artifacts"]

    e5_cfg = load_yaml(root / "configs" / "experiments" / "e5_ssl_training.yaml")["filter"]
    dice_thresh = e5_cfg["dice_quality_threshold"]
    model_type = e5_cfg["model_type"]

    df = pd.read_csv(resolve_path(str(args.e1_e2_csv), root))
    with open(split_file, "r", encoding="utf-8") as f:
        subsets = json.load(f)["ssl_subsets"][str(args.seed)][f"{int(args.ratio * 100)}pct"]

    labeled_ids = set(subsets["labeled"])
    train_df = df[df["id"].isin(labeled_ids)].copy()
    eval_df = df[~df["id"].isin(labeled_ids)].copy()
    if len(train_df) < 5 or len(eval_df) < 5:
        if not args.dry_run:
            raise ValueError(
                f"Not enough labeled/unlabeled samples in E1-E2 CSV to run E3-E4 "
                f"(found train={len(train_df)}, eval={len(eval_df)}, total={len(df)}). "
                f"Run 02/03 on more samples, or pass --dry-run to smoke-test on this pilot CSV."
            )
        if len(df) < 4:
            raise ValueError(f"CSV has only {len(df)} rows; need at least 4 even for --dry-run.")
        print(
            f"[DRY-RUN] Split intersection too small (train={len(train_df)}, eval={len(eval_df)}). "
            f"Using 50/50 fallback split on {len(df)} pilot rows (DO NOT report these numbers)."
        )
        shuffled = df.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
        mid = len(shuffled) // 2
        train_df = shuffled.iloc[:mid].copy()
        eval_df = shuffled.iloc[mid:].copy()

    y_train = (train_df["pseudo_dice"].values >= dice_thresh).astype(int)
    y_eval = (eval_df["pseudo_dice"].values >= dice_thresh).astype(int)
    if args.dry_run and len(np.unique(y_train)) < 2:
        dice_thresh = float(np.median(df["pseudo_dice"].values))
        print(
            f"[DRY-RUN] Only 1 class in y_train at config threshold; "
            f"falling back to median pseudo_dice={dice_thresh:.4f} for smoke test."
        )
        y_train = (train_df["pseudo_dice"].values >= dice_thresh).astype(int)
        y_eval = (eval_df["pseudo_dice"].values >= dice_thresh).astype(int)
    eval_dices = eval_df["pseudo_dice"].values

    retention_rates = [0.3, 0.5, 0.7]
    ablation_sets = {
        "artifacts_only": artifact_cols,
        "uncertainty_only": ["entropy"],
        "consistency_only": ["consistency_iou"],
        "combined_artifact_aware": artifact_cols + ["consistency_iou", "entropy"],
    }

    results: Dict[str, Dict[str, float]] = {}
    results["sam_confidence_baseline"] = eval_at_retention(
        eval_df["sam_iou_pred"].values, eval_dices, y_eval, retention_rates
    )

    best_importances: Dict[str, float] = {}
    for name, cols in ablation_sets.items():
        flt = ArtifactAwareFilter(feature_cols=cols, model_type=model_type, seed=args.seed)
        flt.fit(train_df[cols].values, y_train)
        conf = flt.predict_confidence(eval_df[cols].values)
        results[name] = eval_at_retention(conf, eval_dices, y_eval, retention_rates)
        if name == "combined_artifact_aware":
            best_importances = flt.feature_importances()

    out_dir = root / "outputs" / "e3_e4"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.dataset}_{int(args.ratio * 100)}pct_seed{args.seed}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"results": results, "feature_importances": best_importances}, f, indent=2)

    print(f"\n[E3-E4] Results ({args.dataset}, labeled={int(args.ratio * 100)}%):")
    for k, v in results.items():
        print(f"  {k:26s} -> {v}")
    print(f"  Feature weights: {best_importances}")
    print(f"  Saved -> {out_path}")


if __name__ == "__main__":
    main()
