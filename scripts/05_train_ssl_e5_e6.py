"""Run E5: Semi-supervised training (Mean Teacher / UniMatch) with artifact-aware filter."""

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.seg_dataset import SegmentationDataset, build_transforms
from src.evaluation.metrics import compute_binary_metrics
from src.filtering.artifact_filter import ArtifactAwareFilter
from src.ssl.trainers import MeanTeacherTrainer, UniMatchTrainer
from src.ssl.unet import UNet
from src.utils.config import load_yaml, resolve_path


class PseudoLabelDataset(Dataset):
    """Unlabeled images paired with offline SAM pseudo-labels and filter weights."""

    def __init__(
        self,
        ds_root: Path,
        pseudo_dir: Path,
        meta_df: pd.DataFrame,
        weights: np.ndarray,
        img_size: int = 256,
    ) -> None:
        self.ds_root = ds_root
        self.pseudo_dir = pseudo_dir
        self.rows = meta_df.reset_index(drop=True)
        self.weights = weights.astype(np.float32)
        self.transform = build_transforms(img_size=img_size, is_train=True)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows.iloc[idx]
        img = cv2.imread(str(self.ds_root / row["image"]), cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        pmask = cv2.imread(str(self.pseudo_dir / row["pseudo_mask"]), cv2.IMREAD_GRAYSCALE)
        pmask_bin = (pmask > 127).astype(np.float32)
        aug = self.transform(image=img, mask=pmask_bin)
        img_t = torch.from_numpy(aug["image"].transpose(2, 0, 1)).float()
        mask_t = torch.from_numpy(aug["mask"]).unsqueeze(0).float()
        return img_t, mask_t, torch.tensor(self.weights[idx], dtype=torch.float32)


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    logits_all, targets_all = [], []
    for imgs, masks, _ in loader:
        logits_all.append(model(imgs.to(device, non_blocking=True)).cpu())
        targets_all.append(masks)
    return compute_binary_metrics(torch.cat(logits_all, dim=0), torch.cat(targets_all, dim=0))


def main() -> None:
    parser = argparse.ArgumentParser(description="E5: SSL training with artifact-aware filter.")
    parser.add_argument("--dataset", choices=["ultrasound_nerve", "kvasir_seg"], required=True)
    parser.add_argument("--framework", choices=["mean_teacher", "unimatch"], default="mean_teacher")
    parser.add_argument("--pseudo-dir", type=Path, required=True)
    parser.add_argument("--e1-e2-csv", type=Path, required=True)
    parser.add_argument("--ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument("--use-filter", action="store_true", help="Enable artifact-aware weighting")
    parser.add_argument("--save-preds", action="store_true", help="Save qualitative test prediction overlays under outputs/ssl_preds/")
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    root = args.project_root.resolve()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds_cfg = load_yaml(root / "configs" / "datasets" / f"{args.dataset}.yaml")
    ds_root = resolve_path(ds_cfg["dataset"]["root_dir"], root)
    split_file = resolve_path(ds_cfg["dataset"]["split_file"], root)
    artifact_cols = ds_cfg["artifacts"]

    e5_cfg = load_yaml(root / "configs" / "experiments" / "e5_ssl_training.yaml")["filter"]
    pseudo_dir = resolve_path(str(args.pseudo_dir), root)
    meta_df = pd.read_csv(pseudo_dir / "metadata.csv")
    e12_df = pd.read_csv(resolve_path(str(args.e1_e2_csv), root))
    merged = meta_df.merge(e12_df[["id", "pseudo_dice", *artifact_cols]], on="id", how="inner")

    with open(split_file, "r", encoding="utf-8") as f:
        subsets = json.load(f)["ssl_subsets"][str(args.seed)][f"{int(args.ratio * 100)}pct"]
    labeled_ids = set(subsets["labeled"])

    train_e12 = merged[merged["id"].isin(labeled_ids)]
    unsup_df = merged[~merged["id"].isin(labeled_ids)]

    if args.use_filter and len(train_e12) >= 5:
        feat_cols = artifact_cols + ["consistency_iou", "entropy"]
        flt = ArtifactAwareFilter(feat_cols, model_type=e5_cfg["model_type"], seed=args.seed)
        y_good = (train_e12["pseudo_dice"].values >= e5_cfg["dice_quality_threshold"]).astype(int)
        flt.fit(train_e12[feat_cols].values, y_good)
        weights = flt.predict_confidence(unsup_df[feat_cols].values)
    else:
        weights = np.ones(len(unsup_df), dtype=np.float32)

    sup_ds = SegmentationDataset(
        ds_root, split_file, split="train", img_size=args.img_size,
        seed=args.seed, labeled_ratio=args.ratio, subset="labeled",
    )
    unsup_ds = PseudoLabelDataset(ds_root, pseudo_dir, unsup_df, weights, img_size=args.img_size)
    val_ds = SegmentationDataset(ds_root, split_file, split="val", img_size=args.img_size)
    test_ds = SegmentationDataset(ds_root, split_file, split="test", img_size=args.img_size)

    sup_loader = DataLoader(sup_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
    unsup_loader = DataLoader(unsup_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    model = UNet(in_channels=3, out_channels=1, base_channels=32).to(device)
    trainer = (
        MeanTeacherTrainer(model) if args.framework == "mean_teacher" else UniMatchTrainer(model)
    )

    flt_tag = "filtered" if args.use_filter else "unfiltered"
    tag = f"{args.framework}_{flt_tag}_{args.dataset}_{int(args.ratio * 100)}pct_seed{args.seed}"
    ckpt_path = root / "checkpoints" / f"{tag}.pt"
    best_val_dice = -1.0

    for epoch in range(1, args.epochs + 1):
        sup_iter = iter(sup_loader)
        for x_u, y_sam, w_u in tqdm(unsup_loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False):
            try:
                x_l, y_l, _ = next(sup_iter)
            except StopIteration:
                sup_iter = iter(sup_loader)
                x_l, y_l, _ = next(sup_iter)
            trainer.train_step(
                x_l.to(device), y_l.to(device),
                x_u.to(device), y_sam.to(device), w_u.to(device),
            )
        val_m = evaluate(model, val_loader, device)
        print(f"Epoch {epoch:02d} | val_dice={val_m['dice']:.4f} | val_iou={val_m['iou']:.4f}")
        if val_m["dice"] > best_val_dice:
            best_val_dice = val_m["dice"]
            torch.save(model.state_dict(), ckpt_path)

    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    test_m = evaluate(model, test_loader, device)
    print(f"Test ({tag}): {test_m}")

    if args.save_preds:
        pred_dir = root / "outputs" / "ssl_preds" / tag
        pred_dir.mkdir(parents=True, exist_ok=True)
        model.eval()
        saved_count = 0
        with torch.no_grad():
            for imgs, masks, ids in test_loader:
                probs = torch.sigmoid(model(imgs.to(device, non_blocking=True))).cpu().numpy()
                for b in range(len(ids)):
                    if saved_count >= 12:
                        break
                    pred_bin = (probs[b, 0] >= 0.5).astype(np.uint8) * 255
                    cv2.imwrite(str(pred_dir / f"{ids[b]}.png"), pred_bin)
                    saved_count += 1
                if saved_count >= 12:
                    break
        print(f"Saved {saved_count} sample test masks -> {pred_dir}")

    out_path = root / "outputs" / "metrics" / f"{tag}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"tag": tag, "best_val_dice": best_val_dice, "test": test_m}, f, indent=2)


if __name__ == "__main__":
    main()
