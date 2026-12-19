"""Train supervised 2D U-Net baseline (1%/5%/10%/20% or 100%) and save best checkpoint."""

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.seg_dataset import SegmentationDataset
from src.evaluation.metrics import compute_binary_metrics
from src.ssl.unet import UNet
from src.utils.config import load_yaml, resolve_path


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def bce_dice_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    bce = nn.functional.binary_cross_entropy_with_logits(logits, targets)
    probs = torch.sigmoid(logits)
    inter = (probs * targets).sum(dim=(2, 3))
    denom = probs.sum(dim=(2, 3)) + targets.sum(dim=(2, 3))
    dice_loss = 1.0 - ((2.0 * inter + 1e-6) / (denom + 1e-6)).mean()
    return 0.5 * bce + 0.5 * dice_loss


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    all_logits, all_targets = [], []
    for images, masks, _ in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images).cpu()
        all_logits.append(logits)
        all_targets.append(masks)
    return compute_binary_metrics(torch.cat(all_logits, dim=0), torch.cat(all_targets, dim=0))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train supervised U-Net baseline.")
    parser.add_argument("--dataset", choices=["ultrasound_nerve", "kvasir_seg"], required=True)
    parser.add_argument("--ratio", type=float, default=0.05, help="Labeled ratio (0.01, 0.05, 0.10, 0.20, or 1.0)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    args = parser.parse_args()

    set_seed(args.seed)
    root = args.project_root.resolve()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds_cfg = load_yaml(root / "configs" / "datasets" / f"{args.dataset}.yaml")["dataset"]
    ds_root = resolve_path(ds_cfg["root_dir"], root)
    split_file = resolve_path(ds_cfg["split_file"], root)

    subset = None if args.ratio >= 1.0 else "labeled"
    train_ds = SegmentationDataset(
        ds_root, split_file, split="train", img_size=args.img_size,
        seed=args.seed, labeled_ratio=args.ratio, subset=subset,
    )
    val_ds = SegmentationDataset(ds_root, split_file, split="val", img_size=args.img_size)
    test_ds = SegmentationDataset(ds_root, split_file, split="test", img_size=args.img_size)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    print(f"[{args.dataset}] ratio={args.ratio} seed={args.seed} | train={len(train_ds)} val={len(val_ds)} test={len(test_ds)} | device={device}")

    model = UNet(in_channels=3, out_channels=1, base_channels=32).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    tag = f"unet_sup_{args.dataset}_{int(args.ratio * 100)}pct_seed{args.seed}"
    ckpt_path = root / "checkpoints" / f"{tag}.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    best_val_dice = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for images, masks, _ in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False):
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            optimizer.zero_grad()
            loss = bce_dice_loss(model(images), masks)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * images.size(0)
        scheduler.step()

        val_metrics = evaluate(model, val_loader, device)
        avg_loss = total_loss / max(1, len(train_ds))
        print(f"Epoch {epoch:02d} | loss={avg_loss:.4f} | val_dice={val_metrics['dice']:.4f} | val_iou={val_metrics['iou']:.4f}")

        if val_metrics["dice"] > best_val_dice:
            best_val_dice = val_metrics["dice"]
            torch.save(model.state_dict(), ckpt_path)

    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    test_metrics = evaluate(model, test_loader, device)
    print(f"Test results ({tag}): {test_metrics}")

    metrics_out = root / "outputs" / "metrics" / f"{tag}.json"
    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_out, "w", encoding="utf-8") as f:
        json.dump({"tag": tag, "best_val_dice": best_val_dice, "test": test_metrics}, f, indent=2)


if __name__ == "__main__":
    main()
