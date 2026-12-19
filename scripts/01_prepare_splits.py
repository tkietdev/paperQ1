"""CLI script to inspect datasets, check duplicate hashes, and save fixed splits."""

import argparse
import sys
from pathlib import Path

# Ensure repo root is on sys.path when executed directly (local or Colab)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.prepare_splits import (
    prepare_kvasir_seg,
    prepare_ultrasound_nerve,
    save_split_json,
)
from src.utils.config import load_yaml, resolve_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare leak-free dataset splits.")
    parser.add_argument(
        "--project-root",
        type=Path,
        default=PROJECT_ROOT,
        help="Path to project root (useful on Colab/Drive).",
    )
    args = parser.parse_args()
    root = args.project_root.resolve()

    base_cfg = load_yaml(root / "configs" / "base.yaml")
    ratios = base_cfg["labeled_ratios"]
    seeds = base_cfg["seeds"]

    # 1. Ultrasound Nerve Segmentation
    us_cfg = load_yaml(root / "configs" / "datasets" / "ultrasound_nerve.yaml")
    us_dir = resolve_path(us_cfg["dataset"]["root_dir"], root)
    if us_dir.exists():
        print(f"[Ultrasound Nerve] Inspecting {us_dir} ...")
        us_manifest = prepare_ultrasound_nerve(us_dir, ratios=ratios, seeds=seeds)
        us_out = resolve_path(us_cfg["dataset"]["split_file"], root)
        save_split_json(us_manifest, us_out)
        print(f"  Stats: {us_manifest['stats']}")
        print(f"  Saved splits -> {us_out}")
    else:
        print(f"[Ultrasound Nerve] Skipped (not found at {us_dir})")

    # 2. Kvasir-SEG
    kv_cfg = load_yaml(root / "configs" / "datasets" / "kvasir_seg.yaml")
    kv_dir = resolve_path(kv_cfg["dataset"]["root_dir"], root)
    if kv_dir.exists():
        print(f"[Kvasir-SEG] Inspecting {kv_dir} ...")
        c = kv_cfg["dataset"]["counts"]
        kv_manifest = prepare_kvasir_seg(
            kv_dir,
            ratios=ratios,
            seeds=seeds,
            counts=(c["train"], c["val"], c["test"]),
        )
        kv_out = resolve_path(kv_cfg["dataset"]["split_file"], root)
        save_split_json(kv_manifest, kv_out)
        print(f"  Stats: {kv_manifest['stats']}")
        print(f"  Saved splits -> {kv_out}")
    else:
        print(f"[Kvasir-SEG] Skipped (not found at {kv_dir})")


if __name__ == "__main__":
    main()
