"""Generate publication-ready figures (300 DPI PNG) and Markdown tables for the paper.

Automatically detects available outputs under ``outputs/`` and skips any figure
whose upstream results have not been generated yet. Re-run this script after
completing each experiment stage (E1-E2, E3-E4, E5-E6).
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import load_yaml, resolve_path

# Consistent clean publication styling
plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
    }
)

PRETTY_LABELS: Dict[str, str] = {
    "speckle": "Speckle",
    "acoustic_shadow": "Acoustic Shadow",
    "blurred_boundary": "Blurred Boundary",
    "specular_highlight": "Specular Highlight",
    "motion_blur": "Motion Blur",
    "low_contrast": "Low Contrast",
    "consistency_iou": "Consistency IoU",
    "entropy": "Entropy",
    "good": "Good",
    "boundary_shift": "Boundary Shift",
    "over_segment": "Over-segment",
    "under_segment": "Under-segment",
    "wrong_object": "Wrong Object",
    "missed": "Missed",
    "sam_confidence_baseline": "SAM IoU Pred",
    "artifacts_only": "Artifacts Only",
    "uncertainty_only": "Uncertainty Only",
    "consistency_only": "Consistency Only",
    "combined_artifact_aware": "Artifact-Aware (Ours)",
}


def _pretty(name: str) -> str:
    return PRETTY_LABELS.get(name, name.replace("_", " ").title())


def plot_artifact_distributions(root: Path, out_dir: Path) -> List[str]:
    """Fig 1: Artifact score distributions per dataset."""
    saved: List[str] = []
    files = sorted((root / "outputs" / "artifacts").glob("*_train_artifacts.csv"))
    if not files:
        return saved

    for csv_path in files:
        ds_name = csv_path.stem.replace("_train_artifacts", "")
        df = pd.read_csv(csv_path)
        num_cols = [
            c
            for c in df.columns
            if c
            in {
                "speckle",
                "acoustic_shadow",
                "blurred_boundary",
                "specular_highlight",
                "motion_blur",
                "low_contrast",
            }
        ]
        if not num_cols:
            continue

        fig, axes = plt.subplots(1, len(num_cols), figsize=(4.0 * len(num_cols), 3.3))
        if len(num_cols) == 1:
            axes = [axes]
        palette = ["#2b6cb0", "#c05621", "#2f855a"]
        for ax, col, color in zip(axes, num_cols, palette):
            vals = df[col].dropna().values
            ax.hist(vals, bins=25, color=color, alpha=0.82, edgecolor="white", linewidth=0.6)
            ax.axvline(np.mean(vals), color="#1a202c", linestyle="--", linewidth=1.2, label=f"Mean={np.mean(vals):.3f}")
            ax.set_title(_pretty(col))
            ax.set_xlabel("Score")
            ax.set_ylabel("Count")
            ax.legend(fontsize=8)

        fig.suptitle(f"Artifact Score Distribution — {ds_name} (n={len(df)})", y=1.03, fontweight="bold")
        fig.tight_layout()
        out_path = out_dir / f"fig1_artifact_dist_{ds_name}.png"
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        saved.append(str(out_path))
    return saved


def plot_e1_error_taxonomy(root: Path, out_dir: Path) -> List[str]:
    """Fig 2: Error taxonomy counts + SAM overconfidence (IoU pred vs actual Dice)."""
    saved: List[str] = []
    files = sorted((root / "outputs" / "e1_e2").glob("*_e1_e2.csv"))
    for csv_path in files:
        ds_name = csv_path.stem.replace("_e1_e2", "")
        df = pd.read_csv(csv_path)
        if df.empty:
            continue

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.8))

        # Left: error taxonomy bar chart
        counts = df["error_type"].value_counts()
        labels = [_pretty(k) for k in counts.index]
        colors = ["#2f855a" if k == "good" else "#d97706" if k == "boundary_shift" else "#c53030" for k in counts.index]
        bars = ax1.bar(labels, counts.values, color=colors, edgecolor="white", linewidth=0.8)
        for bar, val in zip(bars, counts.values):
            pct = 100.0 * val / len(df)
            ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.15, f"{val}\n({pct:.0f}%)", ha="center", va="bottom", fontsize=8)
        ax1.set_title(f"E1: Error Taxonomy ({ds_name}, n={len(df)})")
        ax1.set_ylabel("Number of Pseudo-Labels")
        ax1.tick_params(axis="x", rotation=18)

        # Right: SAM predicted IoU vs actual pseudo-label Dice
        sc = ax2.scatter(
            df["sam_iou_pred"],
            df["pseudo_dice"],
            c=df["consistency_iou"],
            cmap="viridis",
            s=55,
            alpha=0.85,
            edgecolors="#1a202c",
            linewidths=0.4,
        )
        ax2.plot([0, 1], [0, 1], "--", color="#718096", linewidth=1.0, label="Perfect calibration")
        ax2.set_xlim(-0.02, 1.02)
        ax2.set_ylim(-0.02, 1.02)
        ax2.set_xlabel("SAM Predicted IoU")
        ax2.set_ylabel("Actual Pseudo-Label Dice")
        ax2.set_title("SAM Confidence vs. Actual Quality")
        ax2.legend(loc="upper left", fontsize=8)
        cbar = fig.colorbar(sc, ax=ax2)
        cbar.set_label("Consistency IoU", fontsize=8)

        fig.tight_layout()
        out_path = out_dir / f"fig2_e1_taxonomy_{ds_name}.png"
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        saved.append(str(out_path))
    return saved


def plot_e2_correlations(root: Path, out_dir: Path) -> List[str]:
    """Fig 3: Spearman correlation with pseudo_error (1 - Dice)."""
    saved: List[str] = []
    files = sorted((root / "outputs" / "e1_e2").glob("*_summary.json"))
    for json_path in files:
        with open(json_path, "r", encoding="utf-8") as f:
            summary = json.load(f)
        ds_name = summary.get("dataset", json_path.stem.replace("_summary", ""))
        corrs = summary.get("correlations", {})
        if not corrs:
            continue

        items = sorted(corrs.items(), key=lambda kv: kv[1]["spearman_r"])
        names = [_pretty(k) for k, _ in items]
        rs = [v["spearman_r"] for _, v in items]
        ps = [v["spearman_p"] for _, v in items]
        colors = ["#2b6cb0" if r < 0 else "#c53030" for r in rs]

        fig, ax = plt.subplots(figsize=(7.2, max(3.2, 0.58 * len(names) + 1.2)))
        y_pos = np.arange(len(names))
        ax.barh(y_pos, rs, color=colors, alpha=0.85, edgecolor="white")
        ax.axvline(0.0, color="#1a202c", linewidth=0.9)

        for y, r, p in zip(y_pos, rs, ps):
            stars = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
            offset = 0.02 if r >= 0 else -0.02
            ha = "left" if r >= 0 else "right"
            ax.text(r + offset, y, f"{r:+.3f}{stars} (p={p:.3f})", va="center", ha=ha, fontsize=8)

        ax.set_yticks(y_pos)
        ax.set_yticklabels(names)
        ax.set_xlim(-1.05, 1.05)
        ax.set_xlabel("Spearman r with Pseudo-Label Error (1 − Dice)")
        gate = summary.get("decision_gate", {}).get("passed", False)
        ax.set_title(f"E2: Artifact–Error Correlation — {ds_name} (n={summary.get('n_samples', '?')}, Gate={'PASS' if gate else 'FAIL'})")

        fig.tight_layout()
        out_path = out_dir / f"fig3_e2_correlations_{ds_name}.png"
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        saved.append(str(out_path))
    return saved


def plot_e3_e4_ablation(root: Path, out_dir: Path) -> List[str]:
    """Fig 4: Filter comparison at matched retention + feature importance."""
    saved: List[str] = []
    files = sorted((root / "outputs" / "e3_e4").glob("*.json"))
    for json_path in files:
        tag = json_path.stem
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        results = data.get("results", {})
        imps = data.get("feature_importances", {})
        if not results:
            continue

        methods = list(results.keys())
        ret_keys = [k for k in ["dice@30pct", "dice@50pct", "dice@70pct"] if k in results[methods[0]]]
        if not ret_keys:
            continue

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 3.9), gridspec_kw={"width_ratios": [1.45, 1.0]})
        x = np.arange(len(ret_keys))
        width = 0.78 / max(1, len(methods))
        palette = ["#a0aec0", "#dd6b20", "#805ad5", "#3182ce", "#2f855a"]

        for idx, m in enumerate(methods):
            vals = [results[m][k] for k in ret_keys]
            ax1.bar(
                x + (idx - (len(methods) - 1) / 2) * width,
                vals,
                width=width * 0.92,
                color=palette[idx % len(palette)],
                label=_pretty(m),
            )
        ax1.set_xticks(x)
        ax1.set_xticklabels([k.replace("dice@", "Top ").replace("pct", "%") for k in ret_keys])
        ax1.set_ylabel("Mean Pseudo-Label Dice")
        ax1.set_title(f"E3–E4: Filter Retention Curves ({tag})")
        ax1.legend(fontsize=7.5, loc="best")

        if imps:
            sorted_imps = sorted(imps.items(), key=lambda kv: kv[1])
            f_names = [_pretty(k) for k, _ in sorted_imps]
            f_vals = [v for _, v in sorted_imps]
            f_colors = ["#2f855a" if v >= 0 else "#c53030" for v in f_vals]
            ax2.barh(f_names, f_vals, color=f_colors, alpha=0.85)
            ax2.axvline(0.0, color="#1a202c", linewidth=0.9)
            ax2.set_xlabel("Model Weight / Importance")
            ax2.set_title("Filter Feature Weights")
        else:
            ax2.axis("off")

        fig.tight_layout()
        out_path = out_dir / f"fig4_e3_e4_{tag}.png"
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        saved.append(str(out_path))
    return saved


def _overlay_mask(img_rgb: np.ndarray, mask_bin: np.ndarray, color: tuple, alpha: float = 0.42) -> np.ndarray:
    out = img_rgb.astype(np.float32).copy()
    m = mask_bin > 0
    for c in range(3):
        out[..., c] = np.where(m, out[..., c] * (1.0 - alpha) + color[c] * alpha, out[..., c])
    return np.clip(out, 0, 255).astype(np.uint8)


def _error_map(img_rgb: np.ndarray, pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    out = img_rgb.astype(np.float32).copy()
    tp = (pred > 0) & (gt > 0)
    fp = (pred > 0) & (gt == 0)
    fn = (pred == 0) & (gt > 0)
    alpha = 0.55
    for mask, color in [(tp, (46, 204, 113)), (fp, (231, 76, 60)), (fn, (52, 152, 219))]:
        for c in range(3):
            out[..., c] = np.where(mask, out[..., c] * (1.0 - alpha) + color[c] * alpha, out[..., c])
    return np.clip(out, 0, 255).astype(np.uint8)


def plot_qualitative_panel(root: Path, out_dir: Path, max_rows: int = 4) -> List[str]:
    """Fig 5: Qualitative panel (Image | GT | SAM Pseudo-Label | Error Map TP/FP/FN)."""
    saved: List[str] = []
    for ds_name in ["kvasir_seg", "ultrasound_nerve"]:
        e12_csv = root / "outputs" / "e1_e2" / f"{ds_name}_e1_e2.csv"
        pseudo_dir = root / "outputs" / "pseudo_labels" / ds_name / "sam_vit_b"
        meta_csv = pseudo_dir / "metadata.csv"
        if not (e12_csv.exists() and meta_csv.exists()):
            continue

        ds_cfg = load_yaml(root / "configs" / "datasets" / f"{ds_name}.yaml")["dataset"]
        ds_root = resolve_path(ds_cfg["root_dir"], root)
        e12 = pd.read_csv(e12_csv)
        meta = pd.read_csv(meta_csv)
        merged = e12.merge(meta[["id", "image", "gt_mask", "pseudo_mask"]], on="id", how="inner")
        if merged.empty:
            continue

        # Pick 1 best representative per error type (prioritize diverse categories)
        preferred = ["good", "boundary_shift", "over_segment", "wrong_object", "under_segment"]
        chosen_rows = []
        for err_t in preferred:
            sub = merged[merged["error_type"] == err_t]
            if not sub.empty:
                chosen_rows.append(sub.sort_values("pseudo_dice", ascending=False).iloc[0])
            if len(chosen_rows) >= max_rows:
                break
        if not chosen_rows:
            continue

        n_rows = len(chosen_rows)
        fig, axes = plt.subplots(n_rows, 4, figsize=(11.5, 2.75 * n_rows))
        if n_rows == 1:
            axes = np.expand_dims(axes, axis=0)

        col_titles = ["Input Image", "Ground Truth", "SAM Pseudo-Label", "Error Map (TP/FP/FN)"]
        for c_idx, title in enumerate(col_titles):
            axes[0, c_idx].set_title(title, fontsize=10, fontweight="bold")

        for r_idx, row in enumerate(chosen_rows):
            img_bgr = cv2.imread(str(ds_root / row["image"]), cv2.IMREAD_COLOR)
            gt = cv2.imread(str(ds_root / row["gt_mask"]), cv2.IMREAD_GRAYSCALE)
            pred = cv2.imread(str(pseudo_dir / row["pseudo_mask"]), cv2.IMREAD_GRAYSCALE)
            if img_bgr is None or gt is None or pred is None:
                continue
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            gt_bin = (gt > 127).astype(np.uint8)
            pred_bin = (pred > 127).astype(np.uint8)

            panels = [
                img_rgb,
                _overlay_mask(img_rgb, gt_bin, (46, 204, 113)),
                _overlay_mask(img_rgb, pred_bin, (243, 156, 18)),
                _error_map(img_rgb, pred_bin, gt_bin),
            ]
            for c_idx, p_img in enumerate(panels):
                axes[r_idx, c_idx].imshow(p_img)
                axes[r_idx, c_idx].set_xticks([])
                axes[r_idx, c_idx].set_yticks([])
            axes[r_idx, 0].set_ylabel(
                f"{_pretty(row['error_type'])}\nDice={row['pseudo_dice']:.2f}\nIoU*={row['sam_iou_pred']:.2f}",
                fontsize=8.5,
                rotation=0,
                labelpad=48,
                va="center",
            )

        fig.suptitle(
            f"Qualitative Pseudo-Label Examples — {ds_name}  (Green=TP, Red=FP, Blue=FN)",
            y=1.01,
            fontweight="bold",
        )
        fig.tight_layout()
        out_path = out_dir / f"fig5_qualitative_{ds_name}.png"
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        saved.append(str(out_path))
    return saved


def plot_ssl_comparison(root: Path, out_dir: Path) -> List[str]:
    """Fig 6: Test Dice & IoU comparison across all runs in outputs/metrics/*.json."""
    saved: List[str] = []
    files = sorted((root / "outputs" / "metrics").glob("*.json"))
    if not files:
        return saved

    rows = []
    for fpath in files:
        with open(fpath, "r", encoding="utf-8") as f:
            d = json.load(f)
        test_m = d.get("test", {})
        rows.append(
            {
                "tag": d.get("tag", fpath.stem),
                "best_val_dice": float(d.get("best_val_dice", np.nan)),
                "test_dice": float(test_m.get("dice", np.nan)),
                "test_iou": float(test_m.get("iou", np.nan)),
            }
        )
    df = pd.DataFrame(rows).sort_values("test_dice", ascending=True)

    fig, ax = plt.subplots(figsize=(8.6, max(3.0, 0.55 * len(df) + 1.4)))
    y = np.arange(len(df))
    h = 0.36
    ax.barh(y + h / 2, df["test_dice"], height=h, color="#2b6cb0", label="Test Dice")
    ax.barh(y - h / 2, df["test_iou"], height=h, color="#38a169", label="Test IoU")
    for yi, dice, iou in zip(y, df["test_dice"], df["test_iou"]):
        ax.text(dice + 0.01, yi + h / 2, f"{dice:.3f}", va="center", fontsize=8)
        ax.text(iou + 0.01, yi - h / 2, f"{iou:.3f}", va="center", fontsize=8)

    ax.set_yticks(y)
    ax.set_yticklabels(df["tag"], fontsize=8.5)
    ax.set_xlim(0.0, min(1.05, max(0.6, float(df["test_dice"].max()) + 0.12)))
    ax.set_xlabel("Score")
    ax.set_title("Model Performance Comparison (Test Set)")
    ax.legend(loc="lower right")

    fig.tight_layout()
    out_path = out_dir / "fig6_ssl_comparison.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(out_path))
    return saved


def write_summary_tables(root: Path, out_dir: Path) -> str:
    """Export clean Markdown tables ready for paper drafting."""
    lines: List[str] = ["# Paper Summary Tables", ""]

    # E1-E2 summaries
    e12_files = sorted((root / "outputs" / "e1_e2").glob("*_summary.json"))
    if e12_files:
        lines.append("## E1–E2: Pseudo-Label Quality & Decision Gate")
        lines.append("| Dataset | n | Mean Pseudo Dice | Mean SAM IoU Pred | Gate Passed |")
        lines.append("| :--- | ---: | ---: | ---: | :--- |")
        for fp in e12_files:
            d = json.loads(fp.read_text(encoding="utf-8"))
            lines.append(
                f"| {d['dataset']} | {d['n_samples']} | {d['mean_pseudo_dice']:.4f} | "
                f"{d['mean_sam_iou_pred']:.4f} | {d['decision_gate']['passed']} |"
            )
        lines.append("")

    # E3-E4 summaries
    e34_files = sorted((root / "outputs" / "e3_e4").glob("*.json"))
    if e34_files:
        lines.append("## E3–E4: Filter Comparison & Ablation")
        for fp in e34_files:
            d = json.loads(fp.read_text(encoding="utf-8"))
            lines.append(f"### `{fp.stem}`")
            lines.append("| Method | ECE | Dice@30% | Dice@50% | Dice@70% |")
            lines.append("| :--- | ---: | ---: | ---: | ---: |")
            for m, v in d.get("results", {}).items():
                lines.append(
                    f"| {_pretty(m)} | {v.get('ece', float('nan')):.4f} | "
                    f"{v.get('dice@30pct', float('nan')):.4f} | "
                    f"{v.get('dice@50pct', float('nan')):.4f} | "
                    f"{v.get('dice@70pct', float('nan')):.4f} |"
                )
            lines.append("")

    # E5-E6 metrics
    m_files = sorted((root / "outputs" / "metrics").glob("*.json"))
    if m_files:
        lines.append("## E5–E6: Segmentation Results (Test Set)")
        lines.append("| Run Tag | Best Val Dice | Test Dice | Test IoU |")
        lines.append("| :--- | ---: | ---: | ---: |")
        for fp in m_files:
            d = json.loads(fp.read_text(encoding="utf-8"))
            t = d.get("test", {})
            lines.append(
                f"| `{d.get('tag', fp.stem)}` | {d.get('best_val_dice', float('nan')):.4f} | "
                f"{t.get('dice', float('nan')):.4f} | {t.get('iou', float('nan')):.4f} |"
            )
        lines.append("")

    out_path = out_dir / "summary_tables.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return str(out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate publication figures & tables.")
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/figures"))
    args = parser.parse_args()

    root = args.project_root.resolve()
    out_dir = resolve_path(str(args.out_dir), root)
    out_dir.mkdir(parents=True, exist_ok=True)

    generated: List[str] = []
    generated.extend(plot_artifact_distributions(root, out_dir))
    generated.extend(plot_e1_error_taxonomy(root, out_dir))
    generated.extend(plot_e2_correlations(root, out_dir))
    generated.extend(plot_e3_e4_ablation(root, out_dir))
    generated.extend(plot_qualitative_panel(root, out_dir))
    generated.extend(plot_ssl_comparison(root, out_dir))
    table_path = write_summary_tables(root, out_dir)

    print(f"[Figures] Saved {len(generated)} figures -> {out_dir}")
    for p in generated:
        print(f"  - {p}")
    print(f"[Tables] Saved -> {table_path}")


if __name__ == "__main__":
    main()
