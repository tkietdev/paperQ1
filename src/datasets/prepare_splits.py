"""Dataset inspection, duplicate-hash checking, and reproducible split generation."""

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2


def compute_file_md5(path: Path, chunk_size: int = 65536) -> str:
    """Compute MD5 hex digest of a file to detect exact duplicates."""
    hasher = hashlib.md5()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def find_duplicate_hashes(items: List[Dict[str, Any]], root_dir: Path) -> Dict[str, List[str]]:
    """Return mapping of md5 -> list of relative image paths for any duplicate images."""
    hash_map: Dict[str, List[str]] = defaultdict(list)
    for item in items:
        img_path = root_dir / item["image"]
        digest = compute_file_md5(img_path)
        item["md5"] = digest
        hash_map[digest].append(item["image"])
    return {h: paths for h, paths in hash_map.items() if len(paths) > 1}


def sample_ssl_subsets(
    train_items: List[Dict[str, Any]],
    ratios: List[float],
    seeds: List[int],
) -> Dict[str, Dict[str, List[str]]]:
    """Generate labeled/unlabeled image ID lists for each seed and labeled ratio."""
    subsets: Dict[str, Dict[str, List[str]]] = {}
    all_ids = [item["id"] for item in train_items]
    n_total = len(all_ids)

    for seed in seeds:
        rng = random.Random(seed)
        shuffled = list(all_ids)
        rng.shuffle(shuffled)
        seed_key = str(seed)
        subsets[seed_key] = {}
        for ratio in ratios:
            n_labeled = max(1, round(n_total * ratio))
            ratio_key = f"{int(ratio * 100)}pct"
            subsets[seed_key][ratio_key] = {
                "labeled": sorted(shuffled[:n_labeled]),
                "unlabeled": sorted(shuffled[n_labeled:]),
            }
    return subsets


def prepare_ultrasound_nerve(
    dataset_dir: Path,
    ratios: List[float],
    seeds: List[int],
    split_ratios: Tuple[float, float, float] = (0.70, 0.15, 0.15),
    base_seed: int = 42,
) -> Dict[str, Any]:
    """Inspect Ultrasound Nerve Segmentation and create patient-level splits."""
    train_dir = dataset_dir / "train"
    if not train_dir.exists():
        raise FileNotFoundError(f"Missing directory: {train_dir}")

    image_files = sorted(
        p for p in train_dir.glob("*.tif") if not p.stem.endswith("_mask")
    )
    items: List[Dict[str, Any]] = []
    empty_count = 0

    for img_path in image_files:
        mask_path = train_dir / f"{img_path.stem}_mask.tif"
        if not mask_path.exists():
            continue
        patient_id = img_path.stem.split("_")[0]
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        is_empty = bool(mask is None or mask.max() == 0)
        if is_empty:
            empty_count += 1
        items.append(
            {
                "id": img_path.stem,
                "patient_id": patient_id,
                "image": f"train/{img_path.name}",
                "mask": f"train/{mask_path.name}",
                "is_empty_mask": is_empty,
            }
        )

    duplicates = find_duplicate_hashes(items, dataset_dir)

    # Patient-level split to prevent frame-level data leakage
    patients = sorted({item["patient_id"] for item in items})
    rng = random.Random(base_seed)
    rng.shuffle(patients)

    n_patients = len(patients)
    n_train_p = round(n_patients * split_ratios[0])
    n_val_p = round(n_patients * split_ratios[1])

    train_patients = set(patients[:n_train_p])
    val_patients = set(patients[n_train_p : n_train_p + n_val_p])
    test_patients = set(patients[n_train_p + n_val_p :])

    train_items = [x for x in items if x["patient_id"] in train_patients]
    val_items = [x for x in items if x["patient_id"] in val_patients]
    test_items = [x for x in items if x["patient_id"] in test_patients]

    return {
        "dataset": "ultrasound_nerve_segmentation",
        "split_strategy": "patient_level",
        "base_seed": base_seed,
        "stats": {
            "total_pairs": len(items),
            "total_patients": n_patients,
            "empty_mask_count": empty_count,
            "empty_mask_ratio": round(empty_count / max(1, len(items)), 4),
            "duplicate_hash_groups": len(duplicates),
            "split_counts": {
                "train": len(train_items),
                "val": len(val_items),
                "test": len(test_items),
            },
            "split_patient_counts": {
                "train": len(train_patients),
                "val": len(val_patients),
                "test": len(test_patients),
            },
        },
        "duplicates": duplicates,
        "splits": {
            "train": train_items,
            "val": val_items,
            "test": test_items,
        },
        "ssl_subsets": sample_ssl_subsets(train_items, ratios, seeds),
    }


def prepare_kvasir_seg(
    dataset_dir: Path,
    ratios: List[float],
    seeds: List[int],
    counts: Tuple[int, int, int] = (800, 100, 100),
    base_seed: int = 42,
) -> Dict[str, Any]:
    """Inspect Kvasir-SEG and create fixed-seed 800/100/100 splits."""
    images_dir = dataset_dir / "images"
    masks_dir = dataset_dir / "masks"
    if not images_dir.exists() or not masks_dir.exists():
        raise FileNotFoundError(f"Missing images/ or masks/ in {dataset_dir}")

    image_files = sorted(images_dir.glob("*.jpg"))
    items: List[Dict[str, Any]] = []
    for img_path in image_files:
        mask_path = masks_dir / img_path.name
        if not mask_path.exists():
            continue
        items.append(
            {
                "id": img_path.stem,
                "image": f"images/{img_path.name}",
                "mask": f"masks/{mask_path.name}",
            }
        )

    duplicates = find_duplicate_hashes(items, dataset_dir)

    rng = random.Random(base_seed)
    shuffled = list(items)
    rng.shuffle(shuffled)

    n_train, n_val, n_test = counts
    if n_train + n_val + n_test != len(shuffled):
        raise ValueError(
            f"Split counts {counts} do not sum to total images {len(shuffled)}"
        )

    train_items = shuffled[:n_train]
    val_items = shuffled[n_train : n_train + n_val]
    test_items = shuffled[n_train + n_val :]

    return {
        "dataset": "kvasir_seg",
        "split_strategy": "fixed_seed",
        "base_seed": base_seed,
        "stats": {
            "total_pairs": len(items),
            "duplicate_hash_groups": len(duplicates),
            "split_counts": {
                "train": len(train_items),
                "val": len(val_items),
                "test": len(test_items),
            },
        },
        "duplicates": duplicates,
        "splits": {
            "train": train_items,
            "val": val_items,
            "test": test_items,
        },
        "ssl_subsets": sample_ssl_subsets(train_items, ratios, seeds),
    }


def save_split_json(payload: Dict[str, Any], out_path: Path) -> None:
    """Write split manifest to JSON."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
