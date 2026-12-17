#!/usr/bin/env python3
"""
Reproducible, strictly sequence-disjoint Train / Val / Test split and official
`scar.py` benchmark builder for Challenge 1.2 (Fill the Gaps, EPFL).

Guarantees ZERO sequence overlap and ZERO image overlap between train, val, and
test splits across all 590 real EPFL SICM images (Zenodo record 24306933,
CC-BY-SA-4.0). Midnight-crossing continuous live-cell time-lapses
(2020-06-09..11 and 2020-06-16..17) are merged into single atomic sequences so
no consecutive frames can leak across splits.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image

IMAGE_EXTS = (".png", ".tif", ".tiff")

# Exact 5 mask families benchmarked on the held-out test split (official scar.py primitives)
TEST_MASK_RECIPES: dict[str, list[tuple[str, dict]]] = {
    "undersampled_2x": [("regular_rows", {"interval": 2})],
    "undersampled_4x": [("regular_rows", {"interval": 4, "keep_every": True})],
    "random_rows_50": [("random_rows", {"fraction": 0.50})],
    "random_rows_75": [("random_rows", {"fraction": 0.75})],
    "line_gaps": [
        ("random_rows", {"fraction": 0.10}),
        ("lines", {"orientation": "horizontal", "n_lines": 15, "thickness": 3}),
    ],
}

# Strictly sequence-disjoint partition across all 18 physical acquisition sequences
TRAIN_SEQUENCES = {
    "seq_2020_06_09_11",  # 270 frames (200x300 uint16 PNG, continuous 3-day live-cell time-lapse)
    "seq_gwy_0xx_1",      # 80 frames (200x300 uint16 TIFF)
    "seq_2022-01-25",     # 13 frames (256x256x3 uint8 TIFF)
    "seq_2022-04-20",     # 7 frames  (256x256x3 uint8 TIFF)
    "seq_2022-04-14",     # 6 frames  (256x256x3 uint8 TIFF)
    "seq_2022-03-11",     # 3 frames  (256x256x3 uint8 TIFF)
    "seq_2022-04-12",     # 1 frame   (256x256x3 uint8 TIFF)
}

VAL_SEQUENCES = {
    "seq_2020_06_16_17",  # 57 frames (200x300 uint16 PNG, continuous live-cell time-lapse; used for val + adaptive tuning)
    "seq_2020_06_05",     # 21 frames (200x300 uint16 PNG)
    "seq_2022-04-19",     # 4 frames  (256x256x3 uint8 TIFF)
    "seq_2022-02-18",     # 2 frames  (256x256x3 uint8 TIFF)
}

TEST_SEQUENCES = {
    "seq_2020_06_04",     # 43 frames (200x300 uint16 PNG, held-out live-cell time-lapse)
    "seq_gwy_0xx_2",      # 46 frames (200x300 uint16 TIFF, held-out time-lapse)
    "seq_gwy_xx_256",     # 27 frames (256x256 uint16 TIFF, held-out unseen 256x256 uint16 resolution + time-lapse)
    "seq_2022-04-22",     # 6 frames  (256x256x3 uint8 TIFF)
    "seq_2022-04-25",     # 2 frames  (256x256x3 uint8 TIFF)
    "seq_2022-04-13",     # 1 frame   (256x256x3 uint8 TIFF)
    "seq_2022-04-26",     # 1 frame   (256x256x3 uint8 TIFF)
}


def assign_sequence_id(filename: str) -> str:
    """Map an EPFL Zenodo 24306933 image filename to its atomic acquisition sequence."""
    if filename.startswith(("2020-06-09", "2020-06-10", "2020-06-11")):
        return "seq_2020_06_09_11"
    if filename.startswith(("2020-06-16", "2020-06-17")):
        return "seq_2020_06_16_17"
    if filename.startswith("2020-06-04"):
        return "seq_2020_06_04"
    if filename.startswith("2020-06-05"):
        return "seq_2020_06_05"
    if filename.startswith("2022-"):
        return "seq_" + filename[:10]
    if "(2)" in filename:
        return "seq_gwy_0xx_2"
    stem_head = filename.split(".")[0]
    if stem_head.isdigit() and len(stem_head) == 3:
        return "seq_gwy_0xx_1"
    if stem_head.isdigit() and len(stem_head) == 2:
        return "seq_gwy_xx_256"
    raise ValueError(f"Unrecognized dataset filename: {filename}")


def load_image(path: Path) -> np.ndarray:
    ext = path.suffix.lower()
    if ext in (".tif", ".tiff"):
        return tifffile.imread(path)
    return np.asarray(Image.open(path))


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_split(data_dir: Path) -> dict:
    """Build and verify the strictly sequence-disjoint train / val / test split."""
    assert not (TRAIN_SEQUENCES & VAL_SEQUENCES), "Train/Val sequence overlap!"
    assert not (TRAIN_SEQUENCES & TEST_SEQUENCES), "Train/Test sequence overlap!"
    assert not (VAL_SEQUENCES & TEST_SEQUENCES), "Val/Test sequence overlap!"

    files = sorted(
        p for p in data_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    if not files:
        raise RuntimeError(f"No image files found in {data_dir}")

    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    seq_counts: dict[str, int] = defaultdict(int)

    for p in files:
        seq = assign_sequence_id(p.name)
        seq_counts[seq] += 1
        if seq in TRAIN_SEQUENCES:
            sp = "train"
        elif seq in VAL_SEQUENCES:
            sp = "val"
        elif seq in TEST_SEQUENCES:
            sp = "test"
        else:
            raise ValueError(f"Sequence {seq} not assigned to any split!")
        splits[sp].append({"filename": p.name, "sequence": seq})

    # Verify zero filename and sequence overlap
    seen_files = set()
    split_seqs = {}
    for sp, items in splits.items():
        fns = {x["filename"] for x in items}
        assert not (seen_files & fns), f"Filename leakage in split {sp}!"
        seen_files |= fns
        split_seqs[sp] = {x["sequence"] for x in items}

    assert not (split_seqs["train"] & split_seqs["val"])
    assert not (split_seqs["train"] & split_seqs["test"])
    assert not (split_seqs["val"] & split_seqs["test"])

    # Deterministic stratified held-out test subset: 8 evenly spaced images from each of the 4 test subgroups = 32 images
    test_by_subgroup: dict[str, list[dict]] = {
        "seq_2020_06_04": [],
        "seq_gwy_0xx_2": [],
        "seq_gwy_xx_256": [],
        "seq_2022_test": [],
    }
    for item in splits["test"]:
        seq = item["sequence"]
        if seq.startswith("seq_2022"):
            test_by_subgroup["seq_2022_test"].append(item)
        else:
            test_by_subgroup[seq].append(item)

    test_bench_32: list[dict] = []
    for sub_name, items in test_by_subgroup.items():
        items_sorted = sorted(items, key=lambda x: x["filename"])
        idx = np.linspace(0, len(items_sorted) - 1, 8, dtype=int)
        for i in idx:
            entry = dict(items_sorted[int(i)])
            entry["subgroup"] = sub_name
            test_bench_32.append(entry)

    # Adaptive time-lapse sequences: 16 contiguous frames from val (tuning) and 3 held-out test sequences
    val_adapt = sorted(
        [x["filename"] for x in splits["val"] if x["sequence"] == "seq_2020_06_16_17"]
    )[:16]
    test_adapt = {
        "seq_2020_06_04": sorted(
            [x["filename"] for x in splits["test"] if x["sequence"] == "seq_2020_06_04"]
        )[:16],
        "seq_gwy_0xx_2": sorted(
            [x["filename"] for x in splits["test"] if x["sequence"] == "seq_gwy_0xx_2"]
        )[:16],
        "seq_gwy_xx_256": sorted(
            [x["filename"] for x in splits["test"] if x["sequence"] == "seq_gwy_xx_256"]
        )[:16],
    }

    return {
        "dataset": "EPFL SICM Zenodo record 24306933 (CC-BY-SA-4.0)",
        "total_images": len(files),
        "counts": {k: len(v) for k, v in splits.items()},
        "sequence_counts": dict(sorted(seq_counts.items())),
        "sequences_by_split": {k: sorted(v) for k, v in split_seqs.items()},
        "zero_sequence_overlap_verified": True,
        "test_mask_recipes": TEST_MASK_RECIPES,
        "test_benchmark_32": test_bench_32,
        "adaptive_val_sequence": {"seq_2020_06_16_17": val_adapt},
        "adaptive_test_sequences": test_adapt,
        "splits": splits,
    }


def save_scarred_benchmark(
    manifest_info: dict,
    data_dir: Path,
    bench_dir: Path,
    scar_script: Path,
    seed: int = 42,
) -> Path:
    """Create scarred held-out test images, masks, and official scar.py-compatible manifest.csv."""
    scar = _load_module(scar_script, "official_scar")
    clean_dir = bench_dir / "clean_test"
    scar_dir = bench_dir / "scarred_test"
    mask_dir = scar_dir / "masks"
    clean_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for img_idx, item in enumerate(manifest_info["test_benchmark_32"]):
        src = data_dir / item["filename"]
        arr = load_image(src)
        # Save clean copy in lossless .npy/.tiff (preserve original dtype & filename)
        clean_dst = clean_dir / item["filename"]
        if not clean_dst.exists():
            clean_dst.write_bytes(src.read_bytes())

        stem = Path(item["filename"]).stem
        for r_idx, (recipe_name, specs) in enumerate(TEST_MASK_RECIPES.items()):
            item_seed = seed + img_idx * 100 + r_idx
            mask = scar.make_mask(arr.shape[:2], specs, seed=item_seed)
            dmg = scar.apply_scar(arr, mask, fill="black")

            out_name = f"{stem}__{recipe_name}.npy"
            mask_name = f"{stem}__{recipe_name}_mask.png"
            np.save(scar_dir / out_name, dmg)
            Image.fromarray((mask.astype(np.uint8) * 255)).save(mask_dir / mask_name)
            rows.append({
                "source": str(clean_dst),
                "output": out_name,
                "mask": f"masks/{mask_name}",
                "label": recipe_name,
                "subgroup": item["subgroup"],
                "sequence": item["sequence"],
                "coverage": f"{float(mask.mean()):.6f}",
                "seed": str(item_seed),
            })

    manifest_csv = scar_dir / "manifest.csv"
    with open(manifest_csv, "w", newline="") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=["source", "output", "mask", "label", "subgroup", "sequence", "coverage", "seed"],
        )
        w.writeheader()
        w.writerows(rows)
    return manifest_csv


def export_train_val_npz(manifest_info: dict, data_dir: Path, out_npz: Path) -> None:
    """Export ONLY train + val images to a single compressed NPZ for Colab GPU training.
    Strictly excludes ALL test-sequence images by construction."""
    payload = {}
    meta = {"train": [], "val": []}
    for sp in ("train", "val"):
        for i, item in enumerate(manifest_info["splits"][sp]):
            arr = load_image(data_dir / item["filename"])
            # Convert identical-channel RGB uint8 to 2D grayscale float32 in [0, 1] + store original range
            if arr.ndim == 3:
                arr2d = arr[..., 0]
            else:
                arr2d = arr
            key = f"{sp}_{i:04d}"
            payload[key] = arr2d
            meta[sp].append({
                "key": key,
                "filename": item["filename"],
                "sequence": item["sequence"],
                "shape": list(arr2d.shape),
                "dtype": str(arr2d.dtype),
            })
    payload["meta_json"] = np.array(json.dumps(meta))
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **payload)
    print(f"[make_benchmark] Saved train+val Colab pack ({len(meta['train'])} train, {len(meta['val'])} val) -> {out_npz} ({out_npz.stat().st_size / 1e6:.2f} MB)")


def export_replay_packs(
    manifest_info: dict,
    data_dir: Path,
    scar_script: Path,
    artifacts_dir: Path,
    seed: int = 42,
) -> None:
    """Export compact zero-dependency replay packs for the held-out test set and adaptive test sequences."""
    scar = _load_module(scar_script, "official_scar")
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    # 1. Held-out static test pack (32 clean images + 160 packed boolean masks)
    test_payload = {}
    test_items = []
    for img_idx, item in enumerate(manifest_info["test_benchmark_32"]):
        arr = load_image(data_dir / item["filename"])
        img_key = f"img_{img_idx:02d}"
        # Store 2D grayscale if identical 3-channel RGB uint8 (record is_rgb3 flag to restore exact shape)
        is_rgb3 = bool(
            arr.ndim == 3
            and arr.shape[-1] == 3
            and np.array_equal(arr[..., 0], arr[..., 1])
            and np.array_equal(arr[..., 1], arr[..., 2])
        )
        test_payload[img_key] = arr[..., 0] if is_rgb3 else arr
        entry = {
            "img_key": img_key,
            "filename": item["filename"],
            "sequence": item["sequence"],
            "subgroup": item["subgroup"],
            "is_rgb3": is_rgb3,
            "dtype": str(arr.dtype),
            "shape": list(arr.shape),
            "masks": {},
        }
        for r_idx, (recipe_name, specs) in enumerate(TEST_MASK_RECIPES.items()):
            item_seed = seed + img_idx * 100 + r_idx
            mask = scar.make_mask(arr.shape[:2], specs, seed=item_seed)
            mkey = f"mask_{img_idx:02d}_{recipe_name}"
            test_payload[mkey] = np.packbits(mask.astype(np.uint8))
            entry["masks"][recipe_name] = {"key": mkey, "seed": item_seed, "coverage": float(mask.mean())}
        test_items.append(entry)

    test_payload["meta_json"] = np.array(json.dumps({"items": test_items, "recipes": list(TEST_MASK_RECIPES.keys())}))
    test_npz = artifacts_dir / "replay_test_pack.npz"
    np.savez_compressed(test_npz, **test_payload)
    print(f"[make_benchmark] Saved replay test pack (32 imgs x 5 masks = 160 cases) -> {test_npz} ({test_npz.stat().st_size / 1e6:.2f} MB)")

    # 2. Held-out adaptive test sequences pack (3 sequences x 16 frames = 48 frames)
    adapt_payload = {}
    adapt_meta = {}
    for seq_name, fns in manifest_info["adaptive_test_sequences"].items():
        frames = np.stack([load_image(data_dir / fn) for fn in fns], axis=0)
        adapt_payload[seq_name] = frames
        adapt_meta[seq_name] = {"filenames": fns, "shape": list(frames.shape), "dtype": str(frames.dtype)}
    adapt_payload["meta_json"] = np.array(json.dumps(adapt_meta))
    adapt_npz = artifacts_dir / "replay_adaptive_pack.npz"
    np.savez_compressed(adapt_npz, **adapt_payload)
    print(f"[make_benchmark] Saved replay adaptive pack (3 held-out seqs x 16 frames) -> {adapt_npz} ({adapt_npz.stat().st_size / 1e6:.2f} MB)")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", required=True, help="Path to extracted Zenodo 24306933 Images/ directory")
    ap.add_argument("--scar-script", required=True, help="Path to starter_kit/scar.py")
    ap.add_argument("--bench-dir", required=True, help="Output directory for scarred benchmark & train_val_pack.npz")
    ap.add_argument("--artifacts-dir", required=True, help="Directory inside repo to save split_manifest.json & replay packs")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    data_dir = Path(args.data_dir)
    scar_script = Path(args.scar_script)
    bench_dir = Path(args.bench_dir)
    artifacts_dir = Path(args.artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    info = build_split(data_dir)
    split_json = artifacts_dir / "split_manifest.json"
    split_json.write_text(json.dumps(info, indent=2))
    print(
        f"[make_benchmark] Verified sequence-disjoint split: "
        f"train={info['counts']['train']} ({len(info['sequences_by_split']['train'])} seqs), "
        f"val={info['counts']['val']} ({len(info['sequences_by_split']['val'])} seqs), "
        f"test={info['counts']['test']} ({len(info['sequences_by_split']['test'])} seqs), "
        f"total={info['total_images']}"
    )

    manifest_csv = save_scarred_benchmark(info, data_dir, bench_dir, scar_script, seed=args.seed)
    print(f"[make_benchmark] Wrote 160-case held-out test manifest -> {manifest_csv}")

    export_train_val_npz(info, data_dir, bench_dir / "train_val_pack.npz")
    export_replay_packs(info, data_dir, scar_script, artifacts_dir, seed=args.seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
