#!/usr/bin/env python3
"""Build the strict K=3 sequence-grouped fold manifest and a compact image pack for Colab.

- Loads the 590 valid EPFL SICM images (Zenodo record 24306933).
- Maps each file to its physical acquisition sequence with
  `make_benchmark.assign_sequence_id` (18 sequences).
- Assigns whole sequences to 3 disjoint outer folds by exhaustive search over the
  7 large sequences (minimise image-count imbalance, every fold gets >= 2 formats),
  then one of the 3 largest 2022 sequences per fold and greedy placement of the other 8
  (largest first, emptiest fold).
- Hard-asserts zero sequence and zero filename overlap between train and test of each fold.
- Writes `k3_split_manifest.json` (into the repo) and `k3_pack.npz` (2D arrays in their
  original dtype; identical-channel RGB uint8 stored as one channel).
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from make_benchmark import IMAGE_EXTS, assign_sequence_id, load_image  # noqa: E402

K = 3


def image_format(filename: str) -> str:
    if filename.startswith("2020-"):
        return "2020"
    if filename.startswith("2022-"):
        return "2022"
    return "gwy"


def assign_folds(seq_count: dict[str, int], seq_fmt: dict[str, str]) -> dict[str, int]:
    small = sorted([s for s in seq_count if seq_fmt[s] == "2022"], key=lambda s: (-seq_count[s], s))
    large = sorted([s for s in seq_count if seq_fmt[s] != "2022"])
    best = None
    for combo in itertools.product(range(K), repeat=len(large)):
        if combo[0] != 0:  # fold-label symmetry
            continue
        tot = [0] * K
        fmts = [set() for _ in range(K)]
        for s, f in zip(large, combo):
            tot[f] += seq_count[s]
            fmts[f].add(seq_fmt[s])
        assign = dict(zip(large, combo))
        # format balance: one of the 3 largest 2022 sequences per fold (largest -> emptiest),
        # then greedy for the rest: emptiest fold, ties -> lowest index
        seeded = sorted(range(K), key=lambda i: (tot[i], i))
        for j, s in enumerate(small):
            f = seeded[j] if j < K else int(np.argmin(tot))
            assign[s] = f
            tot[f] += seq_count[s]
            fmts[f].add("2022")
        n_fmt_missing = sum(3 - len(x) for x in fmts)
        score = (n_fmt_missing, max(tot) - min(tot), combo)
        if best is None or score < best[0]:
            best = (score, assign)
    return best[1]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-manifest", required=True)
    ap.add_argument("--out-pack", required=True)
    args = ap.parse_args(argv)

    files = sorted(p for p in Path(args.data_dir).iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    assert len(files) == 590, f"expected 590 valid images, found {len(files)}"

    seq_count: dict[str, int] = defaultdict(int)
    seq_fmt: dict[str, str] = {}
    items = []
    for gidx, p in enumerate(files):
        seq = assign_sequence_id(p.name)
        fmt = image_format(p.name)
        assert seq_fmt.setdefault(seq, fmt) == fmt, f"mixed formats in {seq}"
        seq_count[seq] += 1
        items.append({"gidx": gidx, "filename": p.name, "sequence": seq, "format": fmt})
    assert len(seq_count) == 18, f"expected 18 sequences, got {len(seq_count)}"

    seq_fold = assign_folds(seq_count, seq_fmt)
    folds = []
    for k in range(K):
        test_seqs = sorted(s for s, f in seq_fold.items() if f == k)
        train_seqs = sorted(s for s, f in seq_fold.items() if f != k)
        assert set(train_seqs) & set(test_seqs) == set(), f"fold {k}: sequence overlap"
        assert set(train_seqs) | set(test_seqs) == set(seq_count)
        test_files = {x["filename"] for x in items if x["sequence"] in test_seqs}
        train_files = {x["filename"] for x in items if x["sequence"] in train_seqs}
        assert train_files & test_files == set(), f"fold {k}: filename overlap"
        assert len(train_files) + len(test_files) == 590
        fmt_counts = defaultdict(int)
        for x in items:
            if x["sequence"] in test_seqs:
                fmt_counts[x["format"]] += 1
        folds.append({
            "fold": k,
            "test_sequences": {s: seq_count[s] for s in test_seqs},
            "train_sequences": {s: seq_count[s] for s in train_seqs},
            "n_test_images": len(test_files),
            "n_train_images": len(train_files),
            "test_format_counts": dict(sorted(fmt_counts.items())),
            "train_test_sequence_overlap": sorted(set(train_seqs) & set(test_seqs)),
        })
    # every sequence is a test sequence in exactly one fold
    all_test = [s for f in folds for s in f["test_sequences"]]
    assert sorted(all_test) == sorted(seq_count) and len(all_test) == len(set(all_test))

    payload = {}
    for x in items:
        arr = load_image(Path(args.data_dir) / x["filename"])
        if arr.ndim == 3:
            assert arr.shape[-1] == 3 and np.array_equal(arr[..., 0], arr[..., 1]) and np.array_equal(arr[..., 1], arr[..., 2]), x["filename"]
            arr = arr[..., 0]
        x["shape"] = list(arr.shape)
        x["dtype"] = str(arr.dtype)
        x["fold"] = seq_fold[x["sequence"]]
        payload[f"img_{x['gidx']:03d}"] = np.ascontiguousarray(arr)

    manifest = {
        "dataset": "EPFL SICM Zenodo record 24306933 (CC-BY-SA-4.0), 590 valid images",
        "protocol": "K=3 outer folds, grouped by physical acquisition sequence (make_benchmark.assign_sequence_id)",
        "n_images": len(items),
        "n_sequences": len(seq_count),
        "sequence_counts": dict(sorted(seq_count.items())),
        "sequence_format": dict(sorted(seq_fmt.items())),
        "sequence_fold": dict(sorted(seq_fold.items())),
        "folds": folds,
        "zero_sequence_overlap_asserted": True,
        "items": items,
    }
    Path(args.out_manifest).write_text(json.dumps(manifest, indent=2))
    payload["manifest_json"] = np.array(json.dumps(manifest))
    np.savez_compressed(args.out_pack, **payload)
    for f in folds:
        print(f"fold {f['fold']}: test={f['n_test_images']:3d} imgs {f['test_format_counts']} "
              f"train={f['n_train_images']} overlap={f['train_test_sequence_overlap']} test_seqs={list(f['test_sequences'])}")
    print(f"pack -> {args.out_pack} ({Path(args.out_pack).stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
