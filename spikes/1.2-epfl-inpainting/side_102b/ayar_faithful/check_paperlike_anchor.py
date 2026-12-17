#!/usr/bin/env python3
"""
check_paperlike_anchor.py - Anchor check for the paper-like comparison's re-implemented baselines.

The paper-like comparison (eval_ayar_faithful.py, run_paperlike) rebuilds biharmonic and linear
with its own code path. This script runs that same code path on 12 cases of the
committed seed-2026 benchmark (single-channel images, spread over folds and recipes) and compares the
organizer missing-pixel PSNR with the committed K=3 per-case CSV (ungated). The committed values
were written by evaluate.py with 6 significant digits ("{:.6g}"), so this path's PSNR is formatted the
same way and must be exactly equal. Raises on any mismatch.
(Ported from commit `fb0f080`; the side-study 1.2-B `bih_drunet_10recipe` arm is excluded on `pvs-hw-102-ayar-rows`.)
"""
from __future__ import annotations

import argparse
import csv
import gzip
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from eval_ayar_faithful import (  # noqa: E402
    _paperlike_classical, hg, load_gt_and_dtype_max,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--starter-kit", required=True)
    ap.add_argument("--ref-csv", required=True)
    ap.add_argument("--tmp-dir", required=True)
    a = ap.parse_args()
    scar_mod, ev = hg.load_organizer(a.starter_kit)
    with gzip.open(a.ref_csv, "rt", newline="") as fh:
        ref = {}
        for r in csv.DictReader(fh):
            if r["regime"] == "ungated" and r["filler"] in ("biharmonic", "linear"):
                ref[(r["image"], r["filler"])] = r
    Path(a.tmp_dir).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="anchor_", dir=a.tmp_dir) as td:
        tmp = Path(td).resolve()
        man = hg.organizer_cli_benchmark(scar_mod, Path(a.data_dir).resolve(), tmp / "bench", hg.OFFICIAL_RECIPES,
                                         seed=2026, variants=1)
        rows = [r for r in csv.DictReader(open(man, newline="")) if r["dtype"] == "uint16"]
        pick = rows[:: max(1, len(rows) // 12)][:12]
        worst = 0.0
        n_bad = 0
        for r in pick:
            stem = Path(r["output"]).stem
            fold = int(ref[(stem, "biharmonic")]["fold"])
            src = str(Path(a.data_dir).resolve() / Path(r["source"]).name)
            mnpy = str(tmp / "bench" / r["mask"].replace("_mask.png", "_mask.npy"))
            npz = str(tmp / f"{stem}.npz")
            _paperlike_classical((0, src, mnpy, npz))
            s1 = np.load(npz)
            gt, dmax = load_gt_and_dtype_max(Path(src))
            mask = np.load(mnpy).astype(bool)
            recs = {"biharmonic": s1["bih"], "linear": s1["lin"]}
            for f, rec in recs.items():
                got = ev.compute_metrics(gt, rec, mask=mask)["PSNR"]
                exp = float(ref[(stem, f)]["PSNR"])
                d = abs(got - exp)
                worst = max(worst, d)
                same = float(f"{got:.6g}") == exp
                n_bad += 0 if same else 1
                print(f"{stem:40s} fold {fold} {f:22s} this path {got:.6f} (.6g {got:.6g})  committed {exp:.6f}  "
                      f"{'equal' if same else 'DIFFERENT'}")
        print(f"{2 * len(pick) - n_bad} of {2 * len(pick)} (case, filler) pairs equal after .6g formatting; "
              f"max unrounded |diff| {worst:.3e} dB")
        if n_bad:
            raise RuntimeError(f"{n_bad} paper-like baseline values differ from the committed CSV")
        print("ANCHOR CHECK PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
