#!/usr/bin/env python3
"""Build and replay the K=3 out-of-fold results for DRUNet Stage-2 + per-image FWSP (Challenge 1.2).

--build <run_dir>   (needs numpy) read fold_k/{metrics,timing,summary,nan_test}_fold_k.json from a finished
                    run and write k3_per_case_metrics.csv, k3_per_case_timing.csv, k3_results.json, SHA256SUMS
--replay            PURE PYTHON STANDARD LIBRARY (no numpy, no network; Python >= 3.8):
                    1. checks the SHA-256 of SHA256SUMS itself (pinned below) and of every file it lists;
                    2. checks all 2,950 cases x 6 methods: complete case set, fold and sequence equal to
                       k3_split_manifest.json, no sequence in two folds, PSNR == 10*log10(range^2/MSE);
                    3. recomputes every aggregate, median, pooled-MSE PSNR, win count and 5,000-resample
                       cluster-bootstrap CI and compares them with k3_results.json (tolerance 1e-9 relative).
                       The bootstrap uses a bit-exact stdlib port of numpy's default_rng (SeedSequence +
                       PCG64 + Lemire bounded integers), so the resamples are the same as numpy's;
                    4. does the same for the calibrated-uncertainty rows (k3_uq_per_case.csv ->
                       k3_uq_results.json) and checks their Stage-1 rows equal the committed Stage-1 rows.
                    Exit 0 when everything matches, exit 1 on any hash, case or number mismatch.

Run: env -i PATH=/usr/bin:/bin /usr/bin/python3 replay_k3.py --replay
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
METHODS = ["stage1", "drunet_zeroshot", "drunet_ft", "fwsp_1", "fwsp_2", "fwsp_3"]
LABELS = {
    "stage1": "(a) Stage-1 gated Kalman-RTS",
    "drunet_zeroshot": "(b) DRUNet pretrained zero-shot",
    "drunet_ft": "(c) DRUNet fine-tuned per fold",
    "fwsp_1": "(d1) DRUNet-ft + FWSP 1 step",
    "fwsp_2": "(d2) DRUNet-ft + FWSP 2 steps",
    "fwsp_3": "(d3) DRUNet-ft + FWSP 3 steps",
}
PAIRS = [("drunet_zeroshot", "stage1"), ("drunet_ft", "stage1"), ("drunet_ft", "drunet_zeroshot"),
         ("fwsp_1", "drunet_ft"), ("fwsp_2", "drunet_ft"), ("fwsp_3", "drunet_ft"), ("fwsp_1", "stage1")]
FILES = ["k3_per_case_metrics.csv", "k3_per_case_timing.csv", "k3_results.json", "k3_split_manifest.json"]
UQ_FILES = ["k3_uq_per_case.csv", "k3_uq_results.json"]
# SHA-256 of SHA256SUMS: anchors the hash list itself, so a consistent edit of a data file plus its hash line fails.
SHA256SUMS_SHA256 = "12040a84f8528481534c34c1199fa874b660fc7ac7e4df428e0acbb3aa444094"
N_BOOT, SEED = 5000, 42
NUM = ["psnr_missing", "psnr_full", "ssim_missing", "ssim_full", "spectrum_error", "mae_missing",
       "mse_missing", "mse_full", "data_range"]
RECIPES = ["undersampled_2x", "undersampled_4x", "random_rows_50", "random_rows_75", "line_gaps"]
UQ_VARIANTS = ["bih_edt", "bih_het", "kalman"]
UQ_LABELS = {"bih_edt": "Biharmonic (starter) + EDT std", "bih_het": "Biharmonic + heteroscedastic std",
             "kalman": "Stage-1 Kalman-RTS + posterior std"}
UQ_NUM = ["psnr_missing", "ssim_missing", "spectrum_error", "mse_missing", "data_range", "cal_scale", "cov90_raw",
          "cov90", "calerr", "crps", "width90", "u_r"]
UQ_PAIRS = [("kalman", "bih_het"), ("kalman", "bih_edt"), ("bih_het", "bih_edt")]
UQ_PAIR_METRICS = (("crps", False), ("calerr", False), ("u_r", True), ("psnr_missing", True))


# ------------------------------------------------------------------ stdlib port of numpy's default_rng
_M32, _M64, _M128 = 0xFFFFFFFF, 0xFFFFFFFFFFFFFFFF, (1 << 128) - 1
_PCG_MULT = 0x2360ED051FC65DA44385DF649FCCF645


def _seed_sequence_words(entropy: int, n_words64: int, pool_size: int = 4) -> list:
    """numpy.random.SeedSequence(entropy).generate_state(n_words64, uint64)."""
    mult_a, mult_b, init_a, init_b = 0x931E8875, 0x58F38DED, 0x43B0D7E5, 0x8B51F9DD
    mix_l, mix_r, xshift = 0xCA01F9DD, 0x4973F715, 16
    ent, e = [], entropy
    while True:
        ent.append(e & _M32)
        e >>= 32
        if e == 0:
            break
    hc = [init_a]

    def hashmix(v):
        v = (v ^ hc[0]) & _M32
        hc[0] = (hc[0] * mult_a) & _M32
        v = (v * hc[0]) & _M32
        return v ^ (v >> xshift)

    def mix(x, y):
        r = (mix_l * x - mix_r * y) & _M32
        return r ^ (r >> xshift)

    pool = [hashmix(ent[i] if i < len(ent) else 0) for i in range(pool_size)]
    for s in range(pool_size):
        for d in range(pool_size):
            if s != d:
                pool[d] = mix(pool[d], hashmix(pool[s]))
    for s in range(pool_size, len(ent)):
        for d in range(pool_size):
            pool[d] = mix(pool[d], hashmix(ent[s]))
    h, out32 = init_b, []
    for i in range(2 * n_words64):
        v = (pool[i % pool_size] ^ h) & _M32
        h = (h * mult_b) & _M32
        v = (v * h) & _M32
        out32.append(v ^ (v >> xshift))
    return [out32[2 * i] | (out32[2 * i + 1] << 32) for i in range(n_words64)]


def rng_integers(seed: int, n: int, rows: int) -> list:
    """Bit-exact numpy.random.default_rng(seed).integers(0, n, size=(rows, n)) for 1 < n < 2**32."""
    w = _seed_sequence_words(seed, 4)
    init_state, inc = (w[0] << 64) | w[1], ((((w[2] << 64) | w[3]) << 1) | 1) & _M128
    st = (((inc + init_state) & _M128) * _PCG_MULT + inc) & _M128  # pcg_setseq_128_srandom_r
    excl, threshold = n, (_M32 - (n - 1)) % n
    has_hi, hi32, flat = False, 0, []
    for _ in range(rows * n):
        while True:
            if has_hi:  # PCG64 next_uint32: low half of a 64-bit output first, then the high half
                x, has_hi = hi32, False
            else:
                st = (st * _PCG_MULT + inc) & _M128
                rot, xs = st >> 122, ((st >> 64) ^ st) & _M64
                o = ((xs >> rot) | (xs << ((-rot) & 63))) & _M64  # XSL-RR output
                x, hi32, has_hi = o & _M32, o >> 32, True
            m = x * excl  # Lemire bounded integer with rejection
            if (m & _M32) >= threshold:
                break
        flat.append(m >> 32)
    return [flat[r * n:(r + 1) * n] for r in range(rows)]


# ------------------------------------------------------------------ stdlib statistics (numpy conventions)
def mean(xs) -> float:
    xs = list(xs)
    return math.fsum(xs) / len(xs)


def median(xs) -> float:
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def percentile(sorted_vals: list, q: float) -> float:
    """numpy.percentile(method='linear') including numpy's two-sided lerp."""
    vi = (q / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(vi))
    hi = min(lo + 1, len(sorted_vals) - 1)
    t = vi - lo
    a, b = sorted_vals[lo], sorted_vals[hi]
    d = b - a
    return b - d * (1.0 - t) if t >= 0.5 else a + d * t


_DRAWS: dict = {}
_DENOMS: dict = {}


def cluster_boot(diff: list, clusters: list, seed: int) -> tuple:
    uniq = sorted(set(clusters))
    idx = {u: i for i, u in enumerate(uniq)}
    sums = [0.0] * len(uniq)
    cnts = [0.0] * len(uniq)
    for d, c in zip(diff, clusters):
        sums[idx[c]] += d
        cnts[idx[c]] += 1
    key = (seed, len(uniq))
    if key not in _DRAWS:
        _DRAWS[key] = rng_integers(seed, len(uniq), N_BOOT)
    draws = _DRAWS[key]
    dkey = (key, tuple(cnts))
    if dkey not in _DENOMS:
        _DENOMS[dkey] = [sum(map(cnts.__getitem__, row)) for row in draws]
    den = _DENOMS[dkey]
    means = sorted(sum(map(sums.__getitem__, row)) / dn for row, dn in zip(draws, den))
    return percentile(means, 2.5), percentile(means, 97.5)


def paired(a_rows: list, b_rows: list, metric: str, higher_is_better: bool, img: list, seq: list) -> dict:
    d = [x[metric] - y[metric] for x, y in zip(a_rows, b_rows)]
    ilo, ihi = cluster_boot(d, img, SEED)
    slo, shi = cluster_boot(d, seq, SEED)
    if higher_is_better:
        better, worse = sum(1 for v in d if v > 1e-12), sum(1 for v in d if v < -1e-12)
    else:
        better, worse = sum(1 for v in d if v < -1e-12), sum(1 for v in d if v > 1e-12)
    return {"mean_diff": mean(d), "ci95_image_cluster": [ilo, ihi], "ci95_sequence_cluster": [slo, shi],
            "wins": better, "losses": worse, "ties": len(d) - better - worse}


# ------------------------------------------------------------------ K=3 point-metric table
def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_rows(path: Path) -> list:
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["fold"], r["gidx"] = int(r["fold"]), int(r["gidx"])
        for k in NUM:
            r[k] = float(r[k])
    return rows


def aggregate(rows: list) -> dict:
    by = {m: sorted([r for r in rows if r["method"] == m], key=lambda r: (r["gidx"], r["recipe"])) for m in METHODS}
    keys = [(r["gidx"], r["recipe"]) for r in by["stage1"]]
    for m in METHODS:
        assert [(r["gidx"], r["recipe"]) for r in by[m]] == keys, f"case set differs for {m}"

    def summ(rs):
        p = [r["psnr_missing"] for r in rs]
        nm = [r["mse_missing"] / r["data_range"] ** 2 for r in rs]
        return {
            "n_cases": len(rs),
            "psnr_missing_mean": mean(p),
            "psnr_missing_median": median(p),
            "psnr_of_mean_mse_missing": 10 * math.log10(1.0 / mean(nm)),
            "psnr_full_mean": mean(r["psnr_full"] for r in rs),
            "ssim_missing_mean": mean(r["ssim_missing"] for r in rs),
            "ssim_full_mean": mean(r["ssim_full"] for r in rs),
            "spectrum_error_mean": mean(r["spectrum_error"] for r in rs),
        }

    out = {"pooled": {m: summ(by[m]) for m in METHODS}, "per_fold": {}, "per_recipe": {}, "pairs": {}}
    for k in sorted({r["fold"] for r in rows}):
        out["per_fold"][str(k)] = {m: summ([r for r in by[m] if r["fold"] == k]) for m in METHODS}
    for rc in sorted({r["recipe"] for r in rows}):
        out["per_recipe"][rc] = {m: summ([r for r in by[m] if r["recipe"] == rc]) for m in METHODS}
    img = [r["gidx"] for r in by["stage1"]]
    seq = [r["sequence"] for r in by["stage1"]]
    for a, b in PAIRS:
        out["pairs"][f"{a}_vs_{b}"] = {metric: paired(by[a], by[b], metric, hib, img, seq) for metric, hib in
                                       (("psnr_missing", True), ("ssim_missing", True), ("spectrum_error", False))}
    return out


# ------------------------------------------------------------------ K=3 calibrated-uncertainty rows
def load_uq_rows(path: Path) -> list:
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["fold"], r["gidx"], r["n_missing"], r["n_u_floored"] = (int(r["fold"]), int(r["gidx"]), int(r["n_missing"]),
                                                                  int(r["n_u_floored"]))
        for k in UQ_NUM:
            r[k] = float(r[k])
    return rows


def uq_aggregate(rows: list) -> dict:
    by = {v: sorted([r for r in rows if r["variant"] == v], key=lambda r: (r["gidx"], r["recipe"])) for v in UQ_VARIANTS}
    keys = [(r["gidx"], r["recipe"]) for r in by["kalman"]]
    for v in UQ_VARIANTS:
        assert [(r["gidx"], r["recipe"]) for r in by[v]] == keys, f"case set differs for {v}"

    def summ(rs):
        return {
            "n_cases": len(rs),
            "psnr_missing_mean": mean(r["psnr_missing"] for r in rs),
            "psnr_missing_median": median([r["psnr_missing"] for r in rs]),
            "psnr_of_mean_mse_missing": 10 * math.log10(1.0 / mean(r["mse_missing"] / r["data_range"] ** 2 for r in rs)),
            "ssim_missing_mean": mean(r["ssim_missing"] for r in rs),
            "spectrum_error_mean": mean(r["spectrum_error"] for r in rs),
            "cov90_raw_mean": mean(r["cov90_raw"] for r in rs),
            "cov90_mean": mean(r["cov90"] for r in rs),
            "cov90_median": median([r["cov90"] for r in rs]),
            "pooled_pixel_cov90": math.fsum(r["cov90"] * r["n_missing"] for r in rs) / sum(r["n_missing"] for r in rs),
            "calerr_mean": mean(r["calerr"] for r in rs),
            "crps_mean": mean(r["crps"] for r in rs),
            "crps_median": median([r["crps"] for r in rs]),
            "width90_mean": mean(r["width90"] for r in rs),
            "u_r_mean": mean(r["u_r"] for r in rs),
            "u_r_median": median([r["u_r"] for r in rs]),
            "n_u_floored_pixels": sum(r["n_u_floored"] for r in rs),
        }

    out = {"pooled": {v: summ(by[v]) for v in UQ_VARIANTS}, "per_fold": {}, "per_recipe": {}, "pairs": {}}
    for k in sorted({r["fold"] for r in rows}):
        out["per_fold"][str(k)] = {v: summ([r for r in by[v] if r["fold"] == k]) for v in UQ_VARIANTS}
    for rc in sorted({r["recipe"] for r in rows}):
        out["per_recipe"][rc] = {v: summ([r for r in by[v] if r["recipe"] == rc]) for v in UQ_VARIANTS}
    img = [r["gidx"] for r in by["kalman"]]
    seq = [r["sequence"] for r in by["kalman"]]
    for a, b in UQ_PAIRS:
        out["pairs"][f"{a}_vs_{b}"] = {m: paired(by[a], by[b], m, hib, img, seq) for m, hib in UQ_PAIR_METRICS}
    return out


# ------------------------------------------------------------------ build (numpy, run once after training)
def build(run_dir: Path) -> int:
    import numpy as np
    man = json.loads((HERE / "k3_split_manifest.json").read_text())
    seq_of = {x["gidx"]: x["sequence"] for x in man["items"]}
    fold_of = {x["gidx"]: x["fold"] for x in man["items"]}
    rows, trows, folds = [], [], {}
    for k in range(3):
        fd = run_dir / f"fold_{k}"
        for r in json.loads((fd / f"metrics_fold_{k}.json").read_text()):
            assert fold_of[r["gidx"]] == k, "case evaluated in the wrong fold"
            rows.append({"fold": k, "gidx": r["gidx"], "sequence": seq_of[r["gidx"]], **{kk: r[kk] for kk in ("recipe", "method")},
                         **{kk: repr(float(r[kk])) for kk in NUM}})
        for t in json.loads((fd / f"timing_fold_{k}.json").read_text()):
            trows.append({"fold": k, **t})
        s = json.loads((fd / f"summary_fold_{k}.json").read_text())
        s["nan_test"] = json.loads((fd / f"nan_test_fold_{k}.json").read_text())
        folds[str(k)] = s
    assert len({(r["gidx"], r["recipe"]) for r in rows}) == 590 * 5, "expected 590 images x 5 masks"
    with open(HERE / "k3_per_case_metrics.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(HERE / "k3_per_case_timing.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(trows[0]))
        w.writeheader()
        w.writerows(trows)
    agg = aggregate(load_rows(HERE / "k3_per_case_metrics.csv"))
    tim = {}
    for key in ["stage1_ms", "drunet_2fwd_gpu_ms", "fwsp_1_cpu_ms", "fwsp_2_cpu_ms", "fwsp_3_cpu_ms"]:
        v = np.array([float(t[key]) for t in trows])
        tim[key] = {"median": float(np.median(v)), "mean": float(v.mean()), "p95": float(np.percentile(v, 95))}
    acc = {st: int(sum(1 for t in trows if str(t[f"fwsp_{st}_accepted"]) == "True")) for st in (1, 2, 3)}
    header = json.loads((run_dir / "run_header.json").read_text())
    header.pop("args", None)
    res = {"header": header, "aggregates": agg, "timing_ms": tim, "fwsp_gate_accepts": acc, "n_cases": len(trows),
           "folds": folds, "bootstrap": {"n_boot": N_BOOT, "seed": SEED}}
    (HERE / "k3_results.json").write_text(json.dumps(res, indent=1))
    (HERE / "SHA256SUMS").write_text("".join(f"{sha256(HERE / f)}  {f}\n" for f in FILES))
    print(f"built {len(rows)} metric rows, {len(trows)} cases; re-run k3_uq_eval.py and re-pin SHA256SUMS_SHA256")
    return 0


# ------------------------------------------------------------------ replay (stdlib only)
def same(a, b, path="") -> bool:
    if isinstance(a, dict):
        if set(a) != set(b):
            print(f"MISMATCH {path}: keys differ")
            return False
        return all([same(a[k], b[k], f"{path}.{k}") for k in a])
    if isinstance(a, list):
        return len(a) == len(b) and all([same(x, y, path) for x, y in zip(a, b)])
    if a != b and not (isinstance(a, float) and isinstance(b, (int, float))
                       and abs(a - b) <= 1e-9 * max(1.0, abs(a))):
        print(f"MISMATCH {path}: {a} vs {b}")
        return False
    return True


def check_cases(rows: list, man: dict) -> list:
    """Per-case integrity of all 2,950 cases x 6 methods. Returns a list of error strings."""
    errs = []
    fold_of = {x["gidx"]: x["fold"] for x in man["items"]}
    seq_of = {x["gidx"]: x["sequence"] for x in man["items"]}
    seq_folds: dict = {}
    for x in man["items"]:
        seq_folds.setdefault(x["sequence"], set()).add(x["fold"])
    if len(man["items"]) != 590 or sorted(fold_of) != list(range(590)):
        errs.append("manifest does not list 590 images with gidx 0..589")
    errs += [f"sequence {s} appears in folds {sorted(f)}" for s, f in seq_folds.items() if len(f) != 1]
    expected = {(g, rc, m) for g in range(590) for rc in RECIPES for m in METHODS}
    seen = [(r["gidx"], r["recipe"], r["method"]) for r in rows]
    if len(seen) != len(set(seen)) or set(seen) != expected:
        errs.append(f"case set is not 590 images x 5 recipes x 6 methods (rows={len(seen)}, unique={len(set(seen))})")
    for r in rows:
        tag = f"gidx {r['gidx']} {r['recipe']} {r['method']}"
        if r["fold"] != fold_of.get(r["gidx"]) or r["sequence"] != seq_of.get(r["gidx"]):
            errs.append(f"{tag}: fold/sequence differ from manifest")
        for p, m in (("psnr_missing", "mse_missing"), ("psnr_full", "mse_full")):
            if abs(r[p] - 10 * math.log10(r["data_range"] ** 2 / r[m])) > 1e-9:
                errs.append(f"{tag}: {p} inconsistent with {m}")
    return errs


def replay() -> int:
    t0 = time.time()
    got = sha256(HERE / "SHA256SUMS")
    pin_ok = got == SHA256SUMS_SHA256
    print(f"{'OK  ' if pin_ok else 'FAIL'} sha256 SHA256SUMS (pinned in replay_k3.py)")
    ok = pin_ok
    listed = []
    for line in (HERE / "SHA256SUMS").read_text().splitlines():
        h, f = line.split("  ", 1)
        listed.append(f)
        p = HERE / f
        good = p.is_file() and sha256(p) == h
        print(f"{'OK  ' if good else 'FAIL'} sha256 {f}")
        ok &= good
    missing = [f for f in FILES + UQ_FILES if f not in listed]
    if missing:
        print(f"FAIL files not covered by SHA256SUMS: {missing}")
        ok = False
    if not ok:
        print("TAMPER: hash mismatch")
        return 1

    man = json.loads((HERE / "k3_split_manifest.json").read_text())
    rows = load_rows(HERE / "k3_per_case_metrics.csv")
    errs = check_cases(rows, man)
    if errs:
        print("\n".join(errs[:20]))
        print(f"TAMPER: {len(errs)} per-case integrity errors")
        return 1
    print(f"OK   per-case integrity: {len(rows)} rows = 590 images x 5 masks x 6 methods; folds/sequences match "
          f"manifest; PSNR == 10*log10(range^2/MSE) within 1e-9")

    res = json.loads((HERE / "k3_results.json").read_text())
    agg = aggregate(rows)
    if not same(agg, res["aggregates"], "aggregates"):
        print("TAMPER: recomputed aggregates differ from k3_results.json")
        return 1
    n_pairs = sum(len(v) for v in agg["pairs"].values())
    print(f"OK   k3_results.json: means, medians, pooled-MSE PSNR, per-fold/per-recipe summaries and "
          f"{n_pairs} paired comparisons ({2 * n_pairs} bootstrap CIs, 5,000 resamples each) match within 1e-9")

    uq_rows = load_uq_rows(HERE / "k3_uq_per_case.csv")
    s1 = {(r["gidx"], r["recipe"]): r for r in rows if r["method"] == "stage1"}
    bad = [r for r in uq_rows if r["variant"] == "kalman" and any(
        abs(r[k] - s1[(r["gidx"], r["recipe"])][k]) > 1e-9 * max(1.0, abs(r[k]))
        for k in ("psnr_missing", "ssim_missing", "spectrum_error", "mse_missing", "data_range"))]
    if len(uq_rows) != 2950 * len(UQ_VARIANTS) or bad or any(
            r["fold"] != s1[(r["gidx"], r["recipe"])]["fold"] for r in uq_rows):
        print(f"TAMPER: uncertainty rows inconsistent with the committed Stage-1 rows ({len(bad)} bad)")
        return 1
    uq_res = json.loads((HERE / "k3_uq_results.json").read_text())
    uq_agg = uq_aggregate(uq_rows)
    if not same(uq_agg, uq_res["aggregates"], "uq_aggregates"):
        print("TAMPER: recomputed uncertainty aggregates differ from k3_uq_results.json")
        return 1
    print(f"OK   k3_uq_results.json: {len(uq_rows)} uncertainty rows; Stage-1 rows equal the committed Stage-1 "
          f"metrics; all aggregates and bootstrap CIs match within 1e-9")

    print(f"\n{'method':38s} {'PSNRmiss mean':>13s} {'median':>7s} {'PSNR(meanMSE)':>13s} {'PSNRfull':>8s} "
          f"{'SSIMmiss':>8s} {'SpecErr':>7s}")
    for m in METHODS:
        s = agg["pooled"][m]
        print(f"{LABELS[m]:38s} {s['psnr_missing_mean']:13.3f} {s['psnr_missing_median']:7.3f} "
              f"{s['psnr_of_mean_mse_missing']:13.3f} {s['psnr_full_mean']:8.3f} {s['ssim_missing_mean']:8.4f} "
              f"{s['spectrum_error_mean']:7.4f}")
    print(f"\n{'calibrated uncertainty (same cases)':38s} {'PSNRmiss':>8s} {'Cov90raw':>8s} {'Cov90':>6s} "
          f"{'CalErr':>7s} {'CRPS':>8s} {'u_r':>6s}")
    for v in UQ_VARIANTS:
        s = uq_agg["pooled"][v]
        print(f"{UQ_LABELS[v]:38s} {s['psnr_missing_mean']:8.3f} {s['cov90_raw_mean']:8.3f} {s['cov90_mean']:6.3f} "
              f"{s['calerr_mean']:7.4f} {s['crps_mean']:8.5f} {s['u_r_mean']:6.3f}")
    print(f"\nREPLAY_OK: {agg['pooled']['stage1']['n_cases']} out-of-fold cases, all hashes, per-case checks and "
          f"aggregates match ({time.time() - t0:.1f} s, Python {sys.version.split()[0]}, stdlib only)")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--build", type=Path)
    g.add_argument("--replay", action="store_true")
    a = ap.parse_args()
    sys.exit(build(a.build) if a.build else replay())
