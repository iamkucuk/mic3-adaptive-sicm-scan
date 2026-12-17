#!/usr/bin/env python3
"""Pure-stdlib replay of the K=3 DRUNet calibrated-uncertainty rows and the slope-weighted hop-time study.

Run: env -i /usr/bin/python3 replay_k3_drunet_uq.py        (no numpy, no network; Python >= 3.8)

1. Checks the SHA-256 of SHA256SUMS itself (pinned below) and of every file it lists, including the
   committed inputs it reads from ../drunet_fwsp_k3 and ../predict_to_omit and the replay_k3.py it imports.
2. DRUNet uncertainty (k3_drunet_uq_per_case.csv.gz -> k3_drunet_uq_results.json):
   - complete case set (590 images x 5 recipes x 6 variants), fold and sequence equal to k3_split_manifest.json;
   - DRUNet point metrics equal the committed k3_per_case_metrics.csv row "drunet_ft" (|dPSNR| < 0.01 dB);
     the JSON's recorded NaN-poisoning test must be 30 cases with max difference 0 and finite outputs;
   - every aggregate and 5,000-resample cluster-bootstrap CI recomputed (bit-exact numpy RNG port from
     replay_k3.py) and compared with the JSON (relative tolerance 1e-9).
3. Hop time (hoptime_per_frame.csv -> hoptime_results.json):
   - at the committed budgets (keep 50% / 25%) every strategy's PSNR equals the committed
     ../predict_to_omit/artifacts/heldout_frames_keep{50,25}.csv (|dPSNR| < 1e-6 dB, 45 frames each);
   - hop counts equal round(keep * H * W) (1D whole-row planners: within one row off the 50%/25% budgets);
     time fractions recomputed from the per-frame slope sums;
   - every equal-time and equal-quality aggregate recomputed and compared with the JSON.
Exit 0 when everything matches, exit 1 on any hash, case or number mismatch.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
K3 = HERE.parent / "drunet_fwsp_k3"
PTO = HERE.parent / "predict_to_omit"
sys.path.insert(0, str(K3))
sys.dont_write_bytecode = True
import replay_k3 as RK  # noqa: E402  (stdlib only; its SHA-256 is pinned through SHA256SUMS)

SHA256SUMS_SHA256 = "a8b0224b38a350c052c2dfc6236867d27e2d2c5fa0b23826d42e1bb1da682db9"
DRU_VARIANTS = ["dru_kal", "dru_het", "dru_res", "dru_tta4", "dru_tta8", "dru_mix"]
DRU_LABELS = {
    "dru_kal": "DRUNet-ft + Kalman posterior std",
    "dru_het": "DRUNet-ft + local std around the DRUNet fill",
    "dru_res": "DRUNet-ft + smoothed |Stage-2 residual|",
    "dru_tta4": "DRUNet-ft + 4-flip TTA std",
    "dru_tta8": "DRUNet-ft + 8-dihedral TTA std",
    "dru_mix": "DRUNet-ft + out-of-fold mixture (kal, het, res, tta4)",
}
BASE_VARIANTS = ["bih_edt", "bih_het", "kalman"]
UQ_PAIR_METRICS = (("crps", False), ("calerr", False), ("u_r", True), ("width90", False))
PARITY_TOL_DB = 0.01
REL_TOL = 1e-9


def uq_summary(rs: list) -> dict:
    return {
        "n_cases": len(rs),
        "psnr_missing_mean": RK.mean(r["psnr_missing"] for r in rs),
        "psnr_of_mean_mse_missing": 10 * math.log10(1.0 / RK.mean(r["mse_missing"] / r["data_range"] ** 2 for r in rs)),
        "ssim_missing_mean": RK.mean(r["ssim_missing"] for r in rs),
        "spectrum_error_mean": RK.mean(r["spectrum_error"] for r in rs),
        "cov90_raw_mean": RK.mean(r["cov90_raw"] for r in rs),
        "cov90_mean": RK.mean(r["cov90"] for r in rs),
        "cov90_median": RK.median([r["cov90"] for r in rs]),
        "pooled_pixel_cov90": math.fsum(r["cov90"] * r["n_missing"] for r in rs) / sum(r["n_missing"] for r in rs),
        "calerr_mean": RK.mean(r["calerr"] for r in rs),
        "crps_mean": RK.mean(r["crps"] for r in rs),
        "crps_median": RK.median([r["crps"] for r in rs]),
        "width90_mean": RK.mean(r["width90"] for r in rs),
        "u_r_mean": RK.mean(r["u_r"] for r in rs),
        "u_r_median": RK.median([r["u_r"] for r in rs]),
        "n_u_floored_pixels": sum(r["n_u_floored"] for r in rs),
    }


def drunet_uq_aggregate(dru_rows: list, base_rows: list) -> dict:
    allv = DRU_VARIANTS + BASE_VARIANTS
    by = {v: sorted([r for r in dru_rows + base_rows if r["variant"] == v], key=lambda r: (r["gidx"], r["recipe"]))
          for v in allv}
    keys = [(r["gidx"], r["recipe"]) for r in by["kalman"]]
    for v in allv:
        assert [(r["gidx"], r["recipe"]) for r in by[v]] == keys, f"case set differs for {v}"
    out = {"pooled": {v: uq_summary(by[v]) for v in allv}, "per_fold": {}, "per_recipe": {}, "pairs": {}}
    for k in sorted({r["fold"] for r in by["kalman"]}):
        out["per_fold"][str(k)] = {v: uq_summary([r for r in by[v] if r["fold"] == k]) for v in allv}
    for rc in sorted({r["recipe"] for r in by["kalman"]}):
        out["per_recipe"][rc] = {v: uq_summary([r for r in by[v] if r["recipe"] == rc]) for v in allv}
    img = [r["gidx"] for r in by["kalman"]]
    seq = [r["sequence"] for r in by["kalman"]]
    out["pairs"]["drunet_ft_vs_bih_het"] = {"psnr_missing": RK.paired(by["dru_kal"], by["bih_het"], "psnr_missing", True, img, seq)}
    out["pairs"]["drunet_ft_vs_kalman"] = {"psnr_missing": RK.paired(by["dru_kal"], by["kalman"], "psnr_missing", True, img, seq)}
    for a in DRU_VARIANTS:
        for b in ("bih_het", "kalman"):
            out["pairs"][f"{a}_vs_{b}"] = {m: RK.paired(by[a], by[b], m, hib, img, seq) for m, hib in UQ_PAIR_METRICS}
    return out


def load_uq_rows(path: Path) -> list:
    """replay_k3.load_uq_rows, also for the gzip-compressed per-case CSV."""
    if path.suffix != ".gz":
        return RK.load_uq_rows(path)
    import gzip
    with gzip.open(path, "rt", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k in ("fold", "gidx", "n_missing", "n_u_floored"):
            r[k] = int(r[k])
        for k in RK.UQ_NUM:
            r[k] = float(r[k])
    return rows


# ------------------------------------------------------------------ slope-weighted hop time
C_VALUES = [0.0, 0.5, 1.0, 2.0, 4.0]
HOP_STRATS = ["uniform_2d_grid_fp", "single_sweep_hybrid_pc", "single_sweep_hybrid_fp", "mode1_hybrid_fp",
              "mode2_scout_zoom_fp"]
HOP_LABELS = {"uniform_2d_grid_fp": "uniform 2D grid", "single_sweep_hybrid_pc": "1D single-sweep hybrid (PConv-V2)",
              "single_sweep_hybrid_fp": "1D single-sweep hybrid (Fast-Physics)",
              "mode1_hybrid_fp": "Mode 1 hybrid (0 revisits)", "mode2_scout_zoom_fp": "Mode 2 scout+zoom (1 revisit pass)"}
BASELINES = ["uniform_2d_grid_fp", "single_sweep_hybrid_pc"]
ADAPTIVE = ["mode1_hybrid_fp", "mode2_scout_zoom_fp"]
REF_KEEPS = [0.5, 0.25]
SLOPES = ["smooth", "raw"]
FULL_RANGE = 65535.0
HOP_PARITY_TOL_DB = 1e-6


def load_hop_rows(path: Path) -> list:
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k in ("frame_idx", "H", "W", "n_target", "n_hops"):
            r[k] = int(r[k])
        for k in ("keep", "sum_g_smooth", "sum_g_raw", "psnr", "mse", "ssim"):
            r[k] = float(r[k])
    return rows


def tau(r: dict, c: float, slope: str) -> float:
    return (r["n_hops"] + c * r["sum_g_" + slope]) / (r["H"] * r["W"] * (1.0 + c))


def curve(rs: list, c: float, slope: str) -> list:
    """(tau, psnr) operating points of one strategy on one frame, ordered by time fraction. Adaptive planners
    can spend less time at a larger keep (they pick flatter pixels), so ordering is by time, not by keep."""
    pts = sorted((tau(r, c, slope), r["psnr"]) for r in rs)
    assert all(b[0] > a[0] for a, b in zip(pts, pts[1:])), "two operating points with identical time"
    return pts


def keep_order_inversions(rs: list, c: float, slope: str) -> int:
    t = [tau(r, c, slope) for r in sorted(rs, key=lambda r: r["keep"])]
    return sum(1 for a, b in zip(t, t[1:]) if b <= a)


def psnr_at(pts: list, t: float):
    if t < pts[0][0] or t > pts[-1][0]:
        return None
    for (t0, p0), (t1, p1) in zip(pts, pts[1:]):
        if t0 <= t <= t1:
            return p0 + (p1 - p0) * (t - t0) / (t1 - t0)
    return pts[-1][1]


def time_to_reach(pts: list, target: float):
    """Smallest tau where the piecewise-linear PSNR(tau) curve reaches target: (tau, censor) with censor
    'lower' (already reached at the smallest keep), 'upper' (never reached up to the largest keep) or ''."""
    if pts[0][1] >= target:
        return pts[0][0], "lower"
    for (t0, p0), (t1, p1) in zip(pts, pts[1:]):
        if p0 < target <= p1:
            return t0 + (t1 - t0) * (target - p0) / (p1 - p0), ""
    return pts[-1][0], "upper"


def pooled_psnr(ps: list) -> float:
    return 10 * math.log10(FULL_RANGE ** 2 / RK.mean(FULL_RANGE ** 2 / 10 ** (p / 10) for p in ps))


def hoptime_aggregate(rows: list) -> dict:
    frames = sorted({(r["sequence"], r["frame_idx"]) for r in rows})
    keeps = sorted({r["keep"] for r in rows})
    idx = {}
    for r in rows:
        idx.setdefault((r["sequence"], r["frame_idx"], r["strategy"]), []).append(r)
    for key, rs in idx.items():
        assert sorted(x["keep"] for x in rs) == keeps, f"keep grid incomplete for {key}"
        for x in rs:
            assert x["n_target"] == int(round(x["keep"] * x["H"] * x["W"])), f"hop target wrong {key}"
            exact = not key[2].startswith("single_sweep") or x["keep"] in (0.5, 0.25)
            assert abs(x["n_hops"] - x["n_target"]) < (1 if exact else x["W"]), f"hop budget mismatch {key}"
    fid = [f"{s}|{t}" for s, t in frames]
    out = {"n_frames": len(frames), "keeps": keeps, "equal_hops": {}, "equal_time": {}, "equal_quality": {},
           "summary_lines": []}

    def at(f, s, keep):
        return next(x for x in idx[(f[0], f[1], s)] if abs(x["keep"] - keep) < 1e-12)

    for slope in SLOPES:
        for c in C_VALUES:
            ck = f"{slope}|c={c:g}"
            eh = {}
            for K in REF_KEEPS:
                eh[f"keep={K:g}"] = {s: {
                    "mean_g_measured": RK.mean(at(f, s, K)["sum_g_" + slope] / at(f, s, K)["n_hops"] for f in frames),
                    "time_fraction_mean": RK.mean(tau(at(f, s, K), c, slope) for f in frames),
                    "speedup_vs_full_raster_mean": RK.mean(1.0 / tau(at(f, s, K), c, slope) for f in frames),
                    "time_vs_uniform_2d_grid_mean": RK.mean(tau(at(f, s, K), c, slope) /
                                                            tau(at(f, "uniform_2d_grid_fp", K), c, slope) for f in frames),
                    "psnr_mean": RK.mean(at(f, s, K)["psnr"] for f in frames)} for s in HOP_STRATS}
            eh["keep_order_inversions"] = {s: sum(keep_order_inversions(idx[(f[0], f[1], s)], c, slope) for f in frames)
                                           for s in HOP_STRATS}
            out["equal_hops"][ck] = eh
            et, eq = {}, {}
            for base in BASELINES:
                for K in REF_KEEPS:
                    for s in ADAPTIVE + [b for b in BASELINES if b != base]:
                        d, ps, pb, fl, cens = [], [], [], [], 0
                        sp, lo_c, hi_c = [], 0, 0
                        for f, name in zip(frames, fid):
                            rb = at(f, base, K)
                            tb = tau(rb, c, slope)
                            pts = curve(idx[(f[0], f[1], s)], c, slope)
                            p = psnr_at(pts, tb)
                            if p is None:
                                cens += 1
                            else:
                                d.append(p - rb["psnr"])
                                ps.append(p)
                                pb.append(rb["psnr"])
                                fl.append(name)
                            t_need, cz = time_to_reach(pts, rb["psnr"])
                            lo_c += cz == "lower"
                            hi_c += cz == "upper"
                            sp.append(tb / t_need)
                        key = f"{s}_vs_{base}@keep={K:g}"
                        lo, hi = RK.cluster_boot(d, fl, RK.SEED) if d else (None, None)
                        et[key] = {"n_frames": len(d), "n_outside_time_range": cens, "psnr_mean": RK.mean(ps) if ps else None,
                                   "base_psnr_mean": RK.mean(pb) if pb else None,
                                   "delta_psnr_mean": RK.mean(d) if d else None,
                                   "delta_psnr_median": RK.median(d) if d else None,
                                   "delta_pooled_mse_psnr": pooled_psnr(ps) - pooled_psnr(pb) if ps else None,
                                   "ci95_frame_bootstrap": [lo, hi], "wins": sum(1 for v in d if v > 0),
                                   "losses": sum(1 for v in d if v < 0)}
                        eq[key] = {"speedup_median": RK.median(sp), "speedup_min": min(sp), "speedup_max": max(sp),
                                   "n_lower_bound": lo_c, "n_upper_bound": hi_c, "n_frames": len(sp)}
            out["equal_time"][ck] = et
            out["equal_quality"][ck] = eq
            if slope == "smooth":
                for K in REF_KEEPS:
                    for s in ADAPTIVE:
                        e = et[f"{s}_vs_uniform_2d_grid_fp@keep={K:g}"]
                        q = eq[f"{s}_vs_uniform_2d_grid_fp@keep={K:g}"]
                        out["summary_lines"].append(
                            f"c={c:g} keep={K:g} {s}: equal-time dPSNR vs uniform_2d_grid "
                            f"{e['delta_psnr_mean']:+.2f} dB ({e['wins']}/{e['n_frames']} wins, {e['n_outside_time_range']} "
                            f"outside range); equal-quality speedup median {q['speedup_median']:.2f}x")
    return out


# ------------------------------------------------------------------ replay
def close(a, b, path="") -> list:
    if isinstance(a, dict):
        if not isinstance(b, dict) or set(a) != set(b):
            return [f"{path}: keys differ"]
        return [m for k in a for m in close(a[k], b[k], f"{path}.{k}")]
    if isinstance(a, list):
        if not isinstance(b, list) or len(a) != len(b):
            return [f"{path}: length differs"]
        return [m for i, (x, y) in enumerate(zip(a, b)) for m in close(x, y, f"{path}[{i}]")]
    if isinstance(a, float) or isinstance(b, float):
        if a is None or b is None:
            return [] if a is b else [f"{path}: {a} != {b}"]
        ok = abs(a - b) <= REL_TOL * max(1.0, abs(a), abs(b))
        return [] if ok else [f"{path}: {a!r} != {b!r}"]
    return [] if a == b else [f"{path}: {a!r} != {b!r}"]


def replay() -> int:
    fails = []
    sums = HERE / "SHA256SUMS"
    if RK.sha256(sums) != SHA256SUMS_SHA256:
        print("FAIL: SHA256SUMS itself was modified")
        return 1
    for line in sums.read_text().splitlines():
        h, name = line.split("  ", 1)
        if RK.sha256(HERE / name) != h:
            fails.append(f"hash mismatch: {name}")
    if fails:
        print("\n".join("FAIL: " + f for f in fails))
        return 1
    print("hashes: SHA256SUMS and every file it lists match")

    # ---- DRUNet calibrated uncertainty
    man = json.loads((K3 / "k3_split_manifest.json").read_text())
    fold_of = {x["gidx"]: x["fold"] for x in man["items"]}
    seq_of = {x["gidx"]: x["sequence"] for x in man["items"]}
    dru = load_uq_rows(HERE / "k3_drunet_uq_per_case.csv.gz")
    base = load_uq_rows(K3 / "k3_uq_per_case.csv")
    want = {(g, rc, v) for g in fold_of for rc in RK.RECIPES for v in DRU_VARIANTS}
    got = [(r["gidx"], r["recipe"], r["variant"]) for r in dru]
    if len(got) != len(want) or set(got) != want:
        fails.append("DRUNet case set is not 590 images x 5 recipes x 6 variants")
    for r in dru:
        if r["fold"] != fold_of[r["gidx"]] or r["sequence"] != seq_of[r["gidx"]]:
            fails.append(f"fold/sequence of gidx {r['gidx']} differs from the manifest")
            break
    seqs_per_fold = {}
    for g, k in fold_of.items():
        seqs_per_fold.setdefault(seq_of[g], set()).add(k)
    if any(len(v) != 1 for v in seqs_per_fold.values()):
        fails.append("a sequence appears in two folds")
    committed = {(r["gidx"], r["recipe"]): r for r in RK.load_rows(K3 / "k3_per_case_metrics.csv") if r["method"] == "drunet_ft"}
    worst = max(abs(r["psnr_missing"] - committed[(r["gidx"], r["recipe"])]["psnr_missing"]) for r in dru)
    if worst >= PARITY_TOL_DB:
        fails.append(f"DRUNet PSNR differs from committed k3_per_case_metrics.csv by {worst} dB")
    print(f"DRUNet parity vs committed K=3 table: max |dPSNR| = {worst:.2e} dB over {len(dru) // 6} cases")
    res = json.loads((HERE / "k3_drunet_uq_results.json").read_text())
    if abs(res["header"]["parity_max_abs_dpsnr_db"]["drunet_ft"] - worst) > 1e-12:
        fails.append("parity recorded in the JSON differs from the CSV")
    nt = res["header"]["nan_poisoning"]
    if not (nt["cases"] == 30 and nt["max_abs_diff"] == 0.0 and nt["all_outputs_finite"]):
        fails.append("NaN-poisoning record is not 30 cases with max diff 0 and finite outputs")
    fails += close(drunet_uq_aggregate(dru, base), res["aggregates"], "drunet_uq")
    print("DRUNet uncertainty aggregates and bootstrap CIs recomputed")

    # ---- hop time
    hop = load_hop_rows(HERE / "hoptime_per_frame.csv")
    n_par = 0
    for K, fn in ((0.5, "heldout_frames_keep50.csv"), (0.25, "heldout_frames_keep25.csv")):
        with open(PTO / "artifacts" / fn, newline="") as fh:
            com = {(r["sequence"], int(r["frame_idx"])): r for r in csv.DictReader(fh)}
        for r in hop:
            if abs(r["keep"] - K) < 1e-12:
                c = com[(r["sequence"], r["frame_idx"])]
                if abs(r["psnr"] - float(c[r["strategy"] + "_PSNR"])) > HOP_PARITY_TOL_DB or r["n_hops"] != int(c["n_hops"]):
                    fails.append(f"hop-time row differs from committed {fn}: {r['sequence']} t={r['frame_idx']} {r['strategy']}")
                n_par += 1
    if n_par != 2 * 45 * len(HOP_STRATS):
        fails.append(f"expected {2 * 45 * len(HOP_STRATS)} committed-budget rows, found {n_par}")
    print(f"hop time: {n_par} rows at keep 0.50/0.25 equal the committed development CSVs (tolerance {HOP_PARITY_TOL_DB} dB)")
    hres = json.loads((HERE / "hoptime_results.json").read_text())
    fails += close(hoptime_aggregate(hop), hres["aggregates"], "hoptime")
    print("hop-time aggregates recomputed")
    if fails:
        print("\n".join("FAIL: " + f for f in fails[:40]))
        return 1
    print("REPLAY OK: every hash, case and number matches")
    return 0


if __name__ == "__main__":
    sys.exit(replay())
