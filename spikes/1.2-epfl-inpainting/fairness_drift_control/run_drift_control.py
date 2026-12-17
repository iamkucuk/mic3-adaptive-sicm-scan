#!/usr/bin/env python3
"""Equal-footing drift control for Mode 1 vs Mode 2 (Challenge 1.2). Protocol: PREREG.md.

Arms per held-out frame, budget (keep 50% / 25%) and total rigid lateral shift dx in {0, 1, 2, 4, 8}:
  naive_m2       Mode 2: Pass 1 on gt, Pass 2 on gt_sh, stale Pass-1 samples kept (published arm).
  registered_m2  Same measurements; one integer 2-D shift estimated from observed pixels only
                 (masked phase_cross_correlation), Pass-1 samples moved by it (Arm A, new).
  static_m1      Mode 1 Hybrid sweep of gt_sh, stale prev_rec chain (published arm).
  drifted_m1     Mode 1 Hybrid sweep of a row-sheared frame (row y shifted by dx*y/(H-1)),
                 same stale prev_rec chain (Arm B, new).
  uniform_2d_grid  drift-free baseline, recomputed live on gt.
  hyb1d_pc / hyb1d_fp  drift-free 1D single_sweep_hybrid, copied from committed per-frame CSVs.
All arms use the frozen planners and the same harmonic solver (gate_outliers=False). Mode 1/2 arms are
scored against gt_sh; drifted_m1 is additionally scored against its sheared frame (diagnostic only).

  --gate-only  recompute only the published arms and compare with the committed per-frame values.
  --selftest   synthetic-surface check of registration sign and shear endpoints (no held-out data).
  (default)    full single run; refuses to write artifacts if the reproduction gate fails.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
SPIKE = HERE.parent
P2O = SPIKE / "predict_to_omit"
for _p in (str(P2O), str(SPIKE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
from scipy.ndimage import shift as nd_shift  # noqa: E402
from skimage.registration import phase_cross_correlation  # noqa: E402

from metrics_utils import compute_metrics  # noqa: E402
from planners_2d import (  # noqa: E402
    exact_hop_budget,
    make_uniform_2d_grid_mask,
    run_mode1_online_2d_scan,
    run_mode2_scout_zoom_scan,
)
from solvers_2d import reconstruct_fast_physics_2d  # noqa: E402

SHIFTS = (0, 1, 2, 4, 8)
PUBLISHED_SHIFTS = (2, 4, 8)
KEEPS = (50, 25)
GATE_TOL_DB = 1e-6
FULL_RANGE = 65535.0
ARMS = ["naive_m2", "registered_m2", "static_m1", "drifted_m1", "drifted_m1_shearref",
        "uniform_2d_grid", "hyb1d_pc", "hyb1d_fp"]
WIN_PAIRS = {
    "W1": ("registered_m2", "drifted_m1"),
    "W2": ("naive_m2", "static_m1"),
    "W3": ("registered_m2", "naive_m2"),
    "W4": ("drifted_m1", "static_m1"),
    "W5": ("registered_m2", "uniform_2d_grid"),
    "W6": ("registered_m2", "hyb1d_pc"),
    "W7": ("drifted_m1", "uniform_2d_grid"),
    "W8": ("drifted_m1", "hyb1d_pc"),
}


def _single_thread() -> None:
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[k] = "1"


def _solve(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Harmonic solver on observed pixels only (unobserved values zeroed before the call)."""
    rec, _ = reconstruct_fast_physics_2d(np.where(mask, 0.0, img), mask, gate_outliers=False)
    return rec


def _score(ref: np.ndarray, rec: np.ndarray, mask: np.ndarray) -> tuple[float, float, float]:
    mt = compute_metrics(ref, rec, mask)
    return float(mt["full_PSNR"]), float(mt["full_MSE"]), float(ref.max() - ref.min())


def sheared_frame(gt: np.ndarray, dx: int) -> np.ndarray:
    """Row y = row y of shift(gt, (0, dx*y/(H-1))), order=1, mode='nearest' (Arm B)."""
    H = gt.shape[0]
    out = np.empty_like(gt)
    for y in range(H):
        s = dx * y / float(H - 1)
        out[y] = nd_shift(gt[y:y + 1, :], (0.0, s), order=1, mode="nearest")[0]
    return out


def register_mode2(o: dict[str, Any]) -> dict[str, Any]:
    """Arm A: estimate one integer 2-D shift from observed Pass-1 vs Pass-2 samples, move Pass-1 samples."""
    obs = o["obs_img_full"]
    p1 = ~o["mask_pass1"]
    p2 = o["mask_pass1"] & ~o["mask_full"]
    H, W = obs.shape
    ys = np.flatnonzero(p1.any(axis=1))
    xs = np.flatnonzero(p1.any(axis=0))
    grid = np.zeros((H, W), bool)
    grid[np.ix_(ys, xs)] = True
    if not np.array_equal(p1, grid):
        raise RuntimeError("Pass-1 mask is not a separable grid")
    sub = obs[np.ix_(ys, xs)]
    tmp = np.stack([np.interp(np.arange(W, dtype=float), xs, row) for row in sub])
    ref = np.stack([np.interp(np.arange(H, dtype=float), ys, tmp[:, j]) for j in range(W)], axis=1)
    mov = np.where(p2, obs, 0.0)
    shift, _, _ = phase_cross_correlation(ref, mov, reference_mask=np.ones((H, W), bool), moving_mask=p2)
    dy, dxe = (-int(round(float(v))) for v in shift)

    py, px = np.nonzero(p1)
    ny, nx = py + dy, px + dxe
    inside = (ny >= 0) & (ny < H) & (nx >= 0) & (nx < W)
    coll = np.zeros_like(inside)
    coll[inside] = p2[ny[inside], nx[inside]]
    keep = inside & ~coll
    img = np.where(p2, obs, 0.0)
    obs_reg = p2.copy()
    img[ny[keep], nx[keep]] = obs[py[keep], px[keep]]
    obs_reg[ny[keep], nx[keep]] = True
    return {
        "mask": ~obs_reg, "img": img, "est_dy": dy, "est_dx": dxe,
        "p1_kept": int(keep.sum()), "p1_drop_outside": int((~inside).sum()),
        "p1_drop_collision": int(coll.sum()), "n_used": int(obs_reg.sum()),
    }


def selftest() -> int:
    """Synthetic-surface check (no held-out data): registration sign and shear endpoints."""
    from scipy.ndimage import gaussian_filter
    rng = np.random.default_rng(0)
    yy, xx = np.indices((200, 300))
    gt = 20000 * np.exp(-(((yy - 90) / 40.0) ** 2 + ((xx - 140) / 60.0) ** 2))
    gt += 8000 * np.exp(-(((yy - 140) / 15.0) ** 2 + ((xx - 200) / 20.0) ** 2))
    gt += gaussian_filter(rng.normal(0, 3000, gt.shape), 3)
    ok = True
    for keep in (0.50, 0.25):
        for dx in SHIFTS:
            gt_sh = nd_shift(gt, (0.0, float(dx)), order=1, mode="nearest")
            reg = register_mode2(run_mode2_scout_zoom_scan(gt, keep_frac=keep, n_audit=0, pass2_gt=gt_sh))
            g_sh = sheared_frame(gt, dx)
            good = (reg["est_dy"], reg["est_dx"]) == (0, dx) and np.array_equal(g_sh[0], gt[0]) and np.array_equal(g_sh[-1], gt_sh[-1])
            ok &= good
            print(f"  selftest keep={keep} dx={dx}: est=({reg['est_dy']},{reg['est_dx']}) used={reg['n_used']} {'ok' if good else 'FAIL'}")
    return 0 if ok else 1


def _worker(task: tuple) -> list[dict[str, Any]]:
    _single_thread()
    seq, frames, keep_pct, mode1_params, gate_only = task
    keep = keep_pct / 100.0
    H, W = frames.shape[1:]
    n_hops = exact_hop_budget((H, W), keep)
    m_u2d = make_uniform_2d_grid_mask((H, W), keep)
    shifts = (0,) + PUBLISHED_SHIFTS if gate_only else SHIFTS
    rows: list[dict[str, Any]] = []
    st = (None, None)
    for t in range(len(frames)):
        gt = frames[t].astype(np.float64)
        pr, ppr = st
        o1 = run_mode1_online_2d_scan(gt, keep_frac=keep, prev_rec=pr if t > 0 else None,
                                      prev_prev_rec=ppr if t > 0 else None, params=mode1_params, n_audit=0)
        rec1, _ = reconstruct_fast_physics_2d(gt, o1["mask_full"], gate_outliers=False)
        st = (rec1, pr)
        if t == 0:
            continue
        u2d = _score(gt, _solve(gt, m_u2d), m_u2d)
        for dx in shifts:
            gt_sh = gt if dx == 0 else nd_shift(gt, (0.0, float(dx)), order=1, mode="nearest")
            r: dict[str, Any] = {"sequence": seq, "frame_idx": t, "keep_pct": keep_pct, "dx": dx,
                                 "H": H, "W": W, "n_hops": n_hops}
            o2 = run_mode2_scout_zoom_scan(gt, keep_frac=keep, n_audit=0, pass2_gt=gt_sh)
            r["naive_m2_PSNR"], r["naive_m2_MSE"], r["ref_range"] = _score(gt_sh, _solve(o2["obs_img_full"], o2["mask_full"]), o2["mask_full"])
            os1 = run_mode1_online_2d_scan(gt_sh, keep_frac=keep, prev_rec=pr, prev_prev_rec=ppr, params=mode1_params, n_audit=0)
            r["static_m1_PSNR"], r["static_m1_MSE"], _ = _score(gt_sh, _solve(gt_sh, os1["mask_full"]), os1["mask_full"])
            for tag, mk in (("naive_m2", o2["mask_full"]), ("static_m1", os1["mask_full"]), ("u2d", m_u2d)):
                if int((~mk).sum()) != n_hops:
                    raise RuntimeError(f"budget mismatch {tag} {seq} t={t} dx={dx}")
            r["uniform_2d_grid_PSNR"], r["uniform_2d_grid_MSE"], r["gt_range"] = u2d
            if not gate_only:
                reg = register_mode2(o2)
                r["registered_m2_PSNR"], r["registered_m2_MSE"], _ = _score(gt_sh, _solve(reg["img"], reg["mask"]), reg["mask"])
                for k in ("est_dy", "est_dx", "p1_kept", "p1_drop_outside", "p1_drop_collision", "n_used"):
                    r[f"reg_{k}"] = reg[k]
                g_sh = gt if dx == 0 else sheared_frame(gt, dx)
                if not (np.array_equal(g_sh[0], gt[0]) and np.array_equal(g_sh[-1], gt_sh[-1])):
                    raise RuntimeError("sheared frame endpoints do not match gt / gt_sh")
                od = run_mode1_online_2d_scan(g_sh, keep_frac=keep, prev_rec=pr, prev_prev_rec=ppr, params=mode1_params, n_audit=0)
                if int((~od["mask_full"]).sum()) != n_hops or od["revisits"] != 0:
                    raise RuntimeError(f"drifted_m1 budget/revisit failure {seq} t={t} dx={dx}")
                rec_d = _solve(g_sh, od["mask_full"])
                r["drifted_m1_PSNR"], r["drifted_m1_MSE"], _ = _score(gt_sh, rec_d, od["mask_full"])
                r["drifted_m1_shearref_PSNR"], r["drifted_m1_shearref_MSE"], r["shear_range"] = _score(g_sh, rec_d, od["mask_full"])
            rows.append(r)
        print(f"  [keep={keep_pct}%] {seq} t={t} done", flush=True)
    return rows


def _read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def published_values() -> tuple[dict, dict]:
    """(seq, t, keep, dx) -> (static_m1, naive_m2) PSNR, and (seq, t, keep) -> frame-CSV row."""
    drift, frames = {}, {}
    for kp in KEEPS:
        for row in _read_csv(P2O / "artifacts" / f"heldout_drift_keep{kp}.csv"):
            drift[(row["sequence"], int(row["frame_idx"]), kp, int(row["drift_px"]))] = (
                float(row["mode1_hybrid_PSNR"]), float(row["mode2_scout_PSNR"]))
        for row in _read_csv(P2O / "artifacts" / f"heldout_frames_keep{kp}.csv"):
            frames[(row["sequence"], int(row["frame_idx"]), kp)] = row
    return drift, frames


def gate(rows: list[dict[str, Any]], drift: dict, frames: dict) -> dict[str, Any]:
    worst, n = 0.0, 0
    for r in rows:
        key = (r["sequence"], r["frame_idx"], r["keep_pct"])
        fr = frames[key]
        pairs = [(r["uniform_2d_grid_PSNR"], float(fr["uniform_2d_grid_fp_PSNR"]))]
        if r["dx"] == 0:
            pairs += [(r["static_m1_PSNR"], float(fr["mode1_hybrid_fp_PSNR"])),
                      (r["naive_m2_PSNR"], float(fr["mode2_scout_zoom_fp_PSNR"]))]
        if r["dx"] in PUBLISHED_SHIFTS:
            m1, m2 = drift[key + (r["dx"],)]
            pairs += [(r["static_m1_PSNR"], m1), (r["naive_m2_PSNR"], m2)]
        for got, ref in pairs:
            worst = max(worst, abs(got - ref))
            n += 1
    return {"n_checked": n, "max_abs_diff_dB": worst, "tolerance_dB": GATE_TOL_DB, "passed": bool(worst <= GATE_TOL_DB)}


def _psnr_of_mse(m: float) -> float:
    return float("inf") if m <= 0 else 10.0 * math.log10(FULL_RANGE ** 2 / m)


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for kp in KEEPS:
        for dx in SHIFTS:
            sel = [r for r in rows if r["keep_pct"] == kp and r["dx"] == dx]
            if len(sel) != 45:
                raise RuntimeError(f"keep {kp} dx {dx}: {len(sel)} frames, expected 45")
            arms = {}
            for a in ARMS:
                ps = [float(r[f"{a}_PSNR"]) for r in sel]
                ms = [float(r[f"{a}_MSE"]) for r in sel]
                mean_mse = math.fsum(ms) / len(ms)
                arms[a] = {"mean_PSNR": math.fsum(ps) / len(ps), "median_PSNR": float(np.median(ps)),
                           "pooled_MSE_PSNR": _psnr_of_mse(mean_mse), "mean_MSE": mean_mse}
            wins = {}
            for wid, (a, b) in WIN_PAIRS.items():
                pa = [float(r[f"{a}_PSNR"]) for r in sel]
                pb = [float(r[f"{b}_PSNR"]) for r in sel]
                wins[wid] = {"a": a, "b": b, "a_wins": sum(x > y for x, y in zip(pa, pb)),
                             "b_wins": sum(x < y for x, y in zip(pa, pb)), "ties": sum(x == y for x, y in zip(pa, pb))}
            hits = sum(int(r["reg_est_dy"]) == 0 and int(r["reg_est_dx"]) == dx for r in sel)
            est = {}
            for r in sel:
                k = f"({int(r['reg_est_dy'])},{int(r['reg_est_dx'])})"
                est[k] = est.get(k, 0) + 1
            a, b = arms["drifted_m1"], arms["registered_m2"]
            keys = ("mean_PSNR", "median_PSNR", "pooled_MSE_PSNR")
            w1 = wins["W1"]
            if all(a[k] > b[k] for k in keys) and w1["b_wins"] > 22:
                reading = "survives"
            elif all(b[k] > a[k] for k in keys) and w1["a_wins"] > 22:
                reading = "reversed"
            else:
                reading = "mixed"
            out[f"keep_{kp}/dx_{dx}"] = {
                "keep_pct": kp, "dx": dx, "n_frames": len(sel), "arms": arms, "wins": wins,
                "registration": {"exact_hits": hits, "estimated_shift_counts": dict(sorted(est.items()))},
                "reading": reading,
            }
    return out


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    _single_thread()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gate-only", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)
    if args.selftest:
        return selftest()
    t0 = time.perf_counter()

    val = json.loads((P2O / "artifacts" / "val_killtest_summary.json").read_text())
    mode1_params = val["frozen_constants"]["mode1_params"]
    pack = np.load(SPIKE / "artifacts" / "replay_adaptive_pack.npz")
    meta = json.loads(str(pack["meta_json"]))
    tasks = [(s, pack[s], kp, mode1_params, args.gate_only) for kp in KEEPS for s in meta]
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, len(tasks)))) as ex:
        rows = [r for part in ex.map(_worker, tasks) for r in part]

    drift, frames = published_values()
    g = gate(rows, drift, frames)
    print(f"[gate] {g}", flush=True)
    if not g["passed"]:
        print("[gate] FAILED: published arms not reproduced; no artifact written.", file=sys.stderr)
        return 1
    if args.gate_only:
        return 0

    for r in rows:  # drift-free 1D hybrid baselines copied from the committed per-frame CSVs
        fr = frames[(r["sequence"], r["frame_idx"], r["keep_pct"])]
        for a, col in (("hyb1d_pc", "single_sweep_hybrid_pc"), ("hyb1d_fp", "single_sweep_hybrid_fp")):
            r[f"{a}_PSNR"], r[f"{a}_MSE"] = float(fr[f"{col}_PSNR"]), float(fr[f"{col}_MSE"])

    art = HERE / "artifacts"
    art.mkdir(exist_ok=True)
    rows.sort(key=lambda r: (r["keep_pct"] != 50, r["sequence"], r["frame_idx"], r["dx"]))
    for kp in KEEPS:
        sel = [r for r in rows if r["keep_pct"] == kp]
        with open(art / f"drift_control_frames_keep{kp}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(sel[0].keys()), lineterminator="\n")
            w.writeheader()
            w.writerows(sel)
    summary = {
        "protocol": "fairness_drift_control/PREREG.md",
        "shifts": list(SHIFTS), "keeps": list(KEEPS), "arms": ARMS, "win_pairs": {k: list(v) for k, v in WIN_PAIRS.items()},
        "pooled_psnr_range": FULL_RANGE, "reproduction_gate": g,
        "inputs_sha256": {
            "artifacts/replay_adaptive_pack.npz": _sha256(SPIKE / "artifacts" / "replay_adaptive_pack.npz"),
            **{f"predict_to_omit/artifacts/{n}": _sha256(P2O / "artifacts" / n) for n in (
                "val_killtest_summary.json", "heldout_frames_keep50.csv", "heldout_frames_keep25.csv",
                "heldout_drift_keep50.csv", "heldout_drift_keep25.csv")},
        },
        "results": summarize(rows),
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
    }
    (art / "drift_control_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    names = ["drift_control_frames_keep50.csv", "drift_control_frames_keep25.csv", "drift_control_summary.json"]
    (art / "SHA256SUMS").write_text("".join(f"{_sha256(art / n)}  {n}\n" for n in names))
    print(f"[done] {len(rows)} rows in {summary['elapsed_seconds']} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
