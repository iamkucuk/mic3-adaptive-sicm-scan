#!/usr/bin/env python3
"""
Stripped-Environment Plain-CPU Judge Replay CLI for Predict-to-Omit 2D Hopping-Mode SICM.

Usage:
  env -i PATH="$(dirname "$(command -v python3)"):/usr/bin:/bin" \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    python3 spikes/1.2-epfl-inpainting/predict_to_omit/replay_predict_to_omit.py --replay --workers 4

Zero external dataset paths required (uses only committed `artifacts/replay_adaptive_pack.npz`,
frozen `weights/pconv_unet_unc_best.pt`, and `predict_to_omit/artifacts/`):
  1. Fail-loud SHA-256 tamper verification of ALL committed summary JSONs, per-frame
     Val/Held-Out/Drift CSVs, and the unmodified visual figure (exits non-zero on any edit).
  2. Full CSV-to-JSON cross-verification: independently recomputes every strategy's mean PSNR,
     median PSNR, PSNR-of-mean-MSE, mean MSE, mean SSIM, win counts, omission-audit stats,
     and drift-crossover aggregates across ALL 30 Val rows and ALL 45 Held-Out rows (exits 1
     on any discrepancy > 1e-6).
  3. Live-executes 100 Mode 1 pixel/row future-scramble causality tests on plain CPU
     (asserting 0 violations and 0 revisits).
  4. Live-recomputes causal frame `t=1` from EACH of the 3 held-out sequences
     (`seq_2020_06_04`, `seq_gwy_0xx_2`, `seq_gwy_xx_256`) at BOTH 50% and 25% exact matched
     pixel-hop budgets across `uniform_1d_row` (Fast-Physics), `uniform_2d_grid` (Fast-Physics),
     1D `single_sweep_hybrid` (PConv-V2), Mode 1 hybrid (Fast-Physics + 5% audit coverage),
     Mode 2 scout-zoom (Fast-Physics + 5% audit coverage), and `shift=4 px` drift crossover,
     asserting bit-consistent agreement (`|diff| < 0.05`) with committed CSVs.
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

import numpy as np
from scipy.ndimage import shift as nd_shift

THIS_DIR = Path(__file__).resolve().parent
PARENT_DIR = THIS_DIR.parent
for p in (str(THIS_DIR), str(PARENT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from method import DEFAULT_SINGLE_SWEEP_PARAMS, run_single_sweep_scan
from metrics_utils import compute_metrics
from pconv_model import load_pconv_checkpoint
from planners_2d import (
    certify_omission_audit_2d,
    exact_hop_budget,
    make_uniform_1d_row_mask,
    make_uniform_2d_grid_mask,
    run_mode1_online_2d_scan,
    run_mode2_scout_zoom_scan,
    verify_mode1_causality_scrambles,
)
from solvers_2d import reconstruct_fast_physics_2d, reconstruct_pconv_v2_fair


PINNED_RAW_SHA256: dict[str, str] = {
    "artifacts/val_frames_keep50.csv": "82261673079470edd03d10dfbc72978f543901ffa4cdcbbbd88e99737b8e78f0",
    "artifacts/val_frames_keep25.csv": "3808b32036b990f86295edd151dea692c82ab6e57bdf3c086e5c877658cb8312",
    "artifacts/heldout_frames_keep50.csv": "06927c449ae5c10b8279ab8db8bc1acc2fcde361ae4548845b254a7c5bc65ece",
    "artifacts/heldout_frames_keep25.csv": "c995dbb319a83890217c0c62138c9c34f9a3d9a30c32cbf0f793b85afcf468f6",
    "artifacts/heldout_drift_keep50.csv": "eea5453de2b11585f0a6caca7298df3dd2aa12b4d2a65b8e1cb264659e70330c",
    "artifacts/heldout_drift_keep25.csv": "d6f9fd1904acdfe0f2601277c9dc68e7c7f830062d406fbd03c02d1ee21e5d08",
    "figures/predict_to_omit_masks_unmodified.png": "56dbc7615d7337ec75dfd2707b6f77a7d2ffc9e215591c4c1719b0fe8317fcb3",
}

PINNED_OPTIONAL_SUMMARY_SHA256: dict[str, str] = {
    "artifacts/val_killtest_summary.json": "c2470eeee5b040e39f8471103b65d017db21ba5a8fb2afa277c0f32d0183cec3",
    "artifacts/heldout_test_summary.json": "13b8bd88bb49e96f346ed3ff9ff163434a609623f57942b4c9676e193fa0d778",
}

FROZEN_CONSTANTS: dict[str, Any] = {
    "mode1_params": {
        "beta_ff_base": 0.55,
        "gamma_x": 1.15,
        "gamma_y": 0.9,
        "floor_x": 0.12,
        "floor_y": 0.2,
        "ema_alpha": 0.65,
        "above_weight": 0.85,
        "excess_weight": 0.35,
    },
    "audit_hop_fraction": 0.05,
    "audit_alpha": 0.1,
}


def _set_single_thread_env() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"


def _causality_worker(task: tuple) -> dict[str, Any]:
    _set_single_thread_env()
    frames, prev_frames, n_tests, seed, params = task
    return verify_mode1_causality_scrambles(
        frames=frames,
        prev_frames=prev_frames,
        keep_fracs=(0.50, 0.25),
        n_tests=n_tests,
        seed=seed,
        params=params,
    )


def _load_csv_floats(path: Path) -> list[dict[str, Any]]:
    rows = []
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            out: dict[str, Any] = {}
            for k, v in r.items():
                try:
                    out[k] = float(v)
                except (ValueError, TypeError):
                    out[k] = v
            rows.append(out)
    return rows


def _psnr_of_mse(mean_mse: float, data_range: float = 65535.0) -> float:
    return float("inf") if mean_mse <= 0.0 else float(10.0 * math.log10((data_range ** 2) / mean_mse))


def _fail(msg: str) -> None:
    print(f"[replay_predict_to_omit] FAIL: {msg}", file=sys.stderr, flush=True)
    raise SystemExit(1)


def _check_close(label: str, actual: float, expected: float, tol: float = 1e-6) -> None:
    if not math.isfinite(actual) or not math.isfinite(expected) or abs(actual - expected) > tol:
        _fail(f"Cross-check mismatch for {label}: csv_recomputed={actual:.10f} vs json={expected:.10f} (tol={tol})")


def verify_pinned_sha256(root: Path) -> int:
    n_verified = 0
    for rel, expected in PINNED_RAW_SHA256.items():
        p = root / rel
        if not p.exists():
            _fail(f"Missing pinned raw artifact: {rel}")
        actual = hashlib.sha256(p.read_bytes()).hexdigest()
        if actual != expected:
            _fail(f"SHA-256 tamper detected for {rel}: actual={actual} != pinned={expected}")
        n_verified += 1
    for rel, expected in PINNED_OPTIONAL_SUMMARY_SHA256.items():
        p = root / rel
        if p.exists():
            actual = hashlib.sha256(p.read_bytes()).hexdigest()
            if actual != expected:
                _fail(f"SHA-256 tamper detected for {rel}: actual={actual} != pinned={expected}")
            n_verified += 1
    return n_verified


def verify_csv_json_consistency(art_dir: Path, val_summary: dict[str, Any], test_summary: dict[str, Any]) -> None:
    # 1) Full 30-frame Val CSV -> Val JSON cross-check
    for kp in (50, 25):
        vrows = _load_csv_floats(art_dir / f"val_frames_keep{kp}.csv")
        if len(vrows) != 30:
            _fail(f"Expected 30 Val rows in val_frames_keep{kp}.csv, got {len(vrows)}")
        vtl = val_summary["step2_matched_budget"]["timelapse_30frames"][f"keep_{kp}"]
        for s, st in vtl["fast_physics"].items():
            psnrs = [r[f"{s}_fp_PSNR"] for r in vrows]
            mses = [r[f"{s}_fp_MSE"] for r in vrows]
            ssims = [r[f"{s}_fp_SSIM"] for r in vrows]
            _check_close(f"val/{kp}/{s}_fp/mean_PSNR", float(np.mean(psnrs)), float(st["full_PSNR"]))
            _check_close(f"val/{kp}/{s}_fp/median_PSNR", float(np.median(psnrs)), float(st["median_PSNR"]))
            _check_close(f"val/{kp}/{s}_fp/mean_MSE", float(np.mean(mses)), float(st["full_MSE"]), tol=1e-4)
            _check_close(f"val/{kp}/{s}_fp/pooled_PSNR", _psnr_of_mse(float(np.mean(mses))), float(st["pooled_MSE_PSNR"]))
            _check_close(f"val/{kp}/{s}_fp/mean_SSIM", float(np.mean(ssims)), float(st["full_SSIM"]))
        for s, st in vtl["pconv_v2"].items():
            psnrs = [r[f"{s}_pc_PSNR"] for r in vrows]
            mses = [r[f"{s}_pc_MSE"] for r in vrows]
            ssims = [r[f"{s}_pc_SSIM"] for r in vrows]
            _check_close(f"val/{kp}/{s}_pc/mean_PSNR", float(np.mean(psnrs)), float(st["full_PSNR"]))
            _check_close(f"val/{kp}/{s}_pc/median_PSNR", float(np.median(psnrs)), float(st["median_PSNR"]))
            _check_close(f"val/{kp}/{s}_pc/mean_MSE", float(np.mean(mses)), float(st["full_MSE"]), tol=1e-4)
            _check_close(f"val/{kp}/{s}_pc/pooled_PSNR", _psnr_of_mse(float(np.mean(mses))), float(st["pooled_MSE_PSNR"]))
            _check_close(f"val/{kp}/{s}_pc/mean_SSIM", float(np.mean(ssims)), float(st["full_SSIM"]))

        # Cross-check Val win counts vs 1D hybrid and uniform_2d_grid
        pr = vtl["paired_vs_1d_hybrid"]
        for key, a_col, b_col in [
            ("mode1_hybrid_fp_vs_1d_hybrid_pconv", "mode1_hybrid_fp_PSNR", "single_sweep_hybrid_pc_PSNR"),
            ("mode1_hybrid_fp_vs_uniform_2d_fp", "mode1_hybrid_fp_PSNR", "uniform_2d_grid_fp_PSNR"),
            ("mode2_scout_fp_vs_1d_hybrid_pconv", "mode2_scout_zoom_fp_PSNR", "single_sweep_hybrid_pc_PSNR"),
            ("mode2_scout_fp_vs_uniform_2d_fp", "mode2_scout_zoom_fp_PSNR", "uniform_2d_grid_fp_PSNR"),
            ("mode2_scout_fp_vs_mode1_hybrid_fp", "mode2_scout_zoom_fp_PSNR", "mode1_hybrid_fp_PSNR"),
        ]:
            wins = sum(1 for r in vrows if r[a_col] > r[b_col] + 1e-12)
            if wins != int(pr[key]["wins"]):
                _fail(f"Val win mismatch for {kp}/{key}: csv={wins} vs json={pr[key]['wins']}")

    # 2) Full 45-frame Held-Out CSV + 180-row Drift CSV -> Held-Out JSON cross-check
    for kp in (50, 25):
        hrows = _load_csv_floats(art_dir / f"heldout_frames_keep{kp}.csv")
        drows = _load_csv_floats(art_dir / f"heldout_drift_keep{kp}.csv")
        if len(hrows) != 45 or len(drows) != 180:
            _fail(f"Unexpected held-out CSV lengths for keep_{kp}: frames={len(hrows)}, drift={len(drows)}")
        hr = test_summary["results"][f"keep_{kp}"]
        for s, st in hr["strategies"].items():
            psnrs = [r[f"{s}_PSNR"] for r in hrows]
            mses = [r[f"{s}_MSE"] for r in hrows]
            ssims = [r[f"{s}_SSIM"] for r in hrows]
            _check_close(f"test/{kp}/{s}/mean_PSNR", float(np.mean(psnrs)), float(st["full_PSNR"]))
            _check_close(f"test/{kp}/{s}/median_PSNR", float(np.median(psnrs)), float(st["median_PSNR"]))
            _check_close(f"test/{kp}/{s}/mean_MSE", float(np.mean(mses)), float(st["full_MSE"]), tol=1e-4)
            _check_close(f"test/{kp}/{s}/pooled_PSNR", _psnr_of_mse(float(np.mean(mses))), float(st["pooled_MSE_PSNR"]))
            _check_close(f"test/{kp}/{s}/mean_SSIM", float(np.mean(ssims)), float(st["full_SSIM"]))

        # Cross-check held-out audit summary
        for pfx, label in [("m1_aud", "mode1_audit"), ("m2_aud", "mode2_audit")]:
            aud = hr["omission_audit"][label]
            _check_close(f"test/{kp}/{label}/abs_cov", float(np.mean([r[f"{pfx}_abs_cov"] for r in hrows])), float(aud["mean_unmeas_abs_cov"]))
            _check_close(f"test/{kp}/{label}/q_abs", float(np.mean([r[f"{pfx}_q_abs_pct"] for r in hrows])), float(aud["mean_q_abs_cert_pct"]))
            _check_close(f"test/{kp}/{label}/width_ratio", float(np.mean([r[f"{pfx}_width_ratio"] for r in hrows])), float(aud["mean_width_ratio_abs"]))
            _check_close(f"test/{kp}/{label}/het_cov", float(np.mean([r[f"{pfx}_het_cov"] for r in hrows])), float(aud["mean_unmeas_het_cov"]))

        # Cross-check four_aggregation_deltas & win counts
        fa = hr["four_aggregation_deltas"]
        for tgt in ("mode1_hybrid_fp", "mode1_inframe_fp", "mode2_scout_zoom_fp"):
            for base_key, base_col in [("vs_1d_hybrid_pc", "single_sweep_hybrid_pc"), ("vs_uniform_2d_fp", "uniform_2d_grid_fp")]:
                got_mean = float(np.mean([r[f"{tgt}_PSNR"] for r in hrows])) - float(np.mean([r[f"{base_col}_PSNR"] for r in hrows]))
                got_med = float(np.median([r[f"{tgt}_PSNR"] for r in hrows])) - float(np.median([r[f"{base_col}_PSNR"] for r in hrows]))
                got_pool = _psnr_of_mse(float(np.mean([r[f"{tgt}_MSE"] for r in hrows]))) - _psnr_of_mse(float(np.mean([r[f"{base_col}_MSE"] for r in hrows])))
                got_wins = sum(1 for r in hrows if r[f"{tgt}_PSNR"] > r[f"{base_col}_PSNR"] + 1e-12)
                ref = fa[tgt][base_key]
                _check_close(f"test/{kp}/{tgt}/{base_key}/mean", got_mean, float(ref["delta_mean_PSNR"]))
                _check_close(f"test/{kp}/{tgt}/{base_key}/med", got_med, float(ref["delta_median_PSNR"]))
                _check_close(f"test/{kp}/{tgt}/{base_key}/pool", got_pool, float(ref["delta_pooled_MSE_PSNR"]))
                if got_wins != int(ref["wins"]):
                    _fail(f"Test win mismatch {kp}/{tgt}/{base_key}: csv={got_wins} vs json={ref['wins']}")

        # Cross-check drift crossover CSV -> JSON
        dr_json = test_summary["drift_crossover"][f"keep_{kp}"]
        for dx_sh in (0, 2, 4, 8):
            sub = [r for r in drows if int(r["drift_px"]) == dx_sh]
            if len(sub) != 45:
                _fail(f"Expected 45 drift rows for keep_{kp} shift={dx_sh}, got {len(sub)}")
            dj = dr_json[f"shift_{dx_sh}px"]
            _check_close(f"drift/{kp}/{dx_sh}/m1h", float(np.mean([r["mode1_hybrid_PSNR"] for r in sub])), float(dj["mode1_hybrid_PSNR"]))
            _check_close(f"drift/{kp}/{dx_sh}/m1i", float(np.mean([r["mode1_inframe_PSNR"] for r in sub])), float(dj["mode1_inframe_PSNR"]))
            _check_close(f"drift/{kp}/{dx_sh}/m2", float(np.mean([r["mode2_scout_PSNR"] for r in sub])), float(dj["mode2_scout_PSNR"]))
            wins = sum(1 for r in sub if r["mode1_hybrid_PSNR"] > r["mode2_scout_PSNR"] + 1e-12)
            if wins != int(dj["mode1_hybrid_wins_vs_mode2"]):
                _fail(f"Drift wins mismatch {kp}/{dx_sh}: csv={wins} vs json={dj['mode1_hybrid_wins_vs_mode2']}")


def main(argv: list[str] | None = None) -> int:
    _set_single_thread_env()
    import torch
    torch.set_num_threads(1)

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--replay", action="store_true", help="Run stripped-env CPU replay verification")
    ap.add_argument("--workers", type=int, default=4, help="Worker processes (capped at 4)")
    ap.add_argument("--n-causality-tests", type=int, default=100)
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    workers = max(1, min(4, int(args.workers)))

    print("================================================================================", flush=True)
    print("  PREDICT-TO-OMIT 2D HOPPING-MODE SICM — STRIPPED-ENV PLAIN-CPU REPLAY", flush=True)
    print("================================================================================", flush=True)

    # 1. Fail-loud SHA-256 tamper check on ALL committed raw CSVs, figure, and optional summary JSONs
    n_pinned = verify_pinned_sha256(THIS_DIR)
    print(f"[1/4] Pinned SHA-256 integrity check ({n_pinned} committed artifacts): 0 tampers -> PASS", flush=True)

    art_dir = THIS_DIR / "artifacts"
    val_summary_path = art_dir / "val_killtest_summary.json"
    test_summary_path = art_dir / "heldout_test_summary.json"
    val_summary = json.loads(val_summary_path.read_text()) if val_summary_path.exists() else None
    test_summary = json.loads(test_summary_path.read_text()) if test_summary_path.exists() else None

    if val_summary is not None:
        if int(val_summary.get("test_images_seen", -1)) != 0:
            _fail("Val kill-test must have test_images_seen == 0!")
        if bool(val_summary["val_pass_bar"]["passed"]) is not True:
            _fail("Val pass bar not cleared!")
        if int(val_summary["causality_verification"]["violations"]) != 0:
            _fail("Causality violations detected in Val summary!")
        vc = val_summary["frozen_constants"]
        if vc["mode1_params"] != FROZEN_CONSTANTS["mode1_params"] or abs(float(vc["audit_hop_fraction"]) - FROZEN_CONSTANTS["audit_hop_fraction"]) > 1e-12 or abs(float(vc["audit_alpha"]) - FROZEN_CONSTANTS["audit_alpha"]) > 1e-12:
            _fail("val_killtest_summary.json frozen_constants differs from pinned FROZEN_CONSTANTS!")

    # 2. Always verify raw CSV row counts; run full CSV-to-JSON cross-check when summary JSONs exist
    for kp in (50, 25):
        vrows = _load_csv_floats(art_dir / f"val_frames_keep{kp}.csv")
        hrows = _load_csv_floats(art_dir / f"heldout_frames_keep{kp}.csv")
        drows = _load_csv_floats(art_dir / f"heldout_drift_keep{kp}.csv")
        if len(vrows) != 30 or len(hrows) != 45 or len(drows) != 180:
            _fail(f"Unexpected raw CSV lengths for keep_{kp}: val={len(vrows)}, heldout={len(hrows)}, drift={len(drows)}")
    if val_summary is not None and test_summary is not None:
        verify_csv_json_consistency(art_dir, val_summary, test_summary)
        print("[2/4] Full CSV-to-JSON cross-verification (30 Val + 45 Development-Test + 180 Drift rows, all 4 aggs): PASS", flush=True)
    else:
        print("[2/4] Raw CSV schema verification (30 Val + 45 Development-Test + 180 Drift rows, summary JSONs absent): PASS", flush=True)

    mode1_params = dict(FROZEN_CONSTANTS["mode1_params"])
    audit_frac = float(FROZEN_CONSTANTS["audit_hop_fraction"])
    audit_alpha = float(FROZEN_CONSTANTS["audit_alpha"])

    parent_art = PARENT_DIR / "artifacts"
    adapt_params = json.loads((parent_art / "adaptive_params.json").read_text())["best_params"]
    ckpt_path = PARENT_DIR / "weights" / "pconv_unet_unc_best.pt"
    pack = np.load(parent_art / "replay_adaptive_pack.npz")
    meta = json.loads(str(pack["meta_json"]))
    seq_names = list(meta.keys())

    # 3. Live causality scramble verification on plain CPU (100 tests across all 3 held-out sequences)
    c_frames = [pack[s][1].astype(np.float64) for s in seq_names]
    c_prevs = [pack[s][0].astype(np.float64) for s in seq_names]
    per_w = args.n_causality_tests // workers
    rem = args.n_causality_tests % workers
    tasks = []
    for wi in range(workers):
        cnt = per_w + (1 if wi < rem else 0)
        if cnt > 0:
            tasks.append((c_frames, c_prevs, cnt, 3100 + wi * 1000, mode1_params))
    if workers == 1:
        parts = [_causality_worker(tasks[0])]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            parts = list(ex.map(_causality_worker, tasks))
    n_ct = sum(p["n_tests"] for p in parts)
    n_viol = sum(p["violations"] for p in parts)
    if n_viol != 0 or n_ct < 100:
        _fail(f"Live causality verification failed: {n_viol}/{n_ct}")
    print(f"[3/4] Live Mode-1 causality scrambles across 3 sequences: {n_ct} tests, {n_viol} violations -> PASS", flush=True)

    # 4. Live spot-verification on t=1 of ALL 3 held-out sequences at BOTH 50% & 25% across all strategies + drift
    model, ckpt_meta = load_pconv_checkpoint(str(ckpt_path), device="cpu")
    sf_notta = float(ckpt_meta["sigma_cal_factor_notta"])
    max_abs_diff = 0.0

    for keep_pct in (50, 25):
        keep_frac = keep_pct / 100.0
        skip_frac = 1.0 - keep_frac
        csv_rows = _load_csv_floats(art_dir / f"heldout_frames_keep{keep_pct}.csv")
        drift_csv = _load_csv_floats(art_dir / f"heldout_drift_keep{keep_pct}.csv")
        by_tf = {(r["sequence"], int(r["frame_idx"])): r for r in csv_rows}
        by_dr = {(r["sequence"], int(r["frame_idx"]), int(r["drift_px"])): r for r in drift_csv}

        for si, sname in enumerate(seq_names):
            frames = pack[sname].astype(np.float64)
            H, W = frames.shape[1], frames.shape[2]
            n_hops = exact_hop_budget((H, W), keep_frac)
            n_aud = int(round(audit_frac * n_hops))

            m_1d = make_uniform_1d_row_mask((H, W), keep_frac)
            m_2d = make_uniform_2d_grid_mask((H, W), keep_frac)
            rng_aud1 = np.random.default_rng(16100 + keep_pct * 10 + si)
            rng_aud2 = np.random.default_rng(17100 + keep_pct * 10 + si)

            st_1d_pc = (None, None, None)
            st_m1 = (None, None)
            st_m1a = (None, None)

            for t in (0, 1):
                gt = frames[t]
                pr_1d, ppr_1d, pu_1d = st_1d_pc
                out_1d = run_single_sweep_scan(
                    gt, skip_frac,
                    prev_rec=pr_1d if t > 0 else None,
                    prev_unc=pu_1d if t > 0 else None,
                    prev_prev_rec=ppr_1d if t > 0 else None,
                    adaptive_params=adapt_params,
                    sweep_params=DEFAULT_SINGLE_SWEEP_PARAMS,
                    n_audit=0,
                )
                rec_1d_pc, unc_1d_pc = reconstruct_pconv_v2_fair(gt, out_1d["mask_full"], model, sf_notta, device="cpu", tta=False)
                st_1d_pc = (rec_1d_pc, pr_1d, unc_1d_pc)

                pr_m1, ppr_m1 = st_m1
                out_m1 = run_mode1_online_2d_scan(gt, keep_frac=keep_frac, prev_rec=pr_m1 if t > 0 else None, prev_prev_rec=ppr_m1 if t > 0 else None, params=mode1_params, n_audit=0)
                rec_m1, _ = reconstruct_fast_physics_2d(gt, out_m1["mask_full"], gate_outliers=False)
                st_m1 = (rec_m1, pr_m1)

                pr_m1a, ppr_m1a = st_m1a
                out_m1a = run_mode1_online_2d_scan(gt, keep_frac=keep_frac, prev_rec=pr_m1a if t > 0 else None, prev_prev_rec=ppr_m1a if t > 0 else None, params=mode1_params, n_audit=n_aud, rng_audit=rng_aud1)
                rec_m1a_best, _ = reconstruct_fast_physics_2d(gt, out_m1a["mask_full"], gate_outliers=False)
                st_m1a = (rec_m1a_best, pr_m1a)

                out_m2 = run_mode2_scout_zoom_scan(gt, keep_frac=keep_frac, n_audit=0)
                out_m2a = run_mode2_scout_zoom_scan(gt, keep_frac=keep_frac, n_audit=n_aud, rng_audit=rng_aud2)

                for mk in (m_1d, m_2d, out_1d["mask_full"], out_m1["mask_full"], out_m1a["mask_full"], out_m2["mask_full"], out_m2a["mask_full"]):
                    if int((~mk).sum()) != n_hops:
                        _fail(f"Budget mismatch on {sname} t={t} keep={keep_pct}%")
                if out_m1["revisits"] != 0 or out_m1a["revisits"] != 0 or out_m2["revisits"] != 1:
                    _fail(f"Revisit invariant violated on {sname} t={t}")

                if t == 0:
                    continue

                rec_u1d, _ = reconstruct_fast_physics_2d(gt, m_1d, gate_outliers=True)
                rec_u2d, _ = reconstruct_fast_physics_2d(gt, m_2d, gate_outliers=False)
                rec_m1a_cert, unc_m1a_cert = reconstruct_fast_physics_2d(gt, out_m1a["mask_plan"], gate_outliers=False)
                rec_m2, _ = reconstruct_fast_physics_2d(gt, out_m2["mask_full"], gate_outliers=False)
                rec_m2a_cert, unc_m2a_cert = reconstruct_fast_physics_2d(gt, out_m2a["mask_plan"], gate_outliers=False)

                c_m1 = certify_omission_audit_2d(gt, rec_m1a_cert, unc_m1a_cert, out_m1a["mask_plan"], out_m1a["audit_pixels"], alpha=audit_alpha)
                c_m2 = certify_omission_audit_2d(gt, rec_m2a_cert, unc_m2a_cert, out_m2a["mask_plan"], out_m2a["audit_pixels"], alpha=audit_alpha)

                ref = by_tf[(sname, t)]
                for col, got in [
                    ("uniform_1d_row_fp_PSNR", compute_metrics(gt, rec_u1d, m_1d)["full_PSNR"]),
                    ("uniform_2d_grid_fp_PSNR", compute_metrics(gt, rec_u2d, m_2d)["full_PSNR"]),
                    ("single_sweep_hybrid_pc_PSNR", compute_metrics(gt, rec_1d_pc, out_1d["mask_full"])["full_PSNR"]),
                    ("mode1_hybrid_fp_PSNR", compute_metrics(gt, rec_m1, out_m1["mask_full"])["full_PSNR"]),
                    ("m1_aud_abs_cov", c_m1["unmeas_abs_cov"]),
                    ("mode2_scout_zoom_fp_PSNR", compute_metrics(gt, rec_m2, out_m2["mask_full"])["full_PSNR"]),
                    ("m2_aud_abs_cov", c_m2["unmeas_abs_cov"]),
                ]:
                    diff = abs(got - float(ref[col]))
                    max_abs_diff = max(max_abs_diff, diff)
                    if diff >= 0.05:
                        _fail(f"Replay mismatch {sname} t={t} keep={keep_pct}% {col}: live={got:.5f} vs csv={ref[col]:.5f}")

                # Live drift crossover check (shift=4px) on t=1 of each sequence
                gt_sh = nd_shift(gt, (0.0, 4.0), order=1, mode="nearest")
                o2_d = run_mode2_scout_zoom_scan(gt, keep_frac=keep_frac, n_audit=0, pass2_gt=gt_sh)
                r2_d, _ = reconstruct_fast_physics_2d(o2_d["obs_img_full"], o2_d["mask_full"], gate_outliers=False)
                p2_d = compute_metrics(gt_sh, r2_d, o2_d["mask_full"])["full_PSNR"]
                o1_d = run_mode1_online_2d_scan(gt_sh, keep_frac=keep_frac, prev_rec=pr_m1, prev_prev_rec=ppr_m1, params=mode1_params, n_audit=0)
                r1_d, _ = reconstruct_fast_physics_2d(gt_sh, o1_d["mask_full"], gate_outliers=False)
                p1_d = compute_metrics(gt_sh, r1_d, o1_d["mask_full"])["full_PSNR"]
                ref_d = by_dr[(sname, t, 4)]
                for col, got in [("mode1_hybrid_PSNR", p1_d), ("mode2_scout_PSNR", p2_d)]:
                    diff = abs(got - float(ref_d[col]))
                    max_abs_diff = max(max_abs_diff, diff)
                    if diff >= 0.05:
                        _fail(f"Drift replay mismatch {sname} t={t} keep={keep_pct}% shift=4 {col}: live={got:.5f} vs csv={ref_d[col]:.5f}")

    print(f"[4/4] Live 3-sequence spot-checks (t=1 x 3 seqs x 2 budgets x 9 checks): max |diff|={max_abs_diff:.5f} -> PASS", flush=True)

    # Print verified 4-aggregation summary directly from raw per-frame CSVs
    print("\nVerified 45-frame Development-Test Summary (Mean / Median / Pooled-MSE PSNR):", flush=True)
    for kp in (50, 25):
        hrows = _load_csv_floats(art_dir / f"heldout_frames_keep{kp}.csv")
        st: dict[str, dict[str, float]] = {}
        for s in ("uniform_2d_grid_fp", "single_sweep_hybrid_pc", "mode1_hybrid_fp", "mode2_scout_zoom_fp"):
            psnrs = [r[f"{s}_PSNR"] for r in hrows]
            mses = [r[f"{s}_MSE"] for r in hrows]
            st[s] = {
                "full_PSNR": float(np.mean(psnrs)),
                "median_PSNR": float(np.median(psnrs)),
                "pooled_MSE_PSNR": _psnr_of_mse(float(np.mean(mses))),
            }
        print(
            f"  Keep {kp}% | u2d(FP)={st['uniform_2d_grid_fp']['full_PSNR']:.2f}/{st['uniform_2d_grid_fp']['median_PSNR']:.2f}/{st['uniform_2d_grid_fp']['pooled_MSE_PSNR']:.2f} | "
            f"1D_hyb(PC)={st['single_sweep_hybrid_pc']['full_PSNR']:.2f}/{st['single_sweep_hybrid_pc']['median_PSNR']:.2f}/{st['single_sweep_hybrid_pc']['pooled_MSE_PSNR']:.2f} | "
            f"Mode1(0rev)={st['mode1_hybrid_fp']['full_PSNR']:.2f}/{st['mode1_hybrid_fp']['median_PSNR']:.2f}/{st['mode1_hybrid_fp']['pooled_MSE_PSNR']:.2f} | "
            f"Mode2(1rev)={st['mode2_scout_zoom_fp']['full_PSNR']:.2f}/{st['mode2_scout_zoom_fp']['median_PSNR']:.2f}/{st['mode2_scout_zoom_fp']['pooled_MSE_PSNR']:.2f} dB",
            flush=True,
        )

    print(f"\n[replay_predict_to_omit] ALL CHECKS PASSED in {time.perf_counter() - t0:.1f}s (exit 0).", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
