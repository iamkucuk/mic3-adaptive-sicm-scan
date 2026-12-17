#!/usr/bin/env python3
"""
Val-Only Kill-Test (Steps 1 & 2) for Predict-to-Omit 2D Hopping-Mode SICM.

Strictly uses ONLY the sequence-disjoint Val split from the user-supplied
`--train-val-npz` pack (`84` Val images across `4` physical sequences;
tracks and asserts `test_images_seen == 0`!).

Executes:
  - Step 1: Val Redundancy Proof across all 84 Val images (4x4 & 2x2 coarse context
    <0.5% / <1.0% height-error fractions + Spearman r of u_scout & causal innovation).
  - Step 2: Matched-budget comparison across the 2 Val time-lapse sequences (30 causal
    frames t=1..15) AND all 84 Val standalone images at exact N_hops = round(keep_frac*H*W)
    for 50% and 25% pixel budgets:
      * uniform_1d_row, uniform_2d_grid, 1D single_sweep_hybrid (a38a04c),
        Mode 1 (0-revisit online 2D: in-frame & hybrid), Mode 2 (1-pass scout-omit-zoom),
        plus 5%-hop Omission Audit Certificate (Mode 1 & Mode 2).
      * Reports BOTH fast-physics (`gated_harmonic_2d`) AND frozen `PConv-UNet-Unc` V2
        reconstructions fairly.
      * Runs 120 pixel/row future-scramble causality tests on Mode 1 (asserts 0 violations).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

THIS_DIR = Path(__file__).resolve().parent
PARENT_DIR = THIS_DIR.parent
for p in (str(THIS_DIR), str(PARENT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from method import DEFAULT_SINGLE_SWEEP_PARAMS, run_single_sweep_scan
from metrics_utils import compute_metrics, paired_bootstrap_ci
from pconv_model import load_pconv_checkpoint
from planners_2d import (
    DEFAULT_MODE1_PARAMS,
    certify_omission_audit_2d,
    compute_4x4_scout,
    exact_hop_budget,
    make_uniform_1d_row_mask,
    make_uniform_2d_grid_mask,
    run_mode1_online_2d_scan,
    run_mode2_scout_zoom_scan,
    verify_mode1_causality_scrambles,
)
from solvers_2d import reconstruct_fast_physics_2d, reconstruct_pconv_v2_fair


def _set_single_thread_env() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"


def _causality_worker(args_tuple: tuple) -> dict[str, Any]:
    _set_single_thread_env()
    frames, prev_frames, n_tests, seed, params = args_tuple
    return verify_mode1_causality_scrambles(
        frames=frames,
        prev_frames=prev_frames,
        keep_fracs=(0.50, 0.25),
        n_tests=n_tests,
        seed=seed,
        params=params,
    )


def run_step1_redundancy_proof(pack, val_meta: list[dict[str, Any]]) -> dict[str, Any]:
    """Step 1: Val Redundancy Proof across all 84 Val images (0 Test images)."""
    print("\n=== [Step 1] Val Redundancy Proof (all 84 Val images, test_images_seen=0) ===", flush=True)
    t0 = time.perf_counter()

    f05_4_cub, f10_4_cub = [], []
    f05_4_lin, f10_4_lin = [], []
    f05_2_lin, f10_2_lin = [], []
    r_scout_pix, r_scout_block, r_causal_block = [], [], []
    by_seq: dict[str, dict[str, list[float]]] = {}

    for m in val_meta:
        gt = pack[m["key"]].astype(np.float64)
        if gt.ndim == 3:
            gt = gt.mean(axis=-1)
        H, W = gt.shape
        dr = max(float(gt.max() - gt.min()), 1e-6)
        seq = m["sequence"]
        by_seq.setdefault(seq, {
            "f05_4_cub": [], "f05_2_lin": [], "r_scout_pix": [], "r_scout_block": [], "r_causal_block": []
        })

        # 4x4 coarse scout (~6.25% hops)
        sc = compute_4x4_scout(gt)
        m4 = sc["mask_pass1"]
        ys4, xs4 = sc["ys"], sc["xs"]
        err_cub = np.abs(gt - sc["rec_cub"])
        err_lin = np.abs(gt - sc["rec_lin"])
        u4 = sc["u_scout"]

        v05_c = float(np.mean((err_cub[m4] / dr) < 0.005))
        v10_c = float(np.mean((err_cub[m4] / dr) < 0.010))
        v05_l = float(np.mean((err_lin[m4] / dr) < 0.005))
        v10_l = float(np.mean((err_lin[m4] / dr) < 0.010))
        f05_4_cub.append(v05_c)
        f10_4_cub.append(v10_c)
        f05_4_lin.append(v05_l)
        f10_4_lin.append(v10_l)

        rp = float(spearmanr(u4[m4], err_cub[m4]).statistic)
        r_scout_pix.append(rp)

        # 4x4 tile/block RMS error vs mean u_scout and strictly top-left causal innovation
        sub = gt[np.ix_(ys4, xs4)]
        bu, be, bc_u, bc_e = [], [], [], []
        for i in range(ys4.size - 1):
            y0, y1 = int(ys4[i]), int(ys4[i + 1])
            for j in range(xs4.size - 1):
                x0, x1 = int(xs4[j]), int(xs4[j + 1])
                rms_e = float(np.sqrt(np.mean(err_cub[y0:y1, x0:x1] ** 2)))
                bu.append(float(np.mean(u4[y0:y1, x0:x1])))
                be.append(rms_e)
                if i >= 1 and j >= 1:
                    # Strictly causal top-left innovation using ONLY y <= y0, x <= x0
                    dy_c = abs(sub[i, j] - sub[i - 1, j])
                    dx_c = abs(sub[i, j] - sub[i, j - 1])
                    dd_c = abs(sub[i, j] - sub[i - 1, j - 1])
                    bc_u.append(0.45 * dx_c + 0.45 * dy_c + 0.10 * dd_c)
                    bc_e.append(rms_e)
        rb = float(spearmanr(bu, be).statistic)
        rc = float(spearmanr(bc_u, bc_e).statistic)
        r_scout_block.append(rb)
        r_causal_block.append(rc)

        # 2x2 coarse grid (~25% hops)
        ys2 = np.unique(np.round(np.linspace(0, H - 1, max(4, H // 2))).astype(int))
        xs2 = np.unique(np.round(np.linspace(0, W - 1, max(4, W // 2))).astype(int))
        m2 = np.ones((H, W), dtype=bool)
        m2[np.ix_(ys2, xs2)] = False
        sub2 = gt[np.ix_(ys2, xs2)]
        xa = np.arange(W, dtype=np.float64)
        ya = np.arange(H, dtype=np.float64)
        tmp = np.empty((ys2.size, W), dtype=np.float64)
        for i in range(ys2.size):
            tmp[i] = np.interp(xa, xs2, sub2[i])
        r2_lin = np.empty((H, W), dtype=np.float64)
        for j in range(W):
            r2_lin[:, j] = np.interp(ya, ys2, tmp[:, j])
        err2 = np.abs(gt - r2_lin)
        v05_2 = float(np.mean((err2[m2] / dr) < 0.005))
        v10_2 = float(np.mean((err2[m2] / dr) < 0.010))
        f05_2_lin.append(v05_2)
        f10_2_lin.append(v10_2)

        by_seq[seq]["f05_4_cub"].append(v05_c)
        by_seq[seq]["f05_2_lin"].append(v05_2)
        by_seq[seq]["r_scout_pix"].append(rp)
        by_seq[seq]["r_scout_block"].append(rb)
        by_seq[seq]["r_causal_block"].append(rc)

    seq_summary = {
        s: {
            "n_images": len(d["f05_4_cub"]),
            "frac_lt_0p5pct_4x4": float(np.mean(d["f05_4_cub"])),
            "frac_lt_0p5pct_2x2": float(np.mean(d["f05_2_lin"])),
            "spearman_u_scout_pixel": float(np.mean(d["r_scout_pix"])),
            "spearman_u_scout_4x4block": float(np.mean(d["r_scout_block"])),
            "spearman_causal_4x4block": float(np.mean(d["r_causal_block"])),
        }
        for s, d in sorted(by_seq.items())
    }

    res = {
        "n_val_images": len(val_meta),
        "coarse_4x4_bicubic": {
            "frac_lt_0p5pct_mean": float(np.mean(f05_4_cub)),
            "frac_lt_0p5pct_median": float(np.median(f05_4_cub)),
            "frac_lt_0p5pct_min": float(np.min(f05_4_cub)),
            "frac_lt_1p0pct_mean": float(np.mean(f10_4_cub)),
        },
        "coarse_4x4_bilinear": {
            "frac_lt_0p5pct_mean": float(np.mean(f05_4_lin)),
            "frac_lt_1p0pct_mean": float(np.mean(f10_4_lin)),
        },
        "coarse_2x2_bilinear": {
            "frac_lt_0p5pct_mean": float(np.mean(f05_2_lin)),
            "frac_lt_0p5pct_median": float(np.median(f05_2_lin)),
            "frac_lt_1p0pct_mean": float(np.mean(f10_2_lin)),
        },
        "spearman_u_scout_pixel": {
            "mean": float(np.mean(r_scout_pix)),
            "median": float(np.median(r_scout_pix)),
            "min": float(np.min(r_scout_pix)),
        },
        "spearman_u_scout_4x4block": {
            "mean": float(np.mean(r_scout_block)),
            "median": float(np.median(r_scout_block)),
            "min": float(np.min(r_scout_block)),
            "target_ge_0p70_passed": bool(np.mean(r_scout_block) >= 0.70),
        },
        "spearman_causal_4x4block": {
            "mean": float(np.mean(r_causal_block)),
            "median": float(np.median(r_causal_block)),
            "min": float(np.min(r_causal_block)),
        },
        "by_sequence": seq_summary,
        "elapsed_seconds": float(time.perf_counter() - t0),
    }

    print(
        f"  4x4 bicubic (~6.25% hops): <0.5% err = {res['coarse_4x4_bicubic']['frac_lt_0p5pct_mean']*100:.2f}% "
        f"(med {res['coarse_4x4_bicubic']['frac_lt_0p5pct_median']*100:.1f}%) | "
        f"<1.0% = {res['coarse_4x4_bicubic']['frac_lt_1p0pct_mean']*100:.2f}%",
        flush=True,
    )
    print(
        f"  2x2 bilinear (~25% hops) : <0.5% err = {res['coarse_2x2_bilinear']['frac_lt_0p5pct_mean']*100:.2f}% "
        f"(med {res['coarse_2x2_bilinear']['frac_lt_0p5pct_median']*100:.1f}%) | "
        f"<1.0% = {res['coarse_2x2_bilinear']['frac_lt_1p0pct_mean']*100:.2f}%",
        flush=True,
    )
    print(
        f"  Spearman r(u_scout, true err): 4x4-block RMS = {res['spearman_u_scout_4x4block']['mean']:.4f} "
        f"(med {res['spearman_u_scout_4x4block']['median']:.4f}, target >=0.70: "
        f"{'PASS' if res['spearman_u_scout_4x4block']['target_ge_0p70_passed'] else 'FAIL'}) | "
        f"pixel = {res['spearman_u_scout_pixel']['mean']:.4f} | "
        f"causal 4x4-block = {res['spearman_causal_4x4block']['mean']:.4f}",
        flush=True,
    )
    for s, sd in seq_summary.items():
        print(
            f"    {s:18s} (n={sd['n_images']:2d}): 4x4<0.5%={sd['frac_lt_0p5pct_4x4']*100:5.1f}% | "
            f"2x2<0.5%={sd['frac_lt_0p5pct_2x2']*100:5.1f}% | "
            f"r_block={sd['spearman_u_scout_4x4block']:.3f} | r_pix={sd['spearman_u_scout_pixel']:.3f} | "
            f"r_causal={sd['spearman_causal_4x4block']:.3f}",
            flush=True,
        )
    return res


def _psnr_of_mean_mse(mean_mse: float, data_range: float = 65535.0) -> float:
    return float("inf") if mean_mse <= 0.0 else float(10.0 * math.log10((data_range ** 2) / mean_mse))


def _save_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def run_step2_matched_budget_val(
    pack,
    val_meta: list[dict[str, Any]],
    model,
    sf_notta: float,
    adapt_params: dict[str, float],
    device: str = "cpu",
    out_dir: Path | None = None,
    run_all84: bool = True,
) -> dict[str, Any]:
    """Step 2: Matched-Budget Modes + Omission Audit on 2 Val time-lapse sequences (30 causal frames)
    plus standalone all-84 Val fast-physics check (test_images_seen == 0)."""
    print("\n=== [Step 2a] Val Time-Lapse Matched-Budget Comparison (2 seqs, 30 causal frames, 0 Test) ===", flush=True)
    t0 = time.perf_counter()

    val_seq_names = ["seq_2020_06_05", "seq_2020_06_16_17"]
    seqs: dict[str, list[np.ndarray]] = {}
    seq_fnames: dict[str, list[str]] = {}
    for sname in val_seq_names:
        items = sorted([m for m in val_meta if m["sequence"] == sname], key=lambda x: x["filename"])[:16]
        seqs[sname] = [pack[m["key"]].astype(np.float64) for m in items]
        seq_fnames[sname] = [m["filename"] for m in items]

    results_by_budget: dict[str, Any] = {}
    for keep_pct in (50, 25):
        keep_frac = keep_pct / 100.0
        skip_frac = 1.0 - keep_frac
        print(f"\n  --- Keep Budget = {keep_pct}% (Skip {int(round(skip_frac*100))}%) ---", flush=True)

        # Fast-physics PSNR/SSIM/MSE and PConv-V2 PSNR/SSIM/MSE lists (30 causal frames)
        fp_strats = [
            "uniform_1d_row",
            "uniform_2d_grid",
            "single_sweep_hybrid",
            "mode1_inframe",
            "mode1_hybrid",
            "mode1_audit_cert",
            "mode1_audit_best",
            "mode2_scout_zoom",
            "mode2_audit_cert",
            "mode2_audit_best",
        ]
        pc_strats = [
            "uniform_1d_row",
            "uniform_2d_grid",
            "single_sweep_hybrid",
            "mode1_hybrid",
            "mode2_scout_zoom",
        ]
        fp_scores: dict[str, list[dict[str, float]]] = {s: [] for s in fp_strats}
        pc_scores: dict[str, list[dict[str, float]]] = {s: [] for s in pc_strats}
        audit_m1_rows: list[dict[str, Any]] = []
        audit_m2_rows: list[dict[str, Any]] = []
        revisit_totals = {s: 0 for s in fp_strats}
        frame_csv_rows: list[dict[str, Any]] = []

        for si, (sname, frames) in enumerate(seqs.items()):
            H, W = frames[0].shape[:2]
            n_hops = exact_hop_budget((H, W), keep_frac)
            n_aud = int(round(0.05 * n_hops))
            m_1d = make_uniform_1d_row_mask((H, W), keep_frac)
            m_2d = make_uniform_2d_grid_mask((H, W), keep_frac)

            rng_aud1 = np.random.default_rng(6100 + keep_pct * 10 + si)
            rng_aud2 = np.random.default_rng(7100 + keep_pct * 10 + si)

            # Causal previous-frame state per stateful strategy
            st_hyb_1d_fp: tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None] = (None, None, None)
            st_hyb_1d_pc: tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None] = (None, None, None)
            st_m1_hyb: tuple[np.ndarray | None, np.ndarray | None] = (None, None)
            st_m1_aud: tuple[np.ndarray | None, np.ndarray | None] = (None, None)

            for t, gt in enumerate(frames):
                # 1) 1D single_sweep_hybrid (exact a38a04c controller, using PConv state for PC and FP state for FP)
                pr_1d_pc, ppr_1d_pc, pu_1d_pc = st_hyb_1d_pc
                out_1d_pc = run_single_sweep_scan(
                    gt, skip_frac,
                    prev_rec=pr_1d_pc if t > 0 else None,
                    prev_unc=pu_1d_pc if t > 0 else None,
                    prev_prev_rec=ppr_1d_pc if t > 0 else None,
                    adaptive_params=adapt_params,
                    sweep_params=DEFAULT_SINGLE_SWEEP_PARAMS,
                    n_audit=0,
                )
                m_hyb_1d_pc = out_1d_pc["mask_full"]

                pr_1d_fp, ppr_1d_fp, pu_1d_fp = st_hyb_1d_fp
                out_1d_fp = run_single_sweep_scan(
                    gt, skip_frac,
                    prev_rec=pr_1d_fp if t > 0 else None,
                    prev_unc=pu_1d_fp if t > 0 else None,
                    prev_prev_rec=ppr_1d_fp if t > 0 else None,
                    adaptive_params=adapt_params,
                    sweep_params=DEFAULT_SINGLE_SWEEP_PARAMS,
                    n_audit=0,
                )
                m_hyb_1d_fp = out_1d_fp["mask_full"]

                # 2) Mode 1 In-Frame (0 revisits, no prev_rec)
                out_m1_inf = run_mode1_online_2d_scan(gt, keep_frac=keep_frac, prev_rec=None, n_audit=0)

                # 3) Mode 1 Hybrid (0 revisits, causal prev_rec)
                pr_m1, ppr_m1 = st_m1_hyb
                out_m1_hyb = run_mode1_online_2d_scan(
                    gt, keep_frac=keep_frac,
                    prev_rec=pr_m1 if t > 0 else None,
                    prev_prev_rec=ppr_m1 if t > 0 else None,
                    n_audit=0,
                )

                # 4) Mode 1 Hybrid + 5% Omission Audit (0 revisits)
                pr_m1a, ppr_m1a = st_m1_aud
                out_m1_aud = run_mode1_online_2d_scan(
                    gt, keep_frac=keep_frac,
                    prev_rec=pr_m1a if t > 0 else None,
                    prev_prev_rec=ppr_m1a if t > 0 else None,
                    n_audit=n_aud,
                    rng_audit=rng_aud1,
                )

                # 5) Mode 2 Scout-Omit-Zoom (1 coarse pass)
                out_m2 = run_mode2_scout_zoom_scan(gt, keep_frac=keep_frac, n_audit=0)

                # 6) Mode 2 + 5% Omission Audit (1 coarse pass)
                out_m2_aud = run_mode2_scout_zoom_scan(gt, keep_frac=keep_frac, n_audit=n_aud, rng_audit=rng_aud2)

                # Strict EXACT total pixel-hop budget assertion across ALL strategies
                for tag, mk in [
                    ("uniform_1d_row", m_1d),
                    ("uniform_2d_grid", m_2d),
                    ("single_sweep_hybrid_fp", m_hyb_1d_fp),
                    ("single_sweep_hybrid_pc", m_hyb_1d_pc),
                    ("mode1_inframe", out_m1_inf["mask_full"]),
                    ("mode1_hybrid", out_m1_hyb["mask_full"]),
                    ("mode1_audit_full", out_m1_aud["mask_full"]),
                    ("mode2_scout_zoom", out_m2["mask_full"]),
                    ("mode2_audit_full", out_m2_aud["mask_full"]),
                ]:
                    got = int((~mk).sum())
                    if got != n_hops:
                        raise RuntimeError(f"Budget mismatch for {tag}: {got} != {n_hops}")

                # Reconstruct stateful methods (including t=0 for causal state propagation)
                rec_1d_fp, unc_1d_fp = reconstruct_fast_physics_2d(gt, m_hyb_1d_fp, gate_outliers=True)
                st_hyb_1d_fp = (rec_1d_fp, pr_1d_fp, unc_1d_fp)

                rec_1d_pc, unc_1d_pc = reconstruct_pconv_v2_fair(gt, m_hyb_1d_pc, model, sf_notta, device=device, tta=False)
                st_hyb_1d_pc = (rec_1d_pc, pr_1d_pc, unc_1d_pc)

                rec_m1_hyb_fp, unc_m1_hyb_fp = reconstruct_fast_physics_2d(gt, out_m1_hyb["mask_full"], gate_outliers=False)
                st_m1_hyb = (rec_m1_hyb_fp, pr_m1)

                rec_m1_aud_best, unc_m1_aud_best = reconstruct_fast_physics_2d(gt, out_m1_aud["mask_full"], gate_outliers=False)
                st_m1_aud = (rec_m1_aud_best, pr_m1a)

                if t == 0:
                    continue  # Exclude t=0 from causal scoring (matches fit_val_wave4.py)

                # Fast-physics reconstructions on t >= 1
                rec_u1d_fp, unc_u1d_fp = reconstruct_fast_physics_2d(gt, m_1d, gate_outliers=True)
                rec_u2d_fp, unc_u2d_fp = reconstruct_fast_physics_2d(gt, m_2d, gate_outliers=False)
                rec_m1_inf_fp, unc_m1_inf_fp = reconstruct_fast_physics_2d(gt, out_m1_inf["mask_full"], gate_outliers=False)
                rec_m1_aud_cert, unc_m1_aud_cert = reconstruct_fast_physics_2d(gt, out_m1_aud["mask_plan"], gate_outliers=False)
                rec_m2_fp, unc_m2_fp = reconstruct_fast_physics_2d(gt, out_m2["mask_full"], gate_outliers=False)
                rec_m2_aud_cert, unc_m2_aud_cert = reconstruct_fast_physics_2d(gt, out_m2_aud["mask_plan"], gate_outliers=False)
                rec_m2_aud_best, unc_m2_aud_best = reconstruct_fast_physics_2d(gt, out_m2_aud["mask_full"], gate_outliers=False)

                row_csv: dict[str, Any] = {
                    "sequence": sname,
                    "frame_idx": t,
                    "filename": seq_fnames[sname][t],
                    "keep_pct": keep_pct,
                    "n_hops": n_hops,
                    "n_audit": n_aud,
                    "data_range": float(gt.max() - gt.min()),
                    "revisits_mode1": int(out_m1_hyb["revisits"]),
                    "revisits_mode2": int(out_m2["revisits"]),
                }
                for skey, rc, mk, uc, rev in [
                    ("uniform_1d_row", rec_u1d_fp, m_1d, unc_u1d_fp, 0),
                    ("uniform_2d_grid", rec_u2d_fp, m_2d, unc_u2d_fp, 0),
                    ("single_sweep_hybrid", rec_1d_fp, m_hyb_1d_fp, unc_1d_fp, out_1d_fp["revisits"]),
                    ("mode1_inframe", rec_m1_inf_fp, out_m1_inf["mask_full"], unc_m1_inf_fp, out_m1_inf["revisits"]),
                    ("mode1_hybrid", rec_m1_hyb_fp, out_m1_hyb["mask_full"], unc_m1_hyb_fp, out_m1_hyb["revisits"]),
                    ("mode1_audit_cert", rec_m1_aud_cert, out_m1_aud["mask_plan"], unc_m1_aud_cert, out_m1_aud["revisits"]),
                    ("mode1_audit_best", rec_m1_aud_best, out_m1_aud["mask_full"], unc_m1_aud_best, out_m1_aud["revisits"]),
                    ("mode2_scout_zoom", rec_m2_fp, out_m2["mask_full"], unc_m2_fp, out_m2["revisits"]),
                    ("mode2_audit_cert", rec_m2_aud_cert, out_m2_aud["mask_plan"], unc_m2_aud_cert, out_m2_aud["revisits"]),
                    ("mode2_audit_best", rec_m2_aud_best, out_m2_aud["mask_full"], unc_m2_aud_best, out_m2_aud["revisits"]),
                ]:
                    mt = compute_metrics(gt, rc, mk, uc)
                    fp_scores[skey].append({"full_PSNR": mt["full_PSNR"], "full_SSIM": mt["full_SSIM"], "full_MSE": mt["full_MSE"]})
                    revisit_totals[skey] += int(rev)
                    row_csv[f"{skey}_fp_PSNR"] = mt["full_PSNR"]
                    row_csv[f"{skey}_fp_SSIM"] = mt["full_SSIM"]
                    row_csv[f"{skey}_fp_MSE"] = mt["full_MSE"]

                # Omission Audit Certificates (90% level, alpha=0.10)
                c_m1 = certify_omission_audit_2d(gt, rec_m1_aud_cert, unc_m1_aud_cert, out_m1_aud["mask_plan"], out_m1_aud["audit_pixels"], alpha=0.10)
                c_m2 = certify_omission_audit_2d(gt, rec_m2_aud_cert, unc_m2_aud_cert, out_m2_aud["mask_plan"], out_m2_aud["audit_pixels"], alpha=0.10)
                audit_m1_rows.append(c_m1)
                audit_m2_rows.append(c_m2)
                for pfx, cd in [("m1_aud", c_m1), ("m2_aud", c_m2)]:
                    row_csv[f"{pfx}_abs_cov"] = cd["unmeas_abs_cov"]
                    row_csv[f"{pfx}_q_abs_pct"] = cd["q_abs_cert_pct"]
                    row_csv[f"{pfx}_oracle_q_pct"] = cd["oracle_q_abs_pct"]
                    row_csv[f"{pfx}_width_ratio"] = cd["width_ratio_abs"]
                    row_csv[f"{pfx}_het_cov"] = cd["unmeas_het_cov"]
                    row_csv[f"{pfx}_het_hw_pct"] = cd["het_mean_hw_pct"]
                    row_csv[f"{pfx}_frac_lt_0p5pct"] = cd["unmeas_frac_lt_0p5pct"]

                # Frozen PConv-V2 reconstructions across all 5 core strategies
                rec_u1d_pc, unc_u1d_pc = reconstruct_pconv_v2_fair(gt, m_1d, model, sf_notta, device=device, tta=False)
                rec_u2d_pc, unc_u2d_pc = reconstruct_pconv_v2_fair(gt, m_2d, model, sf_notta, device=device, tta=False)
                rec_m1_pc, unc_m1_pc = reconstruct_pconv_v2_fair(gt, out_m1_hyb["mask_full"], model, sf_notta, device=device, tta=False)
                rec_m2_pc, unc_m2_pc = reconstruct_pconv_v2_fair(gt, out_m2["mask_full"], model, sf_notta, device=device, tta=False)
                for skey, rc, mk, uc in [
                    ("uniform_1d_row", rec_u1d_pc, m_1d, unc_u1d_pc),
                    ("uniform_2d_grid", rec_u2d_pc, m_2d, unc_u2d_pc),
                    ("single_sweep_hybrid", rec_1d_pc, m_hyb_1d_pc, unc_1d_pc),
                    ("mode1_hybrid", rec_m1_pc, out_m1_hyb["mask_full"], unc_m1_pc),
                    ("mode2_scout_zoom", rec_m2_pc, out_m2["mask_full"], unc_m2_pc),
                ]:
                    mt = compute_metrics(gt, rc, mk, uc)
                    pc_scores[skey].append({"full_PSNR": mt["full_PSNR"], "full_SSIM": mt["full_SSIM"], "full_MSE": mt["full_MSE"]})
                    row_csv[f"{skey}_pc_PSNR"] = mt["full_PSNR"]
                    row_csv[f"{skey}_pc_SSIM"] = mt["full_SSIM"]
                    row_csv[f"{skey}_pc_MSE"] = mt["full_MSE"]

                frame_csv_rows.append(row_csv)

        if out_dir is not None:
            _save_csv(out_dir / f"val_frames_keep{keep_pct}.csv", frame_csv_rows)

        fp_agg = {}
        for s in fp_strats:
            m_mse = float(np.mean([r["full_MSE"] for r in fp_scores[s]]))
            fp_agg[s] = {
                "full_PSNR": float(np.mean([r["full_PSNR"] for r in fp_scores[s]])),
                "median_PSNR": float(np.median([r["full_PSNR"] for r in fp_scores[s]])),
                "pooled_MSE_PSNR": _psnr_of_mean_mse(m_mse, 65535.0),
                "full_SSIM": float(np.mean([r["full_SSIM"] for r in fp_scores[s]])),
                "full_MSE": m_mse,
                "revisits_total": int(revisit_totals[s]),
            }
        pc_agg = {}
        for s in pc_strats:
            m_mse = float(np.mean([r["full_MSE"] for r in pc_scores[s]]))
            pc_agg[s] = {
                "full_PSNR": float(np.mean([r["full_PSNR"] for r in pc_scores[s]])),
                "median_PSNR": float(np.median([r["full_PSNR"] for r in pc_scores[s]])),
                "pooled_MSE_PSNR": _psnr_of_mean_mse(m_mse, 65535.0),
                "full_SSIM": float(np.mean([r["full_SSIM"] for r in pc_scores[s]])),
                "full_MSE": m_mse,
            }

        # Paired bootstrap CIs & win counts vs BOTH 1D single_sweep_hybrid (PConv-V2) AND uniform_2d_grid (Fast-Physics)
        hyb1d_pc_psnr = [r["full_PSNR"] for r in pc_scores["single_sweep_hybrid"]]
        hyb1d_fp_psnr = [r["full_PSNR"] for r in fp_scores["single_sweep_hybrid"]]
        u2d_fp_psnr = [r["full_PSNR"] for r in fp_scores["uniform_2d_grid"]]
        m1_fp_psnr = [r["full_PSNR"] for r in fp_scores["mode1_hybrid"]]
        m1_inf_fp_psnr = [r["full_PSNR"] for r in fp_scores["mode1_inframe"]]
        m2_fp_psnr = [r["full_PSNR"] for r in fp_scores["mode2_scout_zoom"]]

        paired = {
            "mode1_hybrid_fp_vs_1d_hybrid_pconv": paired_bootstrap_ci(m1_fp_psnr, hyb1d_pc_psnr),
            "mode1_inframe_fp_vs_1d_hybrid_pconv": paired_bootstrap_ci(m1_inf_fp_psnr, hyb1d_pc_psnr),
            "mode2_scout_fp_vs_1d_hybrid_pconv": paired_bootstrap_ci(m2_fp_psnr, hyb1d_pc_psnr),
            "mode1_hybrid_fp_vs_1d_hybrid_fp": paired_bootstrap_ci(m1_fp_psnr, hyb1d_fp_psnr),
            "mode2_scout_fp_vs_1d_hybrid_fp": paired_bootstrap_ci(m2_fp_psnr, hyb1d_fp_psnr),
            "mode1_hybrid_fp_vs_uniform_2d_fp": paired_bootstrap_ci(m1_fp_psnr, u2d_fp_psnr),
            "mode1_inframe_fp_vs_uniform_2d_fp": paired_bootstrap_ci(m1_inf_fp_psnr, u2d_fp_psnr),
            "mode2_scout_fp_vs_uniform_2d_fp": paired_bootstrap_ci(m2_fp_psnr, u2d_fp_psnr),
            "mode2_scout_fp_vs_mode1_hybrid_fp": paired_bootstrap_ci(m2_fp_psnr, m1_fp_psnr),
        }

        def _agg_audit(rows: list[dict[str, Any]]) -> dict[str, float | int]:
            return {
                "n_frames": len(rows),
                "n_audit_per_frame": int(rows[0]["n_audit"]),
                "guaranteed_prob": float(rows[0]["guaranteed_prob"]),
                "mean_unmeas_abs_cov": float(np.mean([r["unmeas_abs_cov"] for r in rows])),
                "min_unmeas_abs_cov": float(np.min([r["unmeas_abs_cov"] for r in rows])),
                "mean_q_abs_cert_pct": float(np.mean([r["q_abs_cert_pct"] for r in rows])),
                "mean_oracle_q_abs_pct": float(np.mean([r["oracle_q_abs_pct"] for r in rows])),
                "mean_width_ratio_abs": float(np.mean([r["width_ratio_abs"] for r in rows])),
                "mean_unmeas_het_cov": float(np.mean([r["unmeas_het_cov"] for r in rows])),
                "mean_het_hw_pct": float(np.mean([r["het_mean_hw_pct"] for r in rows])),
                "mean_unmeas_frac_lt_0p5pct": float(np.mean([r["unmeas_frac_lt_0p5pct"] for r in rows])),
            }

        aud_summary = {
            "mode1_audit": _agg_audit(audit_m1_rows),
            "mode2_audit": _agg_audit(audit_m2_rows),
        }

        print(f"  {'Strategy':22s} | {'Rev':>3s} | {'FastPhys PSNR':>13s} | {'FP SSIM':>8s} | {'PConv-V2 PSNR':>13s}", flush=True)
        print("  " + "-" * 72, flush=True)
        for s in fp_strats:
            a = fp_agg[s]
            pc_s = f"{pc_agg[s]['full_PSNR']:10.2f} dB" if s in pc_agg else "          n/a"
            print(f"  {s:22s} | {a['revisits_total']:3d} | {a['full_PSNR']:10.2f} dB | {a['full_SSIM']:8.4f} | {pc_s}", flush=True)

        print(
            f"  Paired vs 1D single_sweep_hybrid (PConv-V2={pc_agg['single_sweep_hybrid']['full_PSNR']:.2f} dB): "
            f"Mode1_hyb(FP) {paired['mode1_hybrid_fp_vs_1d_hybrid_pconv']['mean_diff']:+.2f} dB "
            f"(wins {paired['mode1_hybrid_fp_vs_1d_hybrid_pconv']['wins']}/30) | "
            f"Mode1_inf(FP) {paired['mode1_inframe_fp_vs_1d_hybrid_pconv']['mean_diff']:+.2f} dB | "
            f"Mode2(FP) {paired['mode2_scout_fp_vs_1d_hybrid_pconv']['mean_diff']:+.2f} dB "
            f"(wins {paired['mode2_scout_fp_vs_1d_hybrid_pconv']['wins']}/30)",
            flush=True,
        )
        for aname, ad in aud_summary.items():
            print(
                f"  Omission Audit [{aname}] (n={ad['n_audit_per_frame']}, 90%): "
                f"abs_cov={ad['mean_unmeas_abs_cov']:.4f} | q_abs={ad['mean_q_abs_cert_pct']:.3f}% range "
                f"(ratio {ad['mean_width_ratio_abs']:.3f}x vs oracle) | het_cov={ad['mean_unmeas_het_cov']:.4f} "
                f"(mean hw={ad['mean_het_hw_pct']:.3f}%)",
                flush=True,
            )

        results_by_budget[f"keep_{keep_pct}"] = {
            "keep_frac": keep_frac,
            "n_frames": 30,
            "fast_physics": fp_agg,
            "pconv_v2": pc_agg,
            "paired_vs_1d_hybrid": paired,
            "omission_audit": aud_summary,
        }

    # Step 2b: Standalone check across ALL 84 Val images (including 256x256 uint8 sequences, prev_rec=None)
    all84: dict[str, Any] = {}
    if run_all84:
        print("\n=== [Step 2b] Standalone All-84 Val Images Check (Fast-Physics, prev_rec=None, 0 Test) ===", flush=True)
        for keep_pct in (50, 25):
            keep_frac = keep_pct / 100.0
            skip_frac = 1.0 - keep_frac
            sc84 = {k: [] for k in ("uniform_1d_row", "uniform_2d_grid", "single_sweep_inframe_1d", "mode1_inframe", "mode2_scout_zoom")}
            for m in val_meta:
                gt = pack[m["key"]].astype(np.float64)
                if gt.ndim == 3:
                    gt = gt.mean(axis=-1)
                H, W = gt.shape
                n_hops = exact_hop_budget((H, W), keep_frac)
                m1d = make_uniform_1d_row_mask((H, W), keep_frac)
                m2d = make_uniform_2d_grid_mask((H, W), keep_frac)
                m1d_inf = run_single_sweep_scan(gt, skip_frac, prev_rec=None, sweep_params={**DEFAULT_SINGLE_SWEEP_PARAMS, "beta_ff": 0.0, "adapt_beta": False}, n_audit=0)["mask_full"]
                mm1 = run_mode1_online_2d_scan(gt, keep_frac=keep_frac, prev_rec=None, n_audit=0)["mask_full"]
                mm2 = run_mode2_scout_zoom_scan(gt, keep_frac=keep_frac, n_audit=0)["mask_full"]
                assert int((~m1d).sum()) == int((~m2d).sum()) == int((~m1d_inf).sum()) == int((~mm1).sum()) == int((~mm2).sum()) == n_hops
                for k, mk, go in [
                    ("uniform_1d_row", m1d, True),
                    ("uniform_2d_grid", m2d, False),
                    ("single_sweep_inframe_1d", m1d_inf, True),
                    ("mode1_inframe", mm1, False),
                    ("mode2_scout_zoom", mm2, False),
                ]:
                    rc, _ = reconstruct_fast_physics_2d(gt, mk, gate_outliers=go)
                    sc84[k].append(compute_metrics(gt, rc, mk)["full_PSNR"])
            all84[f"keep_{keep_pct}"] = {k: float(np.mean(v)) for k, v in sc84.items()}
            d = all84[f"keep_{keep_pct}"]
            print(
                f"  All-84 Val keep={keep_pct}% | u1d={d['uniform_1d_row']:.2f} | u2d={d['uniform_2d_grid']:.2f} | "
                f"1D_inf={d['single_sweep_inframe_1d']:.2f} | Mode1_inf={d['mode1_inframe']:.2f} | "
                f"Mode2(1 rev pass)={d['mode2_scout_zoom']:.2f} dB",
                flush=True,
            )

    return {
        "timelapse_30frames": results_by_budget,
        "all_84_standalone_fast_physics": all84,
        "elapsed_seconds": float(time.perf_counter() - t0),
    }


def main(argv: list[str] | None = None) -> int:
    _set_single_thread_env()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-val-npz", required=True, help="Path to Val-only train_val_pack.npz (strictly 0 test images)")
    ap.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-causality-tests", type=int, default=120)
    ap.add_argument("--out-json", default=str(THIS_DIR / "artifacts" / "val_killtest_summary.json"))
    ap.add_argument("--update-step2a-csvs", action="store_true", help="Re-run Step 2a only to export per-frame Val CSVs and 4-aggregation stats while verifying bit-match to existing JSON")
    args = ap.parse_args(argv)

    workers = max(1, min(4, int(args.workers)))
    t0 = time.perf_counter()

    pack = np.load(args.train_val_npz)
    meta = json.loads(str(pack["meta_json"]))
    test_images_seen = len(meta.get("test", []))
    assert "test" not in meta and test_images_seen == 0, "Data pack must NOT contain test split!"
    val_meta = meta["val"]
    for m in val_meta:
        if str(m.get("key", "")).startswith("test"):
            test_images_seen += 1
    assert test_images_seen == 0, f"Detected test images in Val split: {test_images_seen}"
    assert len(val_meta) == 84, f"Expected 84 Val images, got {len(val_meta)}"
    print(f"[val_killtest] Loaded Val strictly: {len(val_meta)} Val images, test_images_seen={test_images_seen} | device={args.device} | workers={workers}", flush=True)

    out_path = Path(args.out_json)
    out_dir = out_path.parent
    ckpt = PARENT_DIR / "weights" / "pconv_unet_unc_best.pt"
    adapt_params = json.loads((PARENT_DIR / "artifacts" / "adaptive_params.json").read_text())["best_params"]
    model, ckpt_meta = load_pconv_checkpoint(str(ckpt), device=args.device)
    sf_notta = float(ckpt_meta["sigma_cal_factor_notta"])

    frozen_constants = {
        "mode1_params": DEFAULT_MODE1_PARAMS,
        "mode2_coarse_stride": 4,
        "mode2_scout_weights": {"grad": 0.35, "curv": 0.35, "dis_cub_lin": 0.30, "sigma_grad": 1.2, "sigma_curv": 1.2, "sigma_dis": 1.0},
        "fast_physics_unc_weights": {"grad": 0.55, "curv": 0.45, "sigma": 1.0, "floor_frac": 0.002},
        "audit_hop_fraction": 0.05,
        "audit_alpha": 0.10,
        "keep_fracs": [0.50, 0.25],
    }

    if args.update_step2a_csvs:
        prev_payload = json.loads(out_path.read_text())
        step2_new = run_step2_matched_budget_val(
            pack, val_meta, model, sf_notta, adapt_params, device=args.device, out_dir=out_dir, run_all84=False
        )
        # Verify exact match of all 30-frame means against committed 0acac3e Val summary
        for kp in ("keep_50", "keep_25"):
            old_fp = prev_payload["step2_matched_budget"]["timelapse_30frames"][kp]["fast_physics"]
            new_fp = step2_new["timelapse_30frames"][kp]["fast_physics"]
            for s in old_fp:
                diff = abs(old_fp[s]["full_PSNR"] - new_fp[s]["full_PSNR"])
                assert diff < 1e-6, f"Val Step 2a mean drift for {kp}/{s}: {diff}"
        prev_payload["test_images_seen"] = int(test_images_seen)
        prev_payload["frozen_constants"] = frozen_constants
        prev_payload["step2_matched_budget"]["timelapse_30frames"] = step2_new["timelapse_30frames"]
        out_path.write_text(json.dumps(prev_payload, indent=2))
        print(f"\n[val_killtest] Updated 30-frame Val CSVs & 4-aggregation JSON (exact match <1e-6) in {time.perf_counter()-t0:.1f}s.", flush=True)
        return 0

    # Step 1: Val Redundancy Proof
    step1 = run_step1_redundancy_proof(pack, val_meta)

    # Step 2: Matched-Budget Comparison + Omission Audit
    step2 = run_step2_matched_budget_val(pack, val_meta, model, sf_notta, adapt_params, device=args.device, out_dir=out_dir, run_all84=True)

    # Causality Scramble Verification (>= 100 pixel/row scrambles, 0 violations)
    print(f"\n=== [Step 2c] Mode 1 Causality Scramble Verification ({args.n_causality_tests} tests, workers={workers}) ===", flush=True)
    tc0 = time.perf_counter()
    c_frames = [
        pack["val_0005"].astype(np.float64),
        pack["val_0030"].astype(np.float64),
        pack["val_0078"].astype(np.float64),
        pack["val_0080"].astype(np.float64),
    ]
    c_prevs = [
        pack["val_0004"].astype(np.float64),
        pack["val_0029"].astype(np.float64),
        None,
        None,
    ]
    per_w = args.n_causality_tests // workers
    rem = args.n_causality_tests % workers
    tasks = []
    for wi in range(workers):
        cnt = per_w + (1 if wi < rem else 0)
        if cnt > 0:
            tasks.append((c_frames, c_prevs, cnt, 2026 + wi * 1000, DEFAULT_MODE1_PARAMS))
    if workers == 1:
        parts = [_causality_worker(tasks[0])]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            parts = list(ex.map(_causality_worker, tasks))
    causality = {
        "n_tests": int(sum(p["n_tests"] for p in parts)),
        "pixel_scrambles": int(sum(p["pixel_scrambles"] for p in parts)),
        "row_scrambles": int(sum(p["row_scrambles"] for p in parts)),
        "violations": int(sum(p["violations"] for p in parts)),
        "passed": bool(sum(p["violations"] for p in parts) == 0 and sum(p["n_tests"] for p in parts) >= 100),
        "elapsed_seconds": float(time.perf_counter() - tc0),
    }
    print(
        f"  Causality scrambles: {causality['n_tests']} tests "
        f"({causality['pixel_scrambles']} pixel + {causality['row_scrambles']} row) | "
        f"violations={causality['violations']} | passed={causality['passed']} ({causality['elapsed_seconds']:.1f}s)",
        flush=True,
    )
    assert causality["passed"], f"Causality check FAILED: {causality}"

    # Check Val Kill-Test Pass Bar (>= +1.0 dB vs 1D single_sweep_hybrid PConv-V2 at 50% or 25% & 0 causality leaks)
    tl = step2["timelapse_30frames"]
    m1_gain_50 = tl["keep_50"]["paired_vs_1d_hybrid"]["mode1_hybrid_fp_vs_1d_hybrid_pconv"]["mean_diff"]
    m1_gain_25 = tl["keep_25"]["paired_vs_1d_hybrid"]["mode1_hybrid_fp_vs_1d_hybrid_pconv"]["mean_diff"]
    m2_gain_50 = tl["keep_50"]["paired_vs_1d_hybrid"]["mode2_scout_fp_vs_1d_hybrid_pconv"]["mean_diff"]
    m2_gain_25 = tl["keep_25"]["paired_vs_1d_hybrid"]["mode2_scout_fp_vs_1d_hybrid_pconv"]["mean_diff"]
    pass_bar = bool(
        causality["violations"] == 0
        and (max(m1_gain_50, m1_gain_25, m2_gain_50, m2_gain_25) >= 1.0)
    )

    payload = {
        "test_images_seen": int(test_images_seen),
        "n_val_images": len(val_meta),
        "val_sequences": sorted(list({m["sequence"] for m in val_meta})),
        "frozen_constants": frozen_constants,
        "step1_redundancy_proof": step1,
        "step2_matched_budget": step2,
        "causality_verification": causality,
        "val_pass_bar": {
            "threshold_db": 1.0,
            "mode1_hybrid_gain_vs_1d_pconv_50_db": float(m1_gain_50),
            "mode1_hybrid_gain_vs_1d_pconv_25_db": float(m1_gain_25),
            "mode2_scout_gain_vs_1d_pconv_50_db": float(m2_gain_50),
            "mode2_scout_gain_vs_1d_pconv_25_db": float(m2_gain_25),
            "causality_violations": int(causality["violations"]),
            "passed": pass_bar,
        },
        "elapsed_seconds": float(time.perf_counter() - t0),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    print(
        f"\n[val_killtest] PASS_BAR={'PASS' if pass_bar else 'KILL'} | "
        f"Mode1 vs 1D_hyb(PConv): {m1_gain_50:+.2f} dB (50%), {m1_gain_25:+.2f} dB (25%) | "
        f"Mode2 vs 1D_hyb(PConv): {m2_gain_50:+.2f} dB (50%), {m2_gain_25:+.2f} dB (25%) | "
        f"Saved -> {out_path.name} ({payload['elapsed_seconds']:.1f}s, test_images_seen=0).",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
