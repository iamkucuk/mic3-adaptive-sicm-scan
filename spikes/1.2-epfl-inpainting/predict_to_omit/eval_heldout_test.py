#!/usr/bin/env python3
"""
Frozen 45-Frame Held-Out Test Evaluation + Inter-Pass Lateral Cell-Drift Crossover
+ Real Visual Figure Renderer for Predict-to-Omit 2D Hopping-Mode SICM (Step 3).

Strict scientific safeguards:
  1. Reads frozen constants from `predict_to_omit/artifacts/val_killtest_summary.json`
     and asserts `test_images_seen == 0`, `val_pass_bar.passed is True`, and
     `causality_verification.violations == 0` BEFORE loading held-out test data.
  2. Never modifies any existing `a38a04c` file or `weights/pconv_unet_unc_best.pt`.
  3. Asserts exact matched pixel-hop budget `N_hops = round(keep_frac * H * W)`
     across ALL baselines and modes on every held-out frame.
  4. Runs synthetic inter-pass lateral cell-drift crossover (`0, 2, 4, 8` px shift
     between Pass 1 and Pass 2) proving the exact drift speed where Mode 1 (0 revisits)
     beats Mode 2 (coarse-to-fine, 1 coarse pass).
  5. Renders one real unmodified figure:
     `predict_to_omit/figures/predict_to_omit_masks_unmodified.png`.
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import shift as nd_shift

THIS_DIR = Path(__file__).resolve().parent
PARENT_DIR = THIS_DIR.parent
for p in (str(THIS_DIR), str(PARENT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from method import DEFAULT_SINGLE_SWEEP_PARAMS, run_single_sweep_scan
from metrics_utils import clustered_bootstrap_ci, compute_metrics, paired_bootstrap_ci
from pconv_model import load_pconv_checkpoint
from planners_2d import (
    certify_omission_audit_2d,
    exact_hop_budget,
    make_uniform_1d_row_mask,
    make_uniform_2d_grid_mask,
    run_mode1_online_2d_scan,
    run_mode2_scout_zoom_scan,
)
from solvers_2d import reconstruct_fast_physics_2d, reconstruct_pconv_v2_fair


def _set_single_thread_env() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"


def _save_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _eval_sequence_worker(task: tuple) -> dict[str, Any]:
    """Process one held-out sequence (16 frames -> 15 causal frames) for a given keep_pct
    across all fast-physics strategies + frozen PConv-V2 + inter-pass drift crossover."""
    _set_single_thread_env()
    import torch
    torch.set_num_threads(1)

    (
        seq_idx,
        seq_name,
        filenames,
        frames,
        keep_pct,
        mode1_params,
        adapt_params,
        audit_frac,
        audit_alpha,
        ckpt_path_str,
        device,
        drift_shifts,
        capture_visual,
    ) = task

    keep_frac = keep_pct / 100.0
    skip_frac = 1.0 - keep_frac
    H, W = frames.shape[1], frames.shape[2]
    n_hops = exact_hop_budget((H, W), keep_frac)
    n_aud = int(round(audit_frac * n_hops))

    model, ckpt_meta = load_pconv_checkpoint(ckpt_path_str, device=device)
    sf_notta = float(ckpt_meta["sigma_cal_factor_notta"])

    m_1d = make_uniform_1d_row_mask((H, W), keep_frac)
    m_2d = make_uniform_2d_grid_mask((H, W), keep_frac)

    rng_aud1 = np.random.default_rng(16100 + keep_pct * 10 + seq_idx)
    rng_aud2 = np.random.default_rng(17100 + keep_pct * 10 + seq_idx)

    st_hyb_1d_fp: tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None] = (None, None, None)
    st_hyb_1d_pc: tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None] = (None, None, None)
    st_m1_hyb: tuple[np.ndarray | None, np.ndarray | None] = (None, None)
    st_m1_aud: tuple[np.ndarray | None, np.ndarray | None] = (None, None)

    frame_rows: list[dict[str, Any]] = []
    drift_rows: list[dict[str, Any]] = []
    visual_bundle: dict[str, Any] | None = None

    for t in range(len(frames)):
        gt = frames[t].astype(np.float64)

        # 1) 1D single_sweep_hybrid (exact a38a04c controller)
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

        # 2) Mode 1 In-Frame (0 revisits)
        out_m1_inf = run_mode1_online_2d_scan(gt, keep_frac=keep_frac, prev_rec=None, params=mode1_params, n_audit=0)

        # 3) Mode 1 Hybrid (0 revisits, causal prev_rec)
        pr_m1, ppr_m1 = st_m1_hyb
        out_m1_hyb = run_mode1_online_2d_scan(
            gt, keep_frac=keep_frac,
            prev_rec=pr_m1 if t > 0 else None,
            prev_prev_rec=ppr_m1 if t > 0 else None,
            params=mode1_params,
            n_audit=0,
        )

        # 4) Mode 1 Hybrid + 5% Omission Audit (0 revisits)
        pr_m1a, ppr_m1a = st_m1_aud
        out_m1_aud = run_mode1_online_2d_scan(
            gt, keep_frac=keep_frac,
            prev_rec=pr_m1a if t > 0 else None,
            prev_prev_rec=ppr_m1a if t > 0 else None,
            params=mode1_params,
            n_audit=n_aud,
            rng_audit=rng_aud1,
        )

        # 5) Mode 2 Scout-Omit-Zoom (1 coarse pass)
        out_m2 = run_mode2_scout_zoom_scan(gt, keep_frac=keep_frac, n_audit=0)

        # 6) Mode 2 + 5% Omission Audit (1 coarse pass)
        out_m2_aud = run_mode2_scout_zoom_scan(gt, keep_frac=keep_frac, n_audit=n_aud, rng_audit=rng_aud2)

        # Strict matched pixel-hop budget check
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
                raise RuntimeError(f"Budget mismatch {tag} on {seq_name} t={t}: {got} != {n_hops}")

        # Stateful reconstructions (including t=0)
        rec_1d_fp, unc_1d_fp = reconstruct_fast_physics_2d(gt, m_hyb_1d_fp, gate_outliers=True)
        st_hyb_1d_fp = (rec_1d_fp, pr_1d_fp, unc_1d_fp)

        rec_1d_pc, unc_1d_pc = reconstruct_pconv_v2_fair(gt, m_hyb_1d_pc, model, sf_notta, device=device, tta=False)
        st_hyb_1d_pc = (rec_1d_pc, pr_1d_pc, unc_1d_pc)

        rec_m1_hyb_fp, unc_m1_hyb_fp = reconstruct_fast_physics_2d(gt, out_m1_hyb["mask_full"], gate_outliers=False)
        st_m1_hyb = (rec_m1_hyb_fp, pr_m1)

        rec_m1_aud_best, unc_m1_aud_best = reconstruct_fast_physics_2d(gt, out_m1_aud["mask_full"], gate_outliers=False)
        st_m1_aud = (rec_m1_aud_best, pr_m1a)

        if t == 0:
            continue

        # Fast-physics reconstructions on t >= 1
        rec_u1d_fp, unc_u1d_fp = reconstruct_fast_physics_2d(gt, m_1d, gate_outliers=True)
        rec_u2d_fp, unc_u2d_fp = reconstruct_fast_physics_2d(gt, m_2d, gate_outliers=False)
        rec_m1_inf_fp, unc_m1_inf_fp = reconstruct_fast_physics_2d(gt, out_m1_inf["mask_full"], gate_outliers=False)
        rec_m1_aud_cert, unc_m1_aud_cert = reconstruct_fast_physics_2d(gt, out_m1_aud["mask_plan"], gate_outliers=False)
        rec_m2_fp, unc_m2_fp = reconstruct_fast_physics_2d(gt, out_m2["mask_full"], gate_outliers=False)
        rec_m2_aud_cert, unc_m2_aud_cert = reconstruct_fast_physics_2d(gt, out_m2_aud["mask_plan"], gate_outliers=False)
        rec_m2_aud_best, unc_m2_aud_best = reconstruct_fast_physics_2d(gt, out_m2_aud["mask_full"], gate_outliers=False)

        # Frozen PConv-V2 reconstructions across all 5 core strategies
        rec_u1d_pc, unc_u1d_pc = reconstruct_pconv_v2_fair(gt, m_1d, model, sf_notta, device=device, tta=False)
        rec_u2d_pc, unc_u2d_pc = reconstruct_pconv_v2_fair(gt, m_2d, model, sf_notta, device=device, tta=False)
        rec_m1_pc, unc_m1_pc = reconstruct_pconv_v2_fair(gt, out_m1_hyb["mask_full"], model, sf_notta, device=device, tta=False)
        rec_m2_pc, unc_m2_pc = reconstruct_pconv_v2_fair(gt, out_m2["mask_full"], model, sf_notta, device=device, tta=False)

        c_m1 = certify_omission_audit_2d(gt, rec_m1_aud_cert, unc_m1_aud_cert, out_m1_aud["mask_plan"], out_m1_aud["audit_pixels"], alpha=audit_alpha)
        c_m2 = certify_omission_audit_2d(gt, rec_m2_aud_cert, unc_m2_aud_cert, out_m2_aud["mask_plan"], out_m2_aud["audit_pixels"], alpha=audit_alpha)

        row: dict[str, Any] = {
            "sequence": seq_name,
            "frame_idx": t,
            "filename": filenames[t],
            "keep_pct": keep_pct,
            "n_hops": n_hops,
            "n_audit": n_aud,
            "revisits_mode1": int(out_m1_hyb["revisits"]),
            "revisits_mode2": int(out_m2["revisits"]),
        }
        for skey, rc, mk, uc in [
            ("uniform_1d_row_fp", rec_u1d_fp, m_1d, unc_u1d_fp),
            ("uniform_2d_grid_fp", rec_u2d_fp, m_2d, unc_u2d_fp),
            ("single_sweep_hybrid_fp", rec_1d_fp, m_hyb_1d_fp, unc_1d_fp),
            ("mode1_inframe_fp", rec_m1_inf_fp, out_m1_inf["mask_full"], unc_m1_inf_fp),
            ("mode1_hybrid_fp", rec_m1_hyb_fp, out_m1_hyb["mask_full"], unc_m1_hyb_fp),
            ("mode1_audit_cert_fp", rec_m1_aud_cert, out_m1_aud["mask_plan"], unc_m1_aud_cert),
            ("mode1_audit_best_fp", rec_m1_aud_best, out_m1_aud["mask_full"], unc_m1_aud_best),
            ("mode2_scout_zoom_fp", rec_m2_fp, out_m2["mask_full"], unc_m2_fp),
            ("mode2_audit_cert_fp", rec_m2_aud_cert, out_m2_aud["mask_plan"], unc_m2_aud_cert),
            ("mode2_audit_best_fp", rec_m2_aud_best, out_m2_aud["mask_full"], unc_m2_aud_best),
            ("uniform_1d_row_pc", rec_u1d_pc, m_1d, unc_u1d_pc),
            ("uniform_2d_grid_pc", rec_u2d_pc, m_2d, unc_u2d_pc),
            ("single_sweep_hybrid_pc", rec_1d_pc, m_hyb_1d_pc, unc_1d_pc),
            ("mode1_hybrid_pc", rec_m1_pc, out_m1_hyb["mask_full"], unc_m1_pc),
            ("mode2_scout_zoom_pc", rec_m2_pc, out_m2["mask_full"], unc_m2_pc),
        ]:
            mt = compute_metrics(gt, rc, mk, uc)
            row[f"{skey}_PSNR"] = mt["full_PSNR"]
            row[f"{skey}_SSIM"] = mt["full_SSIM"]
            row[f"{skey}_MSE"] = mt["full_MSE"]

        for pfx, cd in [("m1_aud", c_m1), ("m2_aud", c_m2)]:
            row[f"{pfx}_abs_cov"] = cd["unmeas_abs_cov"]
            row[f"{pfx}_q_abs_pct"] = cd["q_abs_cert_pct"]
            row[f"{pfx}_oracle_q_pct"] = cd["oracle_q_abs_pct"]
            row[f"{pfx}_width_ratio"] = cd["width_ratio_abs"]
            row[f"{pfx}_het_cov"] = cd["unmeas_het_cov"]
            row[f"{pfx}_het_hw_pct"] = cd["het_mean_hw_pct"]
            row[f"{pfx}_frac_lt_0p5pct"] = cd["unmeas_frac_lt_0p5pct"]

        frame_rows.append(row)

        # Capture real unmodified visual arrays for figure (seq 0, t=5, keep=25%)
        if capture_visual and t == 5:
            visual_bundle = {
                "sequence": seq_name,
                "frame_idx": t,
                "filename": filenames[t],
                "keep_pct": keep_pct,
                "n_hops": n_hops,
                "gt": gt,
                "mask_1d_hyb": m_hyb_1d_pc,
                "rec_1d_hyb": rec_1d_pc,
                "psnr_1d_hyb": row["single_sweep_hybrid_pc_PSNR"],
                "mask_mode1": out_m1_hyb["mask_full"],
                "rec_mode1": rec_m1_hyb_fp,
                "psnr_mode1": row["mode1_hybrid_fp_PSNR"],
                "psnr_mode1_inframe": row["mode1_inframe_fp_PSNR"],
                "mask_mode2": out_m2["mask_full"],
                "rec_mode2": rec_m2_fp,
                "psnr_mode2": row["mode2_scout_zoom_fp_PSNR"],
                "u_scout": out_m2["u_scout"],
                "tau": out_m2["tau"],
            }

        # Synthetic Inter-Pass Lateral Cell-Drift Crossover (0, 2, 4, 8 px lateral shift)
        for dx_shift in drift_shifts:
            if dx_shift == 0:
                drift_rows.append({
                    "sequence": seq_name,
                    "frame_idx": t,
                    "keep_pct": keep_pct,
                    "drift_px": 0,
                    "mode1_hybrid_PSNR": row["mode1_hybrid_fp_PSNR"],
                    "mode1_inframe_PSNR": row["mode1_inframe_fp_PSNR"],
                    "mode2_scout_PSNR": row["mode2_scout_zoom_fp_PSNR"],
                    "mode1_hybrid_SSIM": row["mode1_hybrid_fp_SSIM"],
                    "mode2_scout_SSIM": row["mode2_scout_zoom_fp_SSIM"],
                })
            else:
                gt_sh = nd_shift(gt, (0.0, float(dx_shift)), order=1, mode="nearest")
                # Mode 2: Pass 1 coarse scout sees pre-drift `gt`, Pass 2 zoom sees post-drift `gt_sh`
                o2_d = run_mode2_scout_zoom_scan(gt, keep_frac=keep_frac, n_audit=0, pass2_gt=gt_sh)
                r2_d, _ = reconstruct_fast_physics_2d(o2_d["obs_img_full"], o2_d["mask_full"], gate_outliers=False)
                m2_d = compute_metrics(gt_sh, r2_d, o2_d["mask_full"])

                # Mode 1 Hybrid (0 revisits): single sweep on post-drift `gt_sh`, with UNSHIFTED stale `prev_rec`!
                o1_h = run_mode1_online_2d_scan(
                    gt_sh, keep_frac=keep_frac,
                    prev_rec=pr_m1, prev_prev_rec=ppr_m1,
                    params=mode1_params, n_audit=0,
                )
                r1_h, _ = reconstruct_fast_physics_2d(gt_sh, o1_h["mask_full"], gate_outliers=False)
                m1_h = compute_metrics(gt_sh, r1_h, o1_h["mask_full"])

                # Mode 1 In-Frame (0 revisits, no prev_rec): completely invariant to inter-frame drift!
                o1_i = run_mode1_online_2d_scan(gt_sh, keep_frac=keep_frac, prev_rec=None, params=mode1_params, n_audit=0)
                r1_i, _ = reconstruct_fast_physics_2d(gt_sh, o1_i["mask_full"], gate_outliers=False)
                m1_i = compute_metrics(gt_sh, r1_i, o1_i["mask_full"])

                drift_rows.append({
                    "sequence": seq_name,
                    "frame_idx": t,
                    "keep_pct": keep_pct,
                    "drift_px": int(dx_shift),
                    "mode1_hybrid_PSNR": m1_h["full_PSNR"],
                    "mode1_inframe_PSNR": m1_i["full_PSNR"],
                    "mode2_scout_PSNR": m2_d["full_PSNR"],
                    "mode1_hybrid_SSIM": m1_h["full_SSIM"],
                    "mode2_scout_SSIM": m2_d["full_SSIM"],
                })

        if t % 5 == 0 or t == len(frames) - 1:
            print(f"    [keep={keep_pct}%] {seq_name} frame {t}/{len(frames)-1} done", flush=True)

    return {
        "sequence": seq_name,
        "keep_pct": keep_pct,
        "frame_rows": frame_rows,
        "drift_rows": drift_rows,
        "visual_bundle": visual_bundle,
    }


def render_unmodified_visual_figure(bundle: dict[str, Any], out_path: Path) -> None:
    """Render one real unmodified visual figure from actual development SICM arrays."""
    gt = bundle["gt"]
    H, W = gt.shape
    dr = max(float(gt.max() - gt.min()), 1e-6)
    gt_n = (gt - gt.min()) / dr

    err_1d = np.abs(gt - bundle["rec_1d_hyb"]) / dr * 100.0
    err_m1 = np.abs(gt - bundle["rec_mode1"]) / dr * 100.0
    err_m2 = np.abs(gt - bundle["rec_mode2"]) / dr * 100.0
    vmax_err = float(np.percentile(err_1d, 99.2))
    vmax_err = max(vmax_err, 1.0)

    fig, axes = plt.subplots(2, 4, figsize=(16.8, 8.0), dpi=180)
    plt.subplots_adjust(wspace=0.20, hspace=0.34, top=0.87, bottom=0.085, left=0.03, right=0.97)

    fig.suptitle(
        f"Predict-to-Omit 2D Hopping-Mode SICM — Unmodified Development Frame "
        f"({bundle['sequence']}, t={bundle['frame_idx']}, {H}x{W}, Exact Matched Budget = {bundle['keep_pct']}% = {bundle['n_hops']:,} hops)",
        fontsize=12.5,
        fontweight="bold",
        y=0.96,
    )

    # Top row: GT + 3 hop masks (white = measured hop, dark = omitted)
    im0 = axes[0, 0].imshow(gt_n, cmap="inferno", aspect="auto")
    axes[0, 0].set_title("Ground Truth SICM Topography\n(Normalized Height [0, 1])", fontsize=10, pad=6)
    plt.colorbar(im0, ax=axes[0, 0], fraction=0.046, pad=0.03)

    axes[0, 1].imshow((~bundle["mask_1d_hyb"]).astype(float), cmap="gray", vmin=0, vmax=1, aspect="auto", interpolation="nearest")
    axes[0, 1].set_title("1D single_sweep_hybrid Mask\n(0 revisits; wastes glass hops)", fontsize=10, pad=6)

    axes[0, 2].imshow((~bundle["mask_mode1"]).astype(float), cmap="gray", vmin=0, vmax=1, aspect="auto", interpolation="nearest")
    axes[0, 2].set_title("Mode 1 Hybrid (0 rev, t-1 prior)\ndx∈{1,2,4,8}, dy∈{1..4}", fontsize=10, pad=6)

    axes[0, 3].imshow((~bundle["mask_mode2"]).astype(float), cmap="gray", vmin=0, vmax=1, aspect="auto", interpolation="nearest")
    axes[0, 3].set_title("Mode 2: Scout-Omit-Zoom Mask\n(1 revisit pass: 4x4 + 1x1 ROI)", fontsize=10, pad=6)

    # Bottom row: u_scout + 3 error maps on shared colorbar scale
    u_vis = bundle["u_scout"] / (np.percentile(bundle["u_scout"], 99) + 1e-12)
    im4 = axes[1, 0].imshow(np.clip(u_vis, 0.0, 1.0), cmap="viridis", aspect="auto")
    axes[1, 0].set_title("Pass-1 Scout Uncertainty u_scout\n(High = Cell Edge/Microvilli)", fontsize=10, pad=6)
    plt.colorbar(im4, ax=axes[1, 0], fraction=0.046, pad=0.03)

    inf_note = f" | Mode 1 In-Frame = {bundle['psnr_mode1_inframe']:.2f} dB" if "psnr_mode1_inframe" in bundle else ""
    for col, (err_map, ttl) in enumerate(
        [
            (err_1d, f"1D Hybrid (PConv-V2) Abs Err\nPSNR = {bundle['psnr_1d_hyb']:.2f} dB"),
            (err_m1, f"Mode 1 Hybrid (0 rev, t-1 prior) Abs Err\nPSNR = {bundle['psnr_mode1']:.2f} dB{inf_note}"),
            (err_m2, f"Mode 2 (Fast-Phys, 1 revisit pass) Abs Err\nPSNR = {bundle['psnr_mode2']:.2f} dB"),
        ],
        start=1,
    ):
        ime = axes[1, col].imshow(err_map, cmap="magma", vmin=0.0, vmax=vmax_err, aspect="auto")
        axes[1, col].set_title(ttl, fontsize=9.5, pad=6)
        cb = plt.colorbar(ime, ax=axes[1, col], fraction=0.046, pad=0.03)
        cb.set_label("% height range", fontsize=8)

    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])

    fig.text(
        0.5,
        0.018,
        "Note: Zenodo 24306933 PNG exports omit physical µm/nm calibration headers; topography is shown on normalized height [0, 1] (16-bit range = 65,535 counts).",
        ha="center",
        va="center",
        fontsize=8.5,
        color="#333333",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    _set_single_thread_env()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--val-summary-json", default=str(THIS_DIR / "artifacts" / "val_killtest_summary.json"))
    ap.add_argument("--out-dir", default=str(THIS_DIR / "artifacts"))
    ap.add_argument("--fig-path", default=str(THIS_DIR / "figures" / "predict_to_omit_masks_unmodified.png"))
    ap.add_argument("--figure-only", action="store_true", help="Regenerate only the visual figure (seq_2020_06_04, t=5, keep=25%) without overwriting CSVs/JSONs")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    workers = max(1, min(4, int(args.workers)))

    # 1. Strict pre-test verification from Val kill-test artifact
    val_summary = json.loads(Path(args.val_summary_json).read_text())
    assert int(val_summary["test_images_seen"]) == 0, "Val summary must have test_images_seen == 0!"
    assert bool(val_summary["val_pass_bar"]["passed"]) is True, "Val pass bar did NOT clear — aborting test run!"
    assert int(val_summary["causality_verification"]["violations"]) == 0, "Causality violations detected!"

    frozen = val_summary["frozen_constants"]
    mode1_params = frozen["mode1_params"]
    audit_frac = float(frozen["audit_hop_fraction"])
    audit_alpha = float(frozen["audit_alpha"])

    art_parent = PARENT_DIR / "artifacts"
    adapt_params = json.loads((art_parent / "adaptive_params.json").read_text())["best_params"]
    ckpt_path = PARENT_DIR / "weights" / "pconv_unet_unc_best.pt"
    pack_path = art_parent / "replay_adaptive_pack.npz"

    pack = np.load(pack_path)
    meta = json.loads(str(pack["meta_json"]))
    seq_names = list(meta.keys())
    drift_shifts = (0, 2, 4, 8)

    if args.figure_only:
        sname = seq_names[0]
        frames = pack[sname][:6].astype(np.float64)
        fnames = meta[sname]["filenames"][:6]
        so = _eval_sequence_worker((
            0, sname, fnames, frames, 25,
            mode1_params, adapt_params, audit_frac, audit_alpha,
            str(ckpt_path), args.device, (), True,
        ))
        bundle = so["visual_bundle"]
        assert bundle is not None, "visual_bundle was not captured"
        # Assert bit-consistent parity against committed CSV row before writing figure
        csv_ref_path = Path(args.out_dir) / "heldout_frames_keep25.csv"
        with open(csv_ref_path, newline="") as fh:
            ref_rows = [r for r in csv.DictReader(fh) if r["sequence"] == sname and int(r["frame_idx"]) == 5]
        assert len(ref_rows) == 1, f"Expected 1 committed CSV row for {sname} t=5"
        ref = ref_rows[0]
        for bkey, ckey in [
            ("psnr_1d_hyb", "single_sweep_hybrid_pc_PSNR"),
            ("psnr_mode1", "mode1_hybrid_fp_PSNR"),
            ("psnr_mode1_inframe", "mode1_inframe_fp_PSNR"),
            ("psnr_mode2", "mode2_scout_zoom_fp_PSNR"),
        ]:
            diff = abs(float(bundle[bkey]) - float(ref[ckey]))
            assert diff < 1e-4, f"Figure-only PSNR mismatch for {bkey}: got {bundle[bkey]} vs csv {ref[ckey]} (diff={diff})"
        render_unmodified_visual_figure(bundle, Path(args.fig_path))
        print(
            f"[eval_heldout_test --figure-only] Regenerated {args.fig_path} in {time.perf_counter() - t0:.1f}s "
            f"(1D={bundle['psnr_1d_hyb']:.2f}, M1={bundle['psnr_mode1']:.2f}, M1_inf={bundle['psnr_mode1_inframe']:.2f}, M2={bundle['psnr_mode2']:.2f} dB)",
            flush=True,
        )
        return 0

    print(
        f"[eval_heldout_test] Running ONE frozen held-out test pass on {len(seq_names)} unseen sequences "
        f"(45 causal frames) | device={args.device} | workers={workers}",
        flush=True,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "n_sequences": len(seq_names),
        "sequences": seq_names,
        "n_causal_frames": 45,
        "frozen_constants": frozen,
        "results": {},
        "drift_crossover": {},
    }
    captured_visual: dict[str, Any] | None = None

    for keep_pct in (50, 25):
        tasks = []
        for si, sname in enumerate(seq_names):
            frames = pack[sname].astype(np.float64)
            fnames = meta[sname]["filenames"]
            tasks.append((
                si,
                sname,
                fnames,
                frames,
                keep_pct,
                mode1_params,
                adapt_params,
                audit_frac,
                audit_alpha,
                str(ckpt_path),
                args.device,
                drift_shifts,
                bool(keep_pct == 25 and si == 0),
            ))

        if workers == 1 or args.device == "mps":
            # Avoid MPS multi-process contention; parallelize cleanly on CPU workers
            seq_outs = [_eval_sequence_worker(tk) for tk in tasks]
        else:
            with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as ex:
                seq_outs = list(ex.map(_eval_sequence_worker, tasks))

        frame_rows: list[dict[str, Any]] = []
        drift_rows: list[dict[str, Any]] = []
        for so in seq_outs:
            frame_rows.extend(so["frame_rows"])
            drift_rows.extend(so["drift_rows"])
            if so["visual_bundle"] is not None:
                captured_visual = so["visual_bundle"]

        _save_csv(out_dir / f"heldout_frames_keep{keep_pct}.csv", frame_rows)
        _save_csv(out_dir / f"heldout_drift_keep{keep_pct}.csv", drift_rows)

        all_keys = [
            "uniform_1d_row_fp",
            "uniform_2d_grid_fp",
            "single_sweep_hybrid_fp",
            "mode1_inframe_fp",
            "mode1_hybrid_fp",
            "mode1_audit_cert_fp",
            "mode1_audit_best_fp",
            "mode2_scout_zoom_fp",
            "mode2_audit_cert_fp",
            "mode2_audit_best_fp",
            "uniform_1d_row_pc",
            "uniform_2d_grid_pc",
            "single_sweep_hybrid_pc",
            "mode1_hybrid_pc",
            "mode2_scout_zoom_pc",
        ]
        agg = {}
        for k in all_keys:
            m_mse = float(np.mean([r[f"{k}_MSE"] for r in frame_rows]))
            agg[k] = {
                "full_PSNR": float(np.mean([r[f"{k}_PSNR"] for r in frame_rows])),
                "median_PSNR": float(np.median([r[f"{k}_PSNR"] for r in frame_rows])),
                "pooled_MSE_PSNR": float(10.0 * math.log10((65535.0 ** 2) / m_mse)) if m_mse > 0.0 else float("inf"),
                "full_SSIM": float(np.mean([r[f"{k}_SSIM"] for r in frame_rows])),
                "full_MSE": m_mse,
            }
        seq_cl = [r["sequence"] for r in frame_rows]

        by_seq = {}
        for s in sorted(seq_names):
            sr = [r for r in frame_rows if r["sequence"] == s]
            by_seq[s] = {
                "n_frames": len(sr),
                "n_hops": int(sr[0]["n_hops"]),
                "n_audit": int(sr[0]["n_audit"]),
                "uniform_1d_row_fp_PSNR": float(np.mean([r["uniform_1d_row_fp_PSNR"] for r in sr])),
                "uniform_2d_grid_fp_PSNR": float(np.mean([r["uniform_2d_grid_fp_PSNR"] for r in sr])),
                "single_sweep_hybrid_pc_PSNR": float(np.mean([r["single_sweep_hybrid_pc_PSNR"] for r in sr])),
                "mode1_inframe_fp_PSNR": float(np.mean([r["mode1_inframe_fp_PSNR"] for r in sr])),
                "mode1_hybrid_fp_PSNR": float(np.mean([r["mode1_hybrid_fp_PSNR"] for r in sr])),
                "mode2_scout_zoom_fp_PSNR": float(np.mean([r["mode2_scout_zoom_fp_PSNR"] for r in sr])),
            }

        b_1d = agg["single_sweep_hybrid_pc"]
        b_2d = agg["uniform_2d_grid_fp"]
        best_mean = max(b_1d["full_PSNR"], b_2d["full_PSNR"])
        best_med = max(b_1d["median_PSNR"], b_2d["median_PSNR"])
        best_pool = max(b_1d["pooled_MSE_PSNR"], b_2d["pooled_MSE_PSNR"])
        best_base_mean_key = "uniform_2d_grid_fp" if b_2d["full_PSNR"] >= b_1d["full_PSNR"] else "single_sweep_hybrid_pc"
        best_base_pool_key = "uniform_2d_grid_fp" if b_2d["pooled_MSE_PSNR"] >= b_1d["pooled_MSE_PSNR"] else "single_sweep_hybrid_pc"
        four_agg: dict[str, Any] = {}
        for tgt in ("mode1_hybrid_fp", "mode1_inframe_fp", "mode2_scout_zoom_fp"):
            t_st = agg[tgt]
            four_agg[tgt] = {
                "vs_1d_hybrid_pc": {
                    "delta_mean_PSNR": t_st["full_PSNR"] - b_1d["full_PSNR"],
                    "delta_median_PSNR": t_st["median_PSNR"] - b_1d["median_PSNR"],
                    "delta_pooled_MSE_PSNR": t_st["pooled_MSE_PSNR"] - b_1d["pooled_MSE_PSNR"],
                    "wins": int(sum(1 for r in frame_rows if r[f"{tgt}_PSNR"] > r["single_sweep_hybrid_pc_PSNR"] + 1e-12)),
                },
                "vs_uniform_2d_fp": {
                    "delta_mean_PSNR": t_st["full_PSNR"] - b_2d["full_PSNR"],
                    "delta_median_PSNR": t_st["median_PSNR"] - b_2d["median_PSNR"],
                    "delta_pooled_MSE_PSNR": t_st["pooled_MSE_PSNR"] - b_2d["pooled_MSE_PSNR"],
                    "wins": int(sum(1 for r in frame_rows if r[f"{tgt}_PSNR"] > r["uniform_2d_grid_fp_PSNR"] + 1e-12)),
                },
                "vs_best_baseline": {
                    "best_baseline_mean": best_base_mean_key,
                    "best_baseline_pooled": best_base_pool_key,
                    "delta_mean_PSNR": t_st["full_PSNR"] - best_mean,
                    "delta_median_PSNR": t_st["median_PSNR"] - best_med,
                    "delta_pooled_MSE_PSNR": t_st["pooled_MSE_PSNR"] - best_pool,
                },
            }
        four_agg["mode2_vs_mode1_wins"] = int(
            sum(1 for r in frame_rows if r["mode2_scout_zoom_fp_PSNR"] > r["mode1_hybrid_fp_PSNR"] + 1e-12)
        )

        paired: dict[str, Any] = {}
        for tgt in ("mode1_hybrid_fp", "mode1_inframe_fp", "mode2_scout_zoom_fp", "mode1_audit_best_fp", "mode2_audit_best_fp"):
            paired[tgt] = {}
            for base in ("single_sweep_hybrid_pc", "single_sweep_hybrid_fp", "uniform_2d_grid_fp", "uniform_1d_row_pc"):
                pf = paired_bootstrap_ci([r[f"{tgt}_PSNR"] for r in frame_rows], [r[f"{base}_PSNR"] for r in frame_rows])
                ps = clustered_bootstrap_ci([r[f"{tgt}_PSNR"] for r in frame_rows], [r[f"{base}_PSNR"] for r in frame_rows], seq_cl)
                mse_red = (1.0 - agg[tgt]["full_MSE"] / agg[base]["full_MSE"]) * 100.0
                paired[tgt][base] = {
                    "frame_bootstrap": pf,
                    "seq_3cluster_range": ps,
                    "full_MSE_reduction_pct": float(mse_red),
                }

        audit_agg = {}
        for pfx, label in [("m1_aud", "mode1_audit"), ("m2_aud", "mode2_audit")]:
            audit_agg[label] = {
                "n_frames": len(frame_rows),
                "n_audit_per_frame": int(frame_rows[0]["n_audit"]),
                "mean_unmeas_abs_cov": float(np.mean([r[f"{pfx}_abs_cov"] for r in frame_rows])),
                "min_unmeas_abs_cov": float(np.min([r[f"{pfx}_abs_cov"] for r in frame_rows])),
                "mean_q_abs_cert_pct": float(np.mean([r[f"{pfx}_q_abs_pct"] for r in frame_rows])),
                "mean_oracle_q_abs_pct": float(np.mean([r[f"{pfx}_oracle_q_pct"] for r in frame_rows])),
                "mean_width_ratio_abs": float(np.mean([r[f"{pfx}_width_ratio"] for r in frame_rows])),
                "mean_unmeas_het_cov": float(np.mean([r[f"{pfx}_het_cov"] for r in frame_rows])),
                "mean_het_hw_pct": float(np.mean([r[f"{pfx}_het_hw_pct"] for r in frame_rows])),
                "mean_unmeas_frac_lt_0p5pct": float(np.mean([r[f"{pfx}_frac_lt_0p5pct"] for r in frame_rows])),
            }

        audit_agg["n_audit_by_sequence"] = {s: by_seq[s]["n_audit"] for s in sorted(seq_names)}

        # Drift crossover summary per shift
        drift_summary = {}
        for dx_sh in drift_shifts:
            dr_s = [r for r in drift_rows if int(r["drift_px"]) == dx_sh]
            m1h = [r["mode1_hybrid_PSNR"] for r in dr_s]
            m1i = [r["mode1_inframe_PSNR"] for r in dr_s]
            m2s = [r["mode2_scout_PSNR"] for r in dr_s]
            pb = paired_bootstrap_ci(m1h, m2s)
            drift_summary[f"shift_{dx_sh}px"] = {
                "drift_px": int(dx_sh),
                "mode1_hybrid_PSNR": float(np.mean(m1h)),
                "mode1_inframe_PSNR": float(np.mean(m1i)),
                "mode2_scout_PSNR": float(np.mean(m2s)),
                "mode1_hybrid_minus_mode2_dB": float(pb["mean_diff"]),
                "mode1_hybrid_ci95_lo": float(pb["ci95_lo"]),
                "mode1_hybrid_ci95_hi": float(pb["ci95_hi"]),
                "mode1_hybrid_wins_vs_mode2": int(pb["wins"]),
                "n_frames": len(dr_s),
            }

        summary["results"][f"keep_{keep_pct}"] = {
            "keep_frac": keep_pct / 100.0,
            "n_frames": len(frame_rows),
            "revisits_mode1_total": int(sum(r["revisits_mode1"] for r in frame_rows)),
            "revisits_mode2_total": int(sum(r["revisits_mode2"] for r in frame_rows)),
            "strategies": agg,
            "by_sequence": by_seq,
            "four_aggregation_deltas": four_agg,
            "paired_comparisons": paired,
            "omission_audit": audit_agg,
        }
        summary["drift_crossover"][f"keep_{keep_pct}"] = drift_summary

        print(f"\n=== HELD-OUT 45-FRAME RESULTS — KEEP {keep_pct}% ===", flush=True)
        for s_lbl, fp_k, pc_k in [
            ("uniform_1d_row", "uniform_1d_row_fp", "uniform_1d_row_pc"),
            ("uniform_2d_grid", "uniform_2d_grid_fp", "uniform_2d_grid_pc"),
            ("1D single_sweep_hyb", "single_sweep_hybrid_fp", "single_sweep_hybrid_pc"),
            ("mode1_inframe (0 rev)", "mode1_inframe_fp", None),
            ("mode1_hybrid  (0 rev)", "mode1_hybrid_fp", "mode1_hybrid_pc"),
            ("mode1_audit_best", "mode1_audit_best_fp", None),
            ("mode2_scout  (1 pass)", "mode2_scout_zoom_fp", "mode2_scout_zoom_pc"),
            ("mode2_audit_best", "mode2_audit_best_fp", None),
        ]:
            pc_str = f"{agg[pc_k]['full_PSNR']:7.2f} dB" if pc_k else "       n/a"
            print(f"  {s_lbl:22s} | FastPhys={agg[fp_k]['full_PSNR']:6.2f} dB (SSIM {agg[fp_k]['full_SSIM']:.4f}) | PConv-V2={pc_str}", flush=True)

        print("  Inter-pass Lateral Cell-Drift Crossover (45 held-out frames):", flush=True)
        for dx_sh in drift_shifts:
            dd = drift_summary[f"shift_{dx_sh}px"]
            print(
                f"    shift={dx_sh} px | Mode1_hyb={dd['mode1_hybrid_PSNR']:6.2f} dB | "
                f"Mode1_inf={dd['mode1_inframe_PSNR']:6.2f} dB | Mode2={dd['mode2_scout_PSNR']:6.2f} dB | "
                f"Mode1-Mode2={dd['mode1_hybrid_minus_mode2_dB']:+6.2f} dB (wins {dd['mode1_hybrid_wins_vs_mode2']}/45)",
                flush=True,
            )

    if captured_visual is not None:
        render_unmodified_visual_figure(captured_visual, Path(args.fig_path))
        summary["visual_figure"] = {
            "path": str(Path(args.fig_path).relative_to(PARENT_DIR)),
            "sequence": captured_visual["sequence"],
            "frame_idx": int(captured_visual["frame_idx"]),
            "filename": captured_visual["filename"],
            "keep_pct": int(captured_visual["keep_pct"]),
            "n_hops": int(captured_visual["n_hops"]),
            "psnr_1d_hyb": float(captured_visual["psnr_1d_hyb"]),
            "psnr_mode1": float(captured_visual["psnr_mode1"]),
            "psnr_mode2": float(captured_visual["psnr_mode2"]),
        }
        print(f"\n[eval_heldout_test] Rendered unmodified visual figure -> {args.fig_path}", flush=True)

    summary["elapsed_seconds"] = float(time.perf_counter() - t0)
    (out_dir / "heldout_test_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[eval_heldout_test] Done in {summary['elapsed_seconds']:.1f}s -> heldout_test_summary.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
