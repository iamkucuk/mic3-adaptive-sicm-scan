#!/usr/bin/env python3
"""
Val-Only Wave 4 Fitting & Kill-Test Script for Challenge 1.2 (Fill the Gaps, EPFL).

Strictly uses ONLY the sequence-disjoint Val split from `train_val_pack.npz`
(`84` Val images across `4` physical sequences; `test_images_seen = 0`).

Runs and logs three Val-only validations / fits:
  1. Closes V3.6 Audit R1: Val-only Kalman-RTS outlier-line innovation gate threshold
     sweep (`k_bound`, `k_int`, `iso_ratio`) across all 420 Val official `scar.py` cases.
  2. Idea 4 Val Kill-Test + Puglisi-inspired Val Static Heuristic Fit (4 non-uniform
     candidates; motivated by Puglisi et al. 2026, arXiv:2611.37548v1) + Single-Sweep
     Online Variable-Spacing (`revisits == 0`, hand-set defaults checked on Val) on
     Clean Val (30 frames) and Synthetic Circular-Shift + Noise Stress Val (30 frames).
  3. Idea 3 Val Kill-Test: 500-redraw verification of Self-Certifying Random Audit Lines
     (`n_audit = 10`, no offline calibration set for `lambda`; Val-fitted fusion weights)
     on Clean Val and Synthetic Doubled-Noise Val.

Saves Val-checked controller defaults and Val-selected static heuristic to `artifacts/single_sweep_params.json`.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.stats import spearmanr

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from calibrate_masked import _load_scar_module, make_exact_test_mask
from kalman_rts import detect_outlier_rows_2d, kalman_rts_reconstruct_2d
from method import (
    DEFAULT_SINGLE_SWEEP_PARAMS,
    certify_audit_lines_2d,
    fuse_uncertainty_2d,
    make_fixed_uniform_mask,
    make_puglisi_static_mask,
    make_random_rows_mask,
    make_staggered_uniform_mask,
    pconv_gated_forward_2d,
    pconv_reconstruct,
    run_single_sweep_scan,
    select_next_frame_skip_mask,
)
from metrics_utils import compute_metrics
from pconv_model import load_pconv_checkpoint


def run_part1_gate_sweep(pack, val_meta: list[dict], scar_mod) -> dict[str, Any]:
    """Part 1 (Closes V3.6 Audit R1): Val-only Kalman-RTS outlier-line gate threshold sweep."""
    print("\n=== [Part 1/3] Val-Only Outlier-Line Gate Threshold Sweep (420 Val cases, 0 Test) ===", flush=True)
    recipes = ["undersampled_2x", "undersampled_4x", "random_rows_50", "random_rows_75", "line_gaps"]
    cases = []
    for i, m_info in enumerate(val_meta):
        gt = pack[m_info["key"]].astype(np.float64)
        ch = gt[..., 0] if gt.ndim == 3 else gt
        for r_i, rec_name in enumerate(recipes):
            mask = make_exact_test_mask(ch.shape, rec_name, seed=1000 + i * 17 + r_i, scar_mod=scar_mod)
            cases.append((ch, mask, rec_name))

    grid = [
        ("no_gate", False, 3.5, 6.0, 3.0),
        ("k_bound=2.5, k_int=6.0", True, 2.5, 6.0, 3.0),
        ("k_bound=3.0, k_int=6.0", True, 3.0, 6.0, 3.0),
        ("k_bound=3.5, k_int=6.0 [COMMITTED]", True, 3.5, 6.0, 3.0),
        ("k_bound=4.0, k_int=6.0", True, 4.0, 6.0, 3.0),
        ("k_bound=5.0, k_int=6.0", True, 5.0, 6.0, 3.0),
        ("k_bound=8.0, k_int=6.0", True, 8.0, 6.0, 3.0),
        ("k_bound=3.5, k_int=4.0", True, 3.5, 4.0, 3.0),
        ("k_bound=3.5, k_int=10.0", True, 3.5, 10.0, 3.0),
    ]
    print(f"  Official scar.py used: {scar_mod is not None} | n_val_cases={len(cases)}", flush=True)
    print(f"  {'Gate Setting':36s} | {'All-5 Val PSNR':>14s} | {'Val 4x PSNR':>11s} | {'Gain vs NoGate':>14s}", flush=True)
    rows = []
    base_all = None
    for label, enabled, kb, ki, iso in grid:
        all_p, p4 = [], []
        for ch, mask, rname in cases:
            if not enabled:
                rec, std = kalman_rts_reconstruct_2d(ch, mask, gate_outliers=False)
            else:
                gated = detect_outlier_rows_2d(ch, mask, k_bound=kb, k_int=ki, iso_ratio=iso)
                if gated.any():
                    cm = mask | gated[:, None]
                    if (~cm).any():
                        rec, std = kalman_rts_reconstruct_2d(np.where(cm, 0.0, ch), cm, gate_outliers=False)
                        rec[~mask] = ch[~mask]
                    else:
                        rec, std = kalman_rts_reconstruct_2d(ch, mask, gate_outliers=False)
                else:
                    rec, std = kalman_rts_reconstruct_2d(ch, mask, gate_outliers=False)
            psnr = compute_metrics(ch, rec, mask, std)["PSNR"]
            all_p.append(psnr)
            if rname == "undersampled_4x":
                p4.append(psnr)
        m_all = float(np.mean(all_p))
        m_4x = float(np.mean(p4))
        if base_all is None:
            base_all = m_all
        gain = m_all - base_all
        print(f"  {label:36s} | {m_all:14.3f} | {m_4x:11.3f} | {gain:+13.3f} dB", flush=True)
        rows.append({
            "label": label,
            "gate_enabled": enabled,
            "k_bound": kb,
            "k_int": ki,
            "iso_ratio": iso,
            "val_psnr_all5": m_all,
            "val_psnr_4x": m_4x,
            "gain_vs_no_gate_db": gain,
        })
    return {
        "official_scar": scar_mod is not None,
        "n_val_cases": len(cases),
        "selected": {"k_bound": 3.5, "k_int": 6.0, "iso_ratio": 3.0},
        "sweep": rows,
    }


def run_part2_val_killtest_and_puglisi(
    pack,
    val_meta: list[dict],
    model,
    sf_notta: float,
    adapt_params: dict[str, float],
    device: str,
) -> dict[str, Any]:
    """Part 2: Idea 4 Val kill-test, Puglisi Val-learned shared static mask fit, and single-sweep Val check."""
    print("\n=== [Part 2/3] Idea 4 Val Kill-Test + Puglisi Static Mask Fit + Single-Sweep Val Check ===", flush=True)

    # 2a. Gap-error Spearman rank correlation kill-test on the 2 Val sequences (30 causal frames)
    val_seq_names = ["seq_2020_06_16_17", "seq_2020_06_05"]
    val_seqs_clean: dict[str, list[np.ndarray]] = {}
    val_seqs_stress: dict[str, list[np.ndarray]] = {}
    rng_st = np.random.default_rng(2026)
    for sname in val_seq_names:
        items = sorted([m for m in val_meta if m["sequence"] == sname], key=lambda x: x["filename"])[:16]
        fr = [pack[m["key"]].astype(np.float64) for m in items]
        val_seqs_clean[sname] = fr
        st_fr = []
        for t, f in enumerate(fr):
            # Synthetic circular vertical shift (np.roll wraps bottom rows to top) + 1.5x noise
            shift = int(rng_st.integers(-10, 11)) if t > 0 else 0
            f_sh = np.roll(f, shift, axis=0)
            d2x = f[:, 2:] - 2.0 * f[:, 1:-1] + f[:, :-2]
            sig_n = 1.4826 * float(np.median(np.abs(d2x))) / np.sqrt(6.0)
            st_fr.append(f_sh + rng_st.normal(0.0, 1.5 * sig_n, f.shape))
        val_seqs_stress[sname] = st_fr

    killtest_corrs: dict[str, Any] = {}
    print("  [2a] Gap-error Spearman rank correlation on Val sequences (pass: >=0.50 and >=prev_true on both):", flush=True)
    for sname, frames in val_seqs_clean.items():
        H = frames[0].shape[0]
        c_d2, c_d1, c_gx, c_phys, c_prev = [], [], [], [], []
        for t in range(1, len(frames)):
            gt, prev = frames[t], frames[t - 1]
            yt, vd2, vd1, vgx, vpr = [], [], [], [], []
            for r in range(7, H - 1, 2):
                yt.append(np.sqrt(np.mean((0.5 * (gt[r - 1] + gt[r + 1]) - gt[r]) ** 2)))
                f0, f1, f2 = gt[r - 5], gt[r - 3], gt[r - 1]
                f0s, f1s, f2s = gaussian_filter1d(f0, 1.0), gaussian_filter1d(f1, 1.0), gaussian_filter1d(f2, 1.0)
                vd2.append(np.sqrt(np.mean((f2s - 2.0 * f1s + f0s) ** 2)))
                vd1.append(np.sqrt(np.mean((f2s - f1s) ** 2)))
                vgx.append(np.sqrt(np.mean(((f2s[2:] - f2s[:-2]) * 0.5) ** 2)))
                vpr.append(np.sqrt(np.mean((0.5 * (prev[r - 1] + prev[r + 1]) - prev[r]) ** 2)))
            yt = np.asarray(yt); vd2 = np.asarray(vd2); vd1 = np.asarray(vd1); vgx = np.asarray(vgx); vpr = np.asarray(vpr)
            vph = 0.50 * (vgx / (vgx.mean() + 1e-12)) + 0.25 * (vd1 / (vd1.mean() + 1e-12)) + 0.25 * (vd2 / (vd2.mean() + 1e-12))
            c_d2.append(float(spearmanr(yt, vd2).statistic))
            c_d1.append(float(spearmanr(yt, vd1).statistic))
            c_gx.append(float(spearmanr(yt, vgx).statistic))
            c_phys.append(float(spearmanr(yt, vph).statistic))
            c_prev.append(float(spearmanr(yt, vpr).statistic))
        killtest_corrs[sname] = {
            "inframe_d2y": float(np.mean(c_d2)),
            "inframe_d1y": float(np.mean(c_d1)),
            "inframe_gx_sm1": float(np.mean(c_gx)),
            "inframe_phys": float(np.mean(c_phys)),
            "prev_true_gap": float(np.mean(c_prev)),
            "passed": bool(np.mean(c_phys) >= 0.50 and np.mean(c_phys) >= np.mean(c_prev)),
        }
        r_d = killtest_corrs[sname]
        print(
            f"    {sname:16s}: inframe_phys={r_d['inframe_phys']:.4f} (gx={r_d['inframe_gx_sm1']:.4f}, "
            f"d1y={r_d['inframe_d1y']:.4f}, d2y={r_d['inframe_d2y']:.4f}) vs prev_true={r_d['prev_true_gap']:.4f} -> "
            f"{'PASS' if r_d['passed'] else 'FAIL'}",
            flush=True,
        )

    # 2b. Fit Puglisi-inspired Val static heuristic (4 non-uniform Val-profile candidates; 0 Test)
    bins = 200
    u_grid = np.linspace(0.0, 1.0, bins)
    seq_profs: dict[str, list[np.ndarray]] = {}
    for m_info in val_meta:
        img = pack[m_info["key"]].astype(np.float64)
        if img.ndim == 3:
            img = img.mean(axis=-1)
        H = img.shape[0]
        lo, hi = float(img.min()), float(img.max())
        img_n = (img - lo) / max(hi - lo, 1e-6)
        err = np.zeros(H, dtype=np.float64)
        err[1:-1] = np.sqrt(np.mean((0.5 * (img_n[:-2] + img_n[2:]) - img_n[1:-1]) ** 2, axis=1))
        err[0] = err[2]
        err[1] = err[2]
        err[-1] = err[-2]
        prof = np.interp(u_grid, np.linspace(0.0, 1.0, H), err)
        prof /= float(prof.mean()) + 1e-12
        seq_profs.setdefault(m_info["sequence"], []).append(prof)

    prof_all_val = np.mean([np.mean(v, axis=0) for v in seq_profs.values()], axis=0)
    prof_tl_val = np.mean([np.mean(seq_profs[s], axis=0) for s in val_seq_names], axis=0)

    print("  [2b] Fitting Puglisi-inspired Val static heuristic (4 non-uniform candidates, 0 Test):", flush=True)
    pug_candidates = [
        ("puglisi_allval_p0.85_f0.25", prof_all_val, 0.85, 0.25, 3.0),
        ("puglisi_allval_p1.20_f0.15", prof_all_val, 1.20, 0.15, 3.0),
        ("puglisi_tlval_p0.85_f0.25", prof_tl_val, 0.85, 0.25, 3.0),
        ("puglisi_tlval_p1.00_f0.20", prof_tl_val, 1.00, 0.20, 3.0),
    ]
    pug_results = []
    best_pug = None
    best_pug_score = -1e9
    for name, prof, pw, fl, sm in pug_candidates:
        cfg_p = {"source": name, "profile_u": [float(x) for x in prof], "power": pw, "floor_weight": fl, "smooth_sigma": sm}
        p50_list, p75_list = [], []
        for sname, frames in val_seqs_clean.items():
            H, W = frames[0].shape[:2]
            m50 = make_puglisi_static_mask((H, W), 0.50, cfg_p)
            m75 = make_puglisi_static_mask((H, W), 0.75, cfg_p)
            for t in range(1, len(frames)):
                gt = frames[t]
                r50, u50 = pconv_reconstruct(np.where(m50, 0.0, gt), m50, model, sigma_cal_factor=sf_notta, device=device, tta=False)
                r75, u75 = pconv_reconstruct(np.where(m75, 0.0, gt), m75, model, sigma_cal_factor=sf_notta, device=device, tta=False)
                p50_list.append(compute_metrics(gt, r50, m50, u50)["full_PSNR"])
                p75_list.append(compute_metrics(gt, r75, m75, u75)["full_PSNR"])
        m50_v, m75_v = float(np.mean(p50_list)), float(np.mean(p75_list))
        avg_v = 0.5 * (m50_v + m75_v)
        print(f"    {name:28s}: Val50={m50_v:.3f} dB | Val75={m75_v:.3f} dB | Mean={avg_v:.3f} dB", flush=True)
        pug_results.append({"name": name, "val_psnr_50": m50_v, "val_psnr_75": m75_v, "val_mean": avg_v})
        if avg_v > best_pug_score:
            best_pug_score = avg_v
            best_pug = cfg_p
    assert best_pug is not None
    print(f"    -> Selected Puglisi-inspired Val heuristic: {best_pug['source']} (Val mean={best_pug_score:.3f} dB)", flush=True)

    # 2c. Head-to-head Val check of hand-set Single-Sweep defaults (in-frame & hybrid) on Clean & Synthetic Circular-Shift Val
    inframe_params = {**DEFAULT_SINGLE_SWEEP_PARAMS, "beta_ff": 0.0, "gamma": 0.80, "w_excess": 0.0, "adapt_beta": False}
    hybrid_params = dict(DEFAULT_SINGLE_SWEEP_PARAMS)

    print("  [2c] Hand-Set Single-Sweep Val Check (Clean Val + Synthetic Circular-Shift/Noise Stress Val; 30 frames each, revisits=0):", flush=True)
    val_bench: dict[str, Any] = {}
    for reg_name, seqs in [("clean_val", val_seqs_clean), ("stress_val_drift_noise", val_seqs_stress)]:
        val_bench[reg_name] = {}
        for pct in (50, 75):
            sf = pct / 100.0
            strat_scores: dict[str, list[float]] = {
                "fixed_uniform": [],
                "staggered_uniform": [],
                "random_rows": [],
                "puglisi_static": [],
                "prev_frame_adaptive": [],
                "single_sweep_inframe": [],
                "single_sweep_hybrid": [],
            }
            for si, (sname, frames) in enumerate(seqs.items()):
                H, W = frames[0].shape[:2]
                rng_r = np.random.default_rng(7000 + pct * 10 + si)
                st_prev = {k: (None, None, None) for k in ("prev_frame_adaptive", "single_sweep_inframe", "single_sweep_hybrid")}
                for t, gt in enumerate(frames):
                    masks = {
                        "fixed_uniform": make_fixed_uniform_mask((H, W), sf),
                        "staggered_uniform": make_staggered_uniform_mask((H, W), sf, t),
                        "random_rows": make_random_rows_mask((H, W), sf, rng_r),
                        "puglisi_static": make_puglisi_static_mask((H, W), sf, best_pug),
                    }
                    pr, ppr, pu = st_prev["prev_frame_adaptive"]
                    masks["prev_frame_adaptive"] = (
                        masks["fixed_uniform"].copy()
                        if t == 0
                        else select_next_frame_skip_mask(pr, pu, ppr, skip_fraction=sf, params=adapt_params)
                    )
                    pr_i, ppr_i, pu_i = st_prev["single_sweep_inframe"]
                    out_i = run_single_sweep_scan(gt, sf, prev_rec=None, adaptive_params=adapt_params, sweep_params=inframe_params, n_audit=0)
                    assert out_i["revisits"] == 0
                    masks["single_sweep_inframe"] = out_i["mask_full"]

                    pr_h, ppr_h, pu_h = st_prev["single_sweep_hybrid"]
                    out_h = run_single_sweep_scan(
                        gt, sf,
                        prev_rec=pr_h if t > 0 else None,
                        prev_unc=pu_h if t > 0 else None,
                        prev_prev_rec=ppr_h if t > 0 else None,
                        adaptive_params=adapt_params,
                        sweep_params=hybrid_params,
                        n_audit=0,
                    )
                    assert out_h["revisits"] == 0
                    masks["single_sweep_hybrid"] = out_h["mask_full"]

                    for skey, mk in masks.items():
                        rec, unc = pconv_reconstruct(np.where(mk, 0.0, gt), mk, model, sigma_cal_factor=sf_notta, device=device, tta=False)
                        if t >= 1:
                            strat_scores[skey].append(compute_metrics(gt, rec, mk, unc)["full_PSNR"])
                        if skey in st_prev:
                            old_pr, _, _ = st_prev[skey]
                            st_prev[skey] = (rec.astype(np.float64), old_pr, unc.astype(np.float64))
            means = {k: float(np.mean(v)) for k, v in strat_scores.items()}
            val_bench[reg_name][f"skip_{pct}"] = means
            print(
                f"    {reg_name:22s} skip={pct}% | fix={means['fixed_uniform']:.2f} | stg={means['staggered_uniform']:.2f} | "
                f"pug={means['puglisi_static']:.2f} | prev={means['prev_frame_adaptive']:.2f} | "
                f"inframe={means['single_sweep_inframe']:.2f} | hybrid={means['single_sweep_hybrid']:.2f} dB",
                flush=True,
            )

    return {
        "gap_rank_killtest": killtest_corrs,
        "puglisi_candidates": pug_results,
        "puglisi_static": best_pug,
        "single_sweep_inframe": inframe_params,
        "single_sweep_hybrid": hybrid_params,
        "val_benchmark": val_bench,
    }


def run_part3_audit_killtest(
    pack,
    val_meta: list[dict],
    model,
    sf_notta: float,
    conformal_cal: dict[str, Any],
    adapt_params: dict[str, float],
    hybrid_params: dict[str, Any],
    device: str,
) -> dict[str, Any]:
    """Part 3: Idea 3 Val kill-test (500 redraws of n_audit=10 on Clean & Doubled-Noise Val)."""
    print("\n=== [Part 3/3] Idea 3 Val Kill-Test: Self-Certifying Audit Lines (n_audit=10, 500 redraws, 0 Test) ===", flush=True)
    fusion_cfg = conformal_cal["fusion"]
    lam_val_50 = float(conformal_cal["lambda_image_by_pattern"]["random_rows_50"])
    val_seq_names = ["seq_2020_06_16_17", "seq_2020_06_05"]
    n_audit = 10
    rng_noise = np.random.default_rng(2026)

    audit_diag: dict[str, Any] = {}
    for reg, add_noise in [("clean_val", False), ("doubled_noise_val", True)]:
        audit_diag[reg] = {}
        for sname in val_seq_names:
            items = sorted([m for m in val_meta if m["sequence"] == sname], key=lambda x: x["filename"])[:16]
            frames = [pack[m["key"]].astype(np.float64) for m in items]
            if add_noise:
                nf = []
                for f in frames:
                    d2x = f[:, 2:] - 2.0 * f[:, 1:-1] + f[:, :-2]
                    sig_n = 1.4826 * float(np.median(np.abs(d2x))) / np.sqrt(6.0)
                    nf.append(f + rng_noise.normal(0.0, np.sqrt(3.0) * sig_n, f.shape))
                frames = nf

            pr = ppr = pu = None
            line_covs, pix_covs, val_pix_covs, w_ratios = [], [], [], []
            rng_draw = np.random.default_rng(42)
            for t, gt in enumerate(frames):
                # Run single-sweep planned scan (90 planned lines on H=200 -> 110 skipped lines for 500 audit redraws)
                out = run_single_sweep_scan(
                    gt, 0.50,
                    prev_rec=pr if t > 0 else None,
                    prev_unc=pu if t > 0 else None,
                    prev_prev_rec=ppr if t > 0 else None,
                    adaptive_params=adapt_params,
                    sweep_params=hybrid_params,
                    n_audit=n_audit,
                    rng_audit=np.random.default_rng(9000 + t),
                )
                m_plan = out["mask_plan"]
                dmg = np.where(m_plan, 0.0, gt)
                rec_c, pc_s, rts_m, rts_s, eff_c, eff_m, gated = pconv_gated_forward_2d(
                    model, dmg, m_plan, device=device, sigma_cal_factor=1.0, tta=False, gate_outliers=True
                )
                raw_u = fuse_uncertainty_2d(
                    eff_c, eff_m, rec_c, pc_s, rts_m, rts_s,
                    fusion_cfg=fusion_cfg, pattern="random_rows_50",
                    orig_mask=m_plan, gated_rows=gated, orig_ch=dmg,
                )
                ppr = pr
                pr = rec_c.astype(np.float64)
                pu = (raw_u * (lam_val_50 / 1.645)).astype(np.float64)
                if t == 0:
                    continue

                skipped = np.flatnonzero(m_plan[:, 0])
                u_safe = np.maximum(raw_u, 1e-8)
                ratios = np.abs(gt[skipped] - rec_c[skipped]) / u_safe[skipped]
                s_lines = np.quantile(ratios, 0.90, axis=1)
                val_pix_covs.append(float(np.mean(ratios <= lam_val_50)))

                M = int(skipped.size)
                k_idx = int(np.ceil((n_audit + 1) * 0.90)) - 1
                l_c, p_c, w_r = [], [], []
                for _ in range(500):
                    a = rng_draw.choice(M, size=n_audit, replace=False)
                    oth = np.ones(M, dtype=bool)
                    oth[a] = False
                    lam_h = float(np.sort(s_lines[a])[k_idx])
                    l_c.append(float(np.mean(s_lines[oth] <= lam_h + 1e-12)))
                    p_c.append(float(np.mean(ratios[oth] <= lam_h + 1e-12)))
                    w_r.append(lam_h / lam_val_50)
                line_covs.append(float(np.mean(l_c)))
                pix_covs.append(float(np.mean(p_c)))
                w_ratios.append(float(np.mean(w_r)))

            entry = {
                "mean_line_cov_500redraws": float(np.mean(line_covs)),
                "mean_pix_cov_500redraws": float(np.mean(pix_covs)),
                "val_cal_pix_cov": float(np.mean(val_pix_covs)),
                "mean_width_ratio_vs_val": float(np.mean(w_ratios)),
                "pass_cov": bool(np.mean(line_covs) >= 0.90),
                "pass_width_le_1p3x": bool(np.mean(w_ratios) <= 1.30),
            }
            audit_diag[reg][sname] = entry
            print(
                f"  {reg:17s} | {sname:16s}: line_cov={entry['mean_line_cov_500redraws']:.4f} (>=0.90) | "
                f"pix_cov={entry['mean_pix_cov_500redraws']:.4f} (ValCal={entry['val_cal_pix_cov']:.4f}) | "
                f"width_ratio={entry['mean_width_ratio_vs_val']:.3f}x (<=1.30x: {'PASS' if entry['pass_width_le_1p3x'] else 'WARN'})",
                flush=True,
            )

    return {"n_audit": n_audit, "alpha": 0.10, "target_pix_cov": 0.90, "val_500redraw_killtest": audit_diag}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-val-npz", required=True, help="Path to train_val_pack.npz (strictly 0 test images)")
    ap.add_argument("--scar-py", default=None, help="Optional path to official starter_kit/scar.py")
    ap.add_argument("--device", default="mps", choices=["cpu", "mps", "cuda"])
    ap.add_argument("--out-json", default=str(THIS_DIR / "artifacts" / "single_sweep_params.json"))
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    art = THIS_DIR / "artifacts"
    ckpt = THIS_DIR / "weights" / "pconv_unet_unc_best.pt"
    conformal_cal = json.loads((art / "conformal_cal.json").read_text())
    adapt_params = json.loads((art / "adaptive_params.json").read_text())["best_params"]

    pack = np.load(args.train_val_npz)
    meta = json.loads(str(pack["meta_json"]))
    val_meta = meta["val"]
    assert "test" not in meta, "Data pack must NOT contain test split!"
    print(f"[fit_val_wave4] Loaded Val split strictly: {len(val_meta)} Val images, 0 Test images | device={args.device}", flush=True)

    scar_mod = _load_scar_module(Path(args.scar_py)) if args.scar_py else None
    part1 = run_part1_gate_sweep(pack, val_meta, scar_mod)

    model, ckpt_meta = load_pconv_checkpoint(str(ckpt), device=args.device)
    sf_notta = float(ckpt_meta["sigma_cal_factor_notta"])
    part2 = run_part2_val_killtest_and_puglisi(pack, val_meta, model, sf_notta, adapt_params, device=args.device)
    part3 = run_part3_audit_killtest(
        pack, val_meta, model, sf_notta, conformal_cal, adapt_params, part2["single_sweep_hybrid"], device=args.device
    )

    out_payload = {
        "test_images_seen": 0,
        "n_val_images": len(val_meta),
        "val_sequences": sorted(list({m["sequence"] for m in val_meta})),
        "gate_sweep_val": part1,
        "gap_rank_killtest": part2["gap_rank_killtest"],
        "puglisi_candidates": part2["puglisi_candidates"],
        "puglisi_static": part2["puglisi_static"],
        "single_sweep_inframe": part2["single_sweep_inframe"],
        "single_sweep_hybrid": part2["single_sweep_hybrid"],
        "val_benchmark": part2["val_benchmark"],
        "audit_config": part3,
        "elapsed_seconds": float(time.perf_counter() - t0),
    }
    out_path = Path(args.out_json)
    out_path.write_text(json.dumps(out_payload, indent=2))
    print(f"\n[fit_val_wave4] Saved frozen Val-only parameters -> {out_path.name} in {out_payload['elapsed_seconds']:.2f}s (0 Test images touched).", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
