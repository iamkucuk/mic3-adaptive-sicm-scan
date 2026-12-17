#!/usr/bin/env python3
"""
45-Frame Held-Out Test Evaluation for Wave 4 (Challenge 1.2, EPFL):
  - Single-Sweep Online Variable-Spacing SICM (Idea 4: pure in-frame & hybrid, ZERO revisits)
  - Optional Self-Certifying Random Audit Lines inside Single-Sweep (Idea 3: n_audit=10,
    no offline calibration set for lambda; raw uncertainty fusion weights remain Val-fitted)
  - Puglisi-inspired Val Static Heuristic (motivated by Puglisi et al. 2026, arXiv:2611.37548v1)
  - Head-to-head against fair fixed_uniform, staggered_uniform, random_rows, prev_frame_adaptive,
    and multi-pass CUTE-MRI reference at matched line budgets (50% & 75% skip).

Uses hand-set single-sweep controller defaults checked (not searched) on Val plus Val-fitted
Puglisi-inspired static heuristic, `artifacts/adaptive_params.json`, and `artifacts/conformal_cal.json`
(`test_images_seen = 0`), keeping `weights/pconv_unet_unc_best.pt` byte-identical to `745ceeb`.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from method import (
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
from metrics_utils import clustered_bootstrap_ci, compute_metrics, coverage_summary, paired_bootstrap_ci
from pconv_model import load_pconv_checkpoint


def _save_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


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


def run_heldout_single_sweep(
    adaptive_pack_path: Path,
    ckpt_path: Path,
    conformal_cal: dict[str, Any],
    adapt_params: dict[str, float],
    wave4_params: dict[str, Any],
    out_dir: Path,
    device: str = "mps",
) -> dict[str, Any]:
    t0 = time.perf_counter()
    model, ckpt_meta = load_pconv_checkpoint(str(ckpt_path), device=device)
    sf_notta = float(ckpt_meta["sigma_cal_factor_notta"])
    fusion_cfg = conformal_cal["fusion"]
    puglisi_cfg = wave4_params["puglisi_static"]
    inframe_cfg = wave4_params["single_sweep_inframe"]
    hybrid_cfg = wave4_params["single_sweep_hybrid"]
    n_audit = int(wave4_params["audit_config"]["n_audit"])

    pack = np.load(adaptive_pack_path)
    meta = json.loads(str(pack["meta_json"]))

    summary: dict[str, Any] = {
        "n_sequences": len(meta),
        "sequences": list(meta.keys()),
        "n_audit_lines": n_audit,
        "puglisi_source": puglisi_cfg["source"],
        "results": {},
    }

    for pct in (50, 75):
        skip_frac = pct / 100.0
        pat_name = "random_rows_50" if pct == 50 else "random_rows_75"
        lam_val = float(conformal_cal["lambda_image_by_pattern"][pat_name])
        print(f"\n====================================================================================", flush=True)
        print(f"  HELD-OUT SINGLE-SWEEP + AUDIT LINES + PUGLISI EVALUATION — SKIP {pct}% (45 frames)", flush=True)
        print(f"====================================================================================", flush=True)

        frame_rows: list[dict[str, Any]] = []
        for seq_idx, (seq_name, sinfo) in enumerate(meta.items()):
            frames = pack[seq_name].astype(np.float64)
            H, W = frames.shape[1], frames.shape[2]
            n_keep = max(2, H - int(round(H * skip_frac)))

            rng_rand = np.random.default_rng(7000 + pct * 10 + seq_idx)
            rng_aud = np.random.default_rng(8100 + pct * 10 + seq_idx)

            m_fixed = make_fixed_uniform_mask((H, W), skip_frac)
            m_pug = make_puglisi_static_mask((H, W), skip_frac, puglisi_cfg)

            prev_states: dict[str, tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]] = {
                "prev_frame_adaptive": (None, None, None),
                "single_sweep_inframe": (None, None, None),
                "single_sweep_hybrid": (None, None, None),
                "single_sweep_audit": (None, None, None),
            }

            for t in range(len(frames)):
                gt = frames[t]
                m_stagg = make_staggered_uniform_mask((H, W), skip_frac, frame_idx=t)
                m_rand = make_random_rows_mask((H, W), skip_frac, rng_rand)

                pr_a, ppr_a, pu_a = prev_states["prev_frame_adaptive"]
                m_adap = (
                    m_fixed.copy()
                    if t == 0
                    else select_next_frame_skip_mask(pr_a, pu_a, ppr_a, skip_fraction=skip_frac, params=adapt_params)
                )

                out_inf = run_single_sweep_scan(
                    gt, skip_fraction=skip_frac, prev_rec=None,
                    adaptive_params=adapt_params, sweep_params=inframe_cfg, n_audit=0,
                )
                assert out_inf["revisits"] == 0
                m_inf = out_inf["mask_full"]

                pr_h, ppr_h, pu_h = prev_states["single_sweep_hybrid"]
                out_hyb = run_single_sweep_scan(
                    gt, skip_fraction=skip_frac,
                    prev_rec=pr_h if t > 0 else None,
                    prev_unc=pu_h if t > 0 else None,
                    prev_prev_rec=ppr_h if t > 0 else None,
                    adaptive_params=adapt_params, sweep_params=hybrid_cfg, n_audit=0,
                )
                assert out_hyb["revisits"] == 0
                m_hyb = out_hyb["mask_full"]

                pr_au, ppr_au, pu_au = prev_states["single_sweep_audit"]
                out_aud = run_single_sweep_scan(
                    gt, skip_fraction=skip_frac,
                    prev_rec=pr_au if t > 0 else None,
                    prev_unc=pu_au if t > 0 else None,
                    prev_prev_rec=ppr_au if t > 0 else None,
                    adaptive_params=adapt_params, sweep_params=hybrid_cfg,
                    n_audit=n_audit, rng_audit=rng_aud,
                )
                assert out_aud["revisits"] == 0
                m_aud_plan = out_aud["mask_plan"]
                m_aud_full = out_aud["mask_full"]

                # Strict identical total scan-line budget verification across ALL 8 strategies
                for tag, mc in [
                    ("fixed_uniform", m_fixed),
                    ("staggered_uniform", m_stagg),
                    ("random_rows", m_rand),
                    ("puglisi_static", m_pug),
                    ("prev_frame_adaptive", m_adap),
                    ("single_sweep_inframe", m_inf),
                    ("single_sweep_hybrid", m_hyb),
                    ("single_sweep_audit_full", m_aud_full),
                ]:
                    if int((~mc).sum()) != n_keep * W:
                        raise RuntimeError(f"Budget mismatch for {tag} at {seq_name} t={t}: {(~mc).sum()} vs {n_keep * W}")

                # Reconstruct causal stateful methods first (including t=0 for state propagation)
                rec_a, unc_a = pconv_reconstruct(np.where(m_adap, 0.0, gt), m_adap, model, sigma_cal_factor=sf_notta, device=device, tta=False)
                prev_states["prev_frame_adaptive"] = (rec_a.astype(np.float64), pr_a, unc_a.astype(np.float64))

                rec_inf, unc_inf = pconv_reconstruct(np.where(m_inf, 0.0, gt), m_inf, model, sigma_cal_factor=sf_notta, device=device, tta=False)
                prev_states["single_sweep_inframe"] = (rec_inf.astype(np.float64), prev_states["single_sweep_inframe"][0], unc_inf.astype(np.float64))

                rec_hyb, unc_hyb = pconv_reconstruct(np.where(m_hyb, 0.0, gt), m_hyb, model, sigma_cal_factor=sf_notta, device=device, tta=False)
                prev_states["single_sweep_hybrid"] = (rec_hyb.astype(np.float64), pr_h, unc_hyb.astype(np.float64))

                # Audit-line single-sweep:
                # 1. Certified reconstruction from planned rows ONLY (audit rows strictly hidden!)
                dmg_plan = np.where(m_aud_plan, 0.0, gt)
                rec_cert, pc_s, rts_m, rts_s, eff_c, eff_m, gated = pconv_gated_forward_2d(
                    model, dmg_plan, m_aud_plan, device=device, sigma_cal_factor=1.0, tta=False, gate_outliers=True
                )
                raw_u_cert = fuse_uncertainty_2d(
                    eff_c, eff_m, rec_cert, pc_s, rts_m, rts_s,
                    fusion_cfg=fusion_cfg, pattern=pat_name,
                    orig_mask=m_aud_plan, gated_rows=gated, orig_ch=dmg_plan,
                )
                cert = certify_audit_lines_2d(
                    gt, rec_cert, raw_u_cert, m_aud_plan, out_aud["audit_rows"], alpha=0.10, target_pix_cov=0.90
                )
                std_cert = (raw_u_cert * (cert["lambda_cert"] / 1.645)).astype(np.float32)

                # Also compute offline Val-calibrated pixel coverage on the exact same unmeasured lines (S \ A)
                unmeas_rows = np.flatnonzero(m_aud_full[:, 0])
                u_safe = np.maximum(raw_u_cert, 1e-8)
                unmeas_ratios = np.abs(gt[unmeas_rows] - rec_cert[unmeas_rows]) / u_safe[unmeas_rows]
                val_cal_unmeas_pix_cov = float(np.mean(unmeas_ratios <= lam_val))

                # 2. Best full-budget reconstruction incorporating ALL n_keep = n_plan + n_audit measured rows
                rec_aud_best, unc_aud_best = pconv_reconstruct(
                    np.where(m_aud_full, 0.0, gt), m_aud_full, model, sigma_cal_factor=sf_notta, device=device, tta=False
                )
                prev_states["single_sweep_audit"] = (rec_aud_best.astype(np.float64), pr_au, unc_aud_best.astype(np.float64))

                if t == 0:
                    continue  # Exclude t=0 from causal scoring (matches eval_suite.py protocol)

                row: dict[str, Any] = {
                    "sequence": seq_name,
                    "frame_idx": t,
                    "filename": sinfo["filenames"][t],
                    "skip_pct": pct,
                    "n_keep": n_keep,
                    "n_plan_audit": out_aud["n_plan"],
                    "n_audit": out_aud["n_audit"],
                    "revisits_inframe": out_inf["revisits"],
                    "revisits_hybrid": out_hyb["revisits"],
                    "revisits_audit": out_aud["revisits"],
                    "max_step_hybrid": out_hyb["max_step_used"],
                    "max_step_audit": out_aud["max_step_used"],
                }

                # Static & baseline reconstructions
                for bname, bm in [
                    ("fixed_uniform", m_fixed),
                    ("staggered_uniform", m_stagg),
                    ("random_rows", m_rand),
                    ("puglisi_static", m_pug),
                ]:
                    rb, ub = pconv_reconstruct(np.where(bm, 0.0, gt), bm, model, sigma_cal_factor=sf_notta, device=device, tta=False)
                    mb = compute_metrics(gt, rb, bm, ub)
                    row[f"{bname}_full_PSNR"] = mb["full_PSNR"]
                    row[f"{bname}_full_SSIM"] = mb["full_SSIM"]
                    row[f"{bname}_full_MSE"] = mb["full_MSE"]

                for sname_k, rec_k, m_k, unc_k in [
                    ("prev_frame_adaptive", rec_a, m_adap, unc_a),
                    ("single_sweep_inframe", rec_inf, m_inf, unc_inf),
                    ("single_sweep_hybrid", rec_hyb, m_hyb, unc_hyb),
                    ("single_sweep_audit_best", rec_aud_best, m_aud_full, unc_aud_best),
                    ("single_sweep_audit_cert", rec_cert, m_aud_plan, std_cert),
                ]:
                    mk = compute_metrics(gt, rec_k, m_k, unc_k)
                    row[f"{sname_k}_full_PSNR"] = mk["full_PSNR"]
                    row[f"{sname_k}_full_SSIM"] = mk["full_SSIM"]
                    row[f"{sname_k}_full_MSE"] = mk["full_MSE"]

                row["audit_certified"] = int(cert["certified"])
                row["audit_lambda_cert"] = float(cert["lambda_cert"])
                row["audit_width_ratio_vs_val"] = float(cert["lambda_cert"] / lam_val)
                row["audit_emp_line_cov"] = float(cert["audit_emp_line_cov"])
                row["audit_emp_pix_cov"] = float(cert["audit_emp_pix_cov"])
                row["audit_unmeas_true_line_cov"] = float(cert["unmeas_true_line_cov"])
                row["audit_unmeas_true_pix_cov"] = float(cert["unmeas_true_pix_cov"])
                row["audit_unmeas_val_cal_pix_cov"] = float(val_cal_unmeas_pix_cov)
                frame_rows.append(row)

        csv_path = out_dir / f"single_sweep_frames_skip{pct}.csv"
        _save_csv(csv_path, frame_rows)

        all_strats = [
            "fixed_uniform",
            "staggered_uniform",
            "random_rows",
            "puglisi_static",
            "prev_frame_adaptive",
            "single_sweep_inframe",
            "single_sweep_hybrid",
            "single_sweep_audit_best",
            "single_sweep_audit_cert",
        ]
        revisit_col_map = {
            "single_sweep_inframe": "revisits_inframe",
            "single_sweep_hybrid": "revisits_hybrid",
            "single_sweep_audit_best": "revisits_audit",
            "single_sweep_audit_cert": "revisits_audit",
        }
        agg: dict[str, Any] = {}
        for st in all_strats:
            rcol = revisit_col_map.get(st)
            agg[st] = {
                "full_PSNR": float(np.mean([r[f"{st}_full_PSNR"] for r in frame_rows])),
                "full_SSIM": float(np.mean([r[f"{st}_full_SSIM"] for r in frame_rows])),
                "full_MSE": float(np.mean([r[f"{st}_full_MSE"] for r in frame_rows])),
                "revisits": int(sum(int(r[rcol]) for r in frame_rows)) if rcol is not None else 0,
            }

        seq_cl = [r["sequence"] for r in frame_rows]
        paired_hybrid: dict[str, Any] = {}
        paired_audit: dict[str, Any] = {}
        paired_inframe: dict[str, Any] = {}
        baselines = ("fixed_uniform", "staggered_uniform", "random_rows", "puglisi_static", "prev_frame_adaptive")
        for target_name, dest in [
            ("single_sweep_hybrid", paired_hybrid),
            ("single_sweep_audit_best", paired_audit),
            ("single_sweep_inframe", paired_inframe),
        ]:
            for base in baselines:
                p_f = paired_bootstrap_ci(
                    [r[f"{target_name}_full_PSNR"] for r in frame_rows],
                    [r[f"{base}_full_PSNR"] for r in frame_rows],
                    higher_is_better=True,
                )
                p_s = clustered_bootstrap_ci(
                    [r[f"{target_name}_full_PSNR"] for r in frame_rows],
                    [r[f"{base}_full_PSNR"] for r in frame_rows],
                    seq_cl,
                    higher_is_better=True,
                )
                mse_red = (1.0 - agg[target_name]["full_MSE"] / agg[base]["full_MSE"]) * 100.0
                dest[base] = {
                    "full_PSNR": p_f,
                    "full_PSNR_range_3seqs": p_s,
                    "full_MSE_reduction_pct": float(mse_red),
                }

        # Audit self-certification summary (overall & per-sequence)
        audit_summary = {
            "n_frames": len(frame_rows),
            "n_certified": int(sum(r["audit_certified"] for r in frame_rows)),
            "total_revisits": int(sum(r["revisits_audit"] for r in frame_rows)),
            "mean_lambda_cert": float(np.mean([r["audit_lambda_cert"] for r in frame_rows])),
            "val_lambda_ref": lam_val,
            "mean_width_ratio_vs_val": float(np.mean([r["audit_width_ratio_vs_val"] for r in frame_rows])),
            "mean_audit_emp_pix_cov": float(np.mean([r["audit_emp_pix_cov"] for r in frame_rows])),
            "mean_unmeas_true_line_cov": float(np.mean([r["audit_unmeas_true_line_cov"] for r in frame_rows])),
            "mean_unmeas_true_pix_cov": float(np.mean([r["audit_unmeas_true_pix_cov"] for r in frame_rows])),
            "n_frames_true_pix_cov_ge_90": int(sum(r["audit_unmeas_true_pix_cov"] >= 0.90 for r in frame_rows)),
            "mean_val_cal_unmeas_pix_cov": float(np.mean([r["audit_unmeas_val_cal_pix_cov"] for r in frame_rows])),
            "n_frames_val_cal_pix_cov_ge_90": int(sum(r["audit_unmeas_val_cal_pix_cov"] >= 0.90 for r in frame_rows)),
            "true_pix_cov_dist": coverage_summary([r["audit_unmeas_true_pix_cov"] for r in frame_rows]),
        }

        by_seq: dict[str, Any] = {}
        for sname in meta.keys():
            sr = [r for r in frame_rows if r["sequence"] == sname]
            by_seq[sname] = {
                "n_frames": len(sr),
                "revisits": int(sum(int(r["revisits_inframe"]) + int(r["revisits_hybrid"]) + int(r["revisits_audit"]) for r in sr)),
                "strategies": {
                    st: {
                        "full_PSNR": float(np.mean([r[f"{st}_full_PSNR"] for r in sr])),
                        "full_MSE": float(np.mean([r[f"{st}_full_MSE"] for r in sr])),
                    }
                    for st in all_strats
                },
                "hybrid_vs_puglisi_dPSNR": float(np.mean([r["single_sweep_hybrid_full_PSNR"] - r["puglisi_static_full_PSNR"] for r in sr])),
                "hybrid_vs_puglisi_wins": int(sum(r["single_sweep_hybrid_full_PSNR"] > r["puglisi_static_full_PSNR"] for r in sr)),
                "hybrid_vs_prev_dPSNR": float(np.mean([r["single_sweep_hybrid_full_PSNR"] - r["prev_frame_adaptive_full_PSNR"] for r in sr])),
                "hybrid_vs_prev_wins": int(sum(r["single_sweep_hybrid_full_PSNR"] > r["prev_frame_adaptive_full_PSNR"] for r in sr)),
                "hybrid_vs_fixed_dPSNR": float(np.mean([r["single_sweep_hybrid_full_PSNR"] - r["fixed_uniform_full_PSNR"] for r in sr])),
                "hybrid_vs_fixed_wins": int(sum(r["single_sweep_hybrid_full_PSNR"] > r["fixed_uniform_full_PSNR"] for r in sr)),
                "audit_summary": {
                    "mean_lambda_cert": float(np.mean([r["audit_lambda_cert"] for r in sr])),
                    "mean_width_ratio_vs_val": float(np.mean([r["audit_width_ratio_vs_val"] for r in sr])),
                    "mean_audit_emp_pix_cov": float(np.mean([r["audit_emp_pix_cov"] for r in sr])),
                    "mean_unmeas_true_line_cov": float(np.mean([r["audit_unmeas_true_line_cov"] for r in sr])),
                    "mean_unmeas_true_pix_cov": float(np.mean([r["audit_unmeas_true_pix_cov"] for r in sr])),
                    "n_true_pix_ge_90": int(sum(r["audit_unmeas_true_pix_cov"] >= 0.90 for r in sr)),
                    "mean_val_cal_pix_cov": float(np.mean([r["audit_unmeas_val_cal_pix_cov"] for r in sr])),
                    "n_val_cal_pix_ge_90": int(sum(r["audit_unmeas_val_cal_pix_cov"] >= 0.90 for r in sr)),
                },
            }

        # Print clean summary table
        print(f"\n  {'Strategy':25s} | {'Revisits':>8s} | {'Full PSNR':>9s} | {'Full SSIM':>9s} | {'Full MSE':>11s}", flush=True)
        print("  " + "-" * 74, flush=True)
        for st in all_strats:
            a = agg[st]
            print(f"  {st:25s} | {a['revisits']:8d} | {a['full_PSNR']:9.2f} | {a['full_SSIM']:9.4f} | {a['full_MSE']:11.1f}", flush=True)

        print("\n  Paired Single-Sweep Hybrid (0 revisits) vs Baselines (45 held-out frames):", flush=True)
        for base in baselines:
            ph = paired_hybrid[base]
            pf = ph["full_PSNR"]
            ps = ph["full_PSNR_range_3seqs"]
            print(
                f"    vs {base:20s}: dPSNR={pf['mean_diff']:+.2f} dB | frame CI [{pf['ci95_lo']:+.2f}, {pf['ci95_hi']:+.2f}] | "
                f"3-seq range [{ps['ci95_lo']:+.2f}, {ps['ci95_hi']:+.2f}] | wins={pf['wins']:2d}/{pf['n']} | MSE red={ph['full_MSE_reduction_pct']:+.1f}%",
                flush=True,
            )

        print("\n  Paired Single-Sweep + 10 Audit Lines (best, 0 revisits, exact budget) vs Baselines:", flush=True)
        for base in baselines:
            pa = paired_audit[base]
            pf = pa["full_PSNR"]
            ps = pa["full_PSNR_range_3seqs"]
            print(
                f"    vs {base:20s}: dPSNR={pf['mean_diff']:+.2f} dB | frame CI [{pf['ci95_lo']:+.2f}, {pf['ci95_hi']:+.2f}] | "
                f"3-seq range [{ps['ci95_lo']:+.2f}, {ps['ci95_hi']:+.2f}] | wins={pf['wins']:2d}/{pf['n']} | MSE red={pa['full_MSE_reduction_pct']:+.1f}%",
                flush=True,
            )

        print(
            f"\n  Self-Certifying Audit Lines (n_audit={n_audit}, no offline cal for lambda [Val-fitted fusion], revisits={audit_summary['total_revisits']}): "
            f"cert_computed={audit_summary['n_certified']}/{audit_summary['n_frames']} (covers rec_cert without audit rows) | "
            f"true unmeas line_cov={audit_summary['mean_unmeas_true_line_cov']:.3f} (target 0.909) | "
            f"true unmeas pix_cov={audit_summary['mean_unmeas_true_pix_cov']:.3f} (>=.90: {audit_summary['n_frames_true_pix_cov_ge_90']}/45, emp={audit_summary['mean_audit_emp_pix_cov']:.3f}) | "
            f"offline Val-cal pix_cov={audit_summary['mean_val_cal_unmeas_pix_cov']:.3f} (>=.90: {audit_summary['n_frames_val_cal_pix_cov_ge_90']}/45) | "
            f"width_ratio={audit_summary['mean_width_ratio_vs_val']:.2f}x",
            flush=True,
        )

        print("\n  Per-Sequence Breakdown (15 causal frames each):", flush=True)
        for sname, sd in by_seq.items():
            st_s = sd["strategies"]
            au_s = sd["audit_summary"]
            print(
                f"    {sname:16s}: fix={st_s['fixed_uniform']['full_PSNR']:.2f} | pug={st_s['puglisi_static']['full_PSNR']:.2f} | "
                f"prev={st_s['prev_frame_adaptive']['full_PSNR']:.2f} | inf={st_s['single_sweep_inframe']['full_PSNR']:.2f} | "
                f"hyb={st_s['single_sweep_hybrid']['full_PSNR']:.2f} | audBest={st_s['single_sweep_audit_best']['full_PSNR']:.2f} | "
                f"audCert={st_s['single_sweep_audit_cert']['full_PSNR']:.2f} | "
                f"empCov={au_s['mean_audit_emp_pix_cov']:.3f}/truePix={au_s['mean_unmeas_true_pix_cov']:.3f}({au_s['n_true_pix_ge_90']}/15)/trueLine={au_s['mean_unmeas_true_line_cov']:.3f}/valCal={au_s['mean_val_cal_pix_cov']:.3f}({au_s['n_val_cal_pix_ge_90']}/15)",
                flush=True,
            )

        summary["results"][f"skip_{pct}"] = {
            "n_frames": len(frame_rows),
            "total_revisits": int(sum(int(r["revisits_inframe"]) + int(r["revisits_hybrid"]) + int(r["revisits_audit"]) for r in frame_rows)),
            "strategies": agg,
            "paired_hybrid_vs_baselines": paired_hybrid,
            "paired_audit_best_vs_baselines": paired_audit,
            "paired_inframe_vs_baselines": paired_inframe,
            "audit_certification": audit_summary,
            "by_sequence": by_seq,
        }

    # Attach CUTE-MRI multi-pass reference from committed CSV for side-by-side physics comparison
    cute_csv = out_dir / "cute_mri_frames.csv"
    if cute_csv.exists():
        crows = _load_csv_floats(cute_csv)
        summary["cute_mri_multipass_reference"] = {
            "mean_skip_frac": float(np.mean([r["skip_frac"] for r in crows])),
            "mean_revisit_passes": float(np.mean([r["steps"] for r in crows])),
            "max_revisit_passes": int(max(r["steps"] for r in crows)),
            "full_PSNR": float(np.mean([r["cute_mri_full_PSNR"] for r in crows])),
            "full_SSIM": float(np.mean([r["cute_mri_full_SSIM"] for r in crows])),
            "full_MSE": float(np.mean([r["cute_mri_full_MSE"] for r in crows])),
            "cov90_mean": float(np.mean([r["cute_mri_coverage_90"] for r in crows])),
            "n_ge_90": int(sum(r["cute_mri_coverage_90"] >= 0.90 for r in crows)),
            "frozen_frame_assumption": True,
        }

    summary["elapsed_seconds"] = float(time.perf_counter() - t0)
    (out_dir / "single_sweep_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[eval_single_sweep_heldout] Finished frozen 45-frame evaluation in {summary['elapsed_seconds']:.2f}s.", flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="mps", choices=["cpu", "mps", "cuda"])
    args = ap.parse_args(argv)

    art = THIS_DIR / "artifacts"
    ckpt = THIS_DIR / "weights" / "pconv_unet_unc_best.pt"
    conformal_cal = json.loads((art / "conformal_cal.json").read_text())
    adapt_params = json.loads((art / "adaptive_params.json").read_text())["best_params"]
    wave4_params = json.loads((art / "single_sweep_params.json").read_text())
    assert int(wave4_params.get("test_images_seen", -1)) == 0, "Wave 4 params must have test_images_seen == 0!"

    run_heldout_single_sweep(
        adaptive_pack_path=art / "replay_adaptive_pack.npz",
        ckpt_path=ckpt,
        conformal_cal=conformal_cal,
        adapt_params=adapt_params,
        wave4_params=wave4_params,
        out_dir=art,
        device=args.device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
