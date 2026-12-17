#!/usr/bin/env python3
"""
Frozen Single-Pass Held-Out Evaluation for Challenge 1.2 Weight-Space Merging (WSM).

Zero-leakage protocol:
  1. All 4 specialists were trained strictly on the 380-image Train split (`test_images_seen = 0`).
  2. All WSM recipes (Uniform Soup, DARE-TIES, Layer-Wise CMA-ES) and their empirical conformal-style
     calibrations (`calibrate_masked.py` fusion weights + sequence-weighted quantiles + CUTE-MRI)
     are fitted STRICTLY on the 84-image Val split (`test_images_seen = 0`).
  3. After freezing all checkpoints and their Val-only calibration JSONs, this script runs ONE
     frozen evaluation pass on:
       - `n = 160` static held-out test cases (`artifacts/replay_test_pack.npz`)
       - `n = 45` held-out causal `CUTE-MRI` adaptive frames (`artifacts/replay_adaptive_pack.npz`)
     comparing `theta_0 (745ceeb)`, each of the 4 specialists, `Uniform Soup`, `DARE-TIES`,
     and `Layer-Wise CMA-ES` alongside `linear`, `biharmonic`, `biharmonic_cal`, and `kalman_rts`,
     with both image-clustered (`32` imgs) and sequence-clustered (`7` seqs) 95% bootstrap CIs.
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
import torch

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from eval_suite import run_cute_mri_heldout, save_csv, unpack_replay_test_cases
from kalman_rts import kalman_rts_reconstruct_2d
from method import (
    _is_identical_rgb,
    apply_conformal_calibration_2d,
    classify_mask_pattern,
    fuse_uncertainty_2d,
)
from metrics_utils import (
    clustered_bootstrap_ci,
    compute_metrics,
    coverage_summary,
    paired_bootstrap_ci,
)
from pconv_model import load_pconv_checkpoint, pconv_reconstruct_2d


def _load_csv_floats(path: Path) -> list[dict]:
    rows = []
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            out = {}
            for k, v in r.items():
                try:
                    out[k] = float(v)
                except (ValueError, TypeError):
                    out[k] = v
            rows.append(out)
    return rows


def eval_checkpoint_on_test_160(
    cases: list[dict],
    rts_cache: list[tuple[np.ndarray, np.ndarray]],
    ckpt_path: Path,
    conformal_cal: dict[str, Any],
    device: str = "mps",
    use_tta: bool = True,
) -> list[dict]:
    """Run deterministic evaluation of one frozen checkpoint + Val-only conformal cal on all 160 test cases."""
    model, _ = load_pconv_checkpoint(str(ckpt_path), device=device)
    model.eval()
    rows = []
    for c, rts_pair in zip(cases, rts_cache):
        dmg = c["damaged"].astype(np.float64)
        mask = c["mask"]
        gt = c["gt"]
        is_rgb = _is_identical_rgb(dmg)
        ch0 = dmg[..., 0] if is_rgb else (dmg.mean(axis=-1) if dmg.ndim == 3 else dmg)

        rec2d, pc_std_raw = pconv_reconstruct_2d(
            model, ch0, mask, device=device, sigma_cal_factor=1.0, tta=use_tta, rts_out=rts_pair
        )
        pat = classify_mask_pattern(mask)
        raw_u = fuse_uncertainty_2d(
            ch0, mask, rec2d, pc_std_raw, rts_pair[0], rts_pair[1],
            fusion_cfg=conformal_cal.get("fusion"), pattern=pat,
        )
        std2d = apply_conformal_calibration_2d(raw_u, mask, conformal_cal, mode="image_conformal", pattern=pat)
        rec_out = np.repeat(rec2d[..., None], 3, axis=-1).astype(np.float32) if is_rgb else rec2d.astype(np.float32)
        met = compute_metrics(gt, rec_out, mask, std2d.astype(np.float32))
        ch_gt = gt.mean(axis=-1) if gt.ndim == 3 else gt
        dr = float(np.max(ch_gt) - np.min(ch_gt)) or 1.0
        rel_w = float(np.mean(1.645 * std2d[mask]) / dr)
        rows.append({
            "image": c["id"],
            "filename": c["filename"],
            "sequence": c["sequence"],
            "subgroup": c["subgroup"],
            "label": c["label"],
            "rel_width_90": rel_w,
            **met,
        })
    return rows


def summarize_rows(rows: list[dict]) -> dict[str, Any]:
    cs = coverage_summary([r["coverage_90"] for r in rows])
    return {
        "MissPSNR": float(np.mean([r["PSNR"] for r in rows])),
        "FullPSNR": float(np.mean([r["full_PSNR"] for r in rows])),
        "SSIM": float(np.mean([r["SSIM"] for r in rows])),
        "SpecErr": float(np.mean([r["spectrum_error"] for r in rows])),
        "u_r": float(np.mean([r["uncertainty_vs_error_Pearson"] for r in rows])),
        "rel_width_90": float(np.mean([r.get("rel_width_90", float("nan")) for r in rows])),
        "cov90_mean": cs["mean"],
        "cov90_n_ge_90": cs["n_ge_90"],
        "cov90_n": cs["n"],
        "cov90_p05": cs["p05"],
        "cov90_min": cs["min"],
        "cov90_max": cs["max"],
        "cov90_dist": cs,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--artifacts-dir", default="spikes/1.2-epfl-inpainting/artifacts")
    ap.add_argument("--base-ckpt", default="spikes/1.2-epfl-inpainting/weights/pconv_unet_unc_best.pt")
    ap.add_argument("--spec-dir", default="tmp/wsm_specialists")
    ap.add_argument("--merged-dir", default="tmp/wsm_merged")
    ap.add_argument("--cal-dir", default="tmp/wsm_cals")
    ap.add_argument("--recipe-json", default="spikes/1.2-epfl-inpainting/artifacts/wsm_merge_recipe.json")
    ap.add_argument("--out-json", default="spikes/1.2-epfl-inpainting/artifacts/wsm_eval_summary.json")
    ap.add_argument("--device", default="mps", choices=["mps", "cpu", "cuda"])
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    art = Path(args.artifacts_dir)
    spec_dir = Path(args.spec_dir)
    merged_dir = Path(args.merged_dir)
    cal_dir = Path(args.cal_dir)
    recipe = json.loads(Path(args.recipe_json).read_text())
    val_winner = recipe["val_selected_wsm_winner"]

    cases = unpack_replay_test_cases(art / "replay_test_pack.npz")
    print(f"[eval_wsm] Loaded {len(cases)} held-out test cases (32 unseen imgs x 5 masks). Precomputing Kalman-RTS...", flush=True)
    rts_cache = []
    for c in cases:
        dmg = c["damaged"].astype(np.float64)
        ch0 = dmg[..., 0] if _is_identical_rgb(dmg) else (dmg.mean(axis=-1) if dmg.ndim == 3 else dmg)
        rts_cache.append(kalman_rts_reconstruct_2d(ch0, c["mask"]))

    # Load exact committed baseline CSVs (linear, biharmonic, biharmonic_cal, kalman_rts)
    baselines: dict[str, list[dict]] = {}
    for bname in ("linear", "biharmonic", "biharmonic_cal", "kalman_rts"):
        baselines[bname] = _load_csv_floats(art / f"evaluation_{bname}.csv")

    # Models to evaluate in this single frozen pass
    theta0_cal = cal_dir / "conformal_theta_0.json"
    if not theta0_cal.exists():
        theta0_cal = art / "conformal_cal.json"
    model_specs = [
        ("theta_0", Path(args.base_ckpt), theta0_cal),
        ("ckpt_psnr", spec_dir / "ckpt_psnr.pt", cal_dir / "conformal_ckpt_psnr.json"),
        ("ckpt_spec", spec_dir / "ckpt_spec.pt", cal_dir / "conformal_ckpt_spec.json"),
        ("ckpt_unc", spec_dir / "ckpt_unc.pt", cal_dir / "conformal_ckpt_unc.json"),
        ("ckpt_heavy", spec_dir / "ckpt_heavy.pt", cal_dir / "conformal_ckpt_heavy.json"),
        ("uniform_soup", merged_dir / "uniform_soup.pt", cal_dir / "conformal_uniform_soup.json"),
        ("dare_ties", merged_dir / "dare_ties.pt", cal_dir / "conformal_dare_ties.json"),
        ("cma_es_layerwise", merged_dir / "cma_es_layerwise.pt", cal_dir / "conformal_cma_es_layerwise.json"),
    ]

    all_rows: dict[str, list[dict]] = dict(baselines)
    all_summaries: dict[str, dict[str, Any]] = {k: summarize_rows(v) for k, v in baselines.items()}

    for mname, ckpt_p, cal_p in model_specs:
        if not ckpt_p.exists():
            raise FileNotFoundError(f"Missing checkpoint for {mname}: {ckpt_p}")
        if not cal_p.exists():
            raise FileNotFoundError(f"Missing Val-only conformal cal for {mname}: {cal_p}")
        cal_obj = json.loads(cal_p.read_text())
        assert cal_obj.get("test_images_seen", -1) == 0, f"Leakage check failed in {cal_p}"
        t_m = time.perf_counter()
        rows = eval_checkpoint_on_test_160(cases, rts_cache, ckpt_p, cal_obj, device=args.device, use_tta=True)
        all_rows[mname] = rows
        all_summaries[mname] = summarize_rows(rows)
        s = all_summaries[mname]
        print(
            f"  [{mname:17s}] {time.perf_counter()-t_m:5.1f}s | MissPSNR={s['MissPSNR']:6.2f} | "
            f"FullPSNR={s['FullPSNR']:6.2f} | SSIM={s['SSIM']:.4f} | SpecErr={s['SpecErr']:.4f} | "
            f"u_r={s['u_r']:.4f} | cov90={s['cov90_mean']:.3f} ({s['cov90_n_ge_90']:3d}/160, p05={s['cov90_p05']:.3f})",
            flush=True,
        )

    # Print full formatted held-out n=160 table
    print("\n================ FROZEN HELD-OUT TEST TABLE (n = 160, 7 Unseen Sequences) ================")
    hdr = f"{'Method':18s} | {'MissPSNR':>8s} | {'FullPSNR':>8s} | {'SSIM':>6s} | {'SpecErr':>7s} | {'u_r':>6s} | {'cov90 (>=0.90, p05)':>22s}"
    print(hdr)
    print("-" * len(hdr))
    order = [
        "linear", "biharmonic", "biharmonic_cal", "kalman_rts",
        "theta_0", "ckpt_psnr", "ckpt_spec", "ckpt_unc", "ckpt_heavy",
        "uniform_soup", "dare_ties", "cma_es_layerwise",
    ]
    for name in order:
        s = all_summaries[name]
        tag = " *" if name == val_winner else ""
        print(
            f"{name+tag:18s} | {s['MissPSNR']:8.2f} | {s['FullPSNR']:8.2f} | {s['SSIM']:6.4f} | "
            f"{s['SpecErr']:7.4f} | {s['u_r']:6.4f} | {s['cov90_mean']:.3f} ({s['cov90_n_ge_90']:3d}/160, {s['cov90_p05']:.3f})"
        )

    # Paired image-clustered (32 imgs) and sequence-clustered (7 seqs) 95% CIs for EVERY WSM method & Val winner
    img_cl = [r["filename"] for r in all_rows["theta_0"]]
    seq_cl = [r["sequence"] for r in all_rows["theta_0"]]

    def _compute_paired_block(target_name: str) -> dict[str, Any]:
        t_rows = all_rows[target_name]
        out_p = {}
        for bname in ("theta_0", "linear", "biharmonic_cal", "kalman_rts", "uniform_soup"):
            if bname == target_name:
                continue
            b_rows = all_rows[bname]
            entry = {}
            for mkey, hib in [("PSNR", True), ("spectrum_error", False), ("uncertainty_vs_error_Pearson", True)]:
                va = [r[mkey] for r in t_rows]
                vb = [r[mkey] for r in b_rows]
                entry[mkey] = {
                    "per_case": paired_bootstrap_ci(va, vb, higher_is_better=hib),
                    "img_clustered": clustered_bootstrap_ci(va, vb, img_cl, higher_is_better=hib),
                    "seq_clustered": clustered_bootstrap_ci(va, vb, seq_cl, higher_is_better=hib),
                }
            out_p[bname] = entry
        return out_p

    paired_by_wsm = {w: _compute_paired_block(w) for w in ("uniform_soup", "dare_ties", "cma_es_layerwise")}

    print(f"\n--- PAIRED 95% CIs (n=160, 32-img & 7-seq clustered): Val-Selected Winner `{val_winner}` vs Baselines ---")
    for bname in ("theta_0", "linear", "biharmonic_cal", "kalman_rts"):
        pb = paired_by_wsm[val_winner][bname]
        p_psnr = pb["PSNR"]
        p_spec = pb["spectrum_error"]
        p_ur = pb["uncertainty_vs_error_Pearson"]
        print(
            f"  vs {bname:14s} | dPSNR={p_psnr['seq_clustered']['mean_diff']:+.3f} dB "
            f"img[{p_psnr['img_clustered']['ci95_lo']:+.3f},{p_psnr['img_clustered']['ci95_hi']:+.3f}] "
            f"seq[{p_psnr['seq_clustered']['ci95_lo']:+.3f},{p_psnr['seq_clustered']['ci95_hi']:+.3f}] ({p_psnr['seq_clustered']['wins']}/160) | "
            f"dSpec={p_spec['seq_clustered']['mean_diff']:+.4f} seq[{p_spec['seq_clustered']['ci95_lo']:+.4f},{p_spec['seq_clustered']['ci95_hi']:+.4f}] | "
            f"du_r={p_ur['seq_clustered']['mean_diff']:+.4f} seq[{p_ur['seq_clustered']['ci95_lo']:+.4f},{p_ur['seq_clustered']['ci95_hi']:+.4f}]"
        )

    # Also print paired CIs for cma_es_layerwise if val_winner != cma_es_layerwise
    if val_winner != "cma_es_layerwise":
        print("\n--- PAIRED 95% CIs (n=160, 32-img & 7-seq clustered): `cma_es_layerwise` vs Baselines ---")
        for bname in ("theta_0", "linear", "biharmonic_cal", "kalman_rts", "uniform_soup"):
            pb = paired_by_wsm["cma_es_layerwise"][bname]
            p_psnr = pb["PSNR"]
            p_spec = pb["spectrum_error"]
            p_ur = pb["uncertainty_vs_error_Pearson"]
            print(
                f"  vs {bname:14s} | dPSNR={p_psnr['seq_clustered']['mean_diff']:+.3f} dB "
                f"img[{p_psnr['img_clustered']['ci95_lo']:+.3f},{p_psnr['img_clustered']['ci95_hi']:+.3f}] "
                f"seq[{p_psnr['seq_clustered']['ci95_lo']:+.3f},{p_psnr['seq_clustered']['ci95_hi']:+.3f}] ({p_psnr['seq_clustered']['wins']}/160) | "
                f"dSpec={p_spec['seq_clustered']['mean_diff']:+.4f} seq[{p_spec['seq_clustered']['ci95_lo']:+.4f},{p_spec['seq_clustered']['ci95_hi']:+.4f}] | "
                f"du_r={p_ur['seq_clustered']['mean_diff']:+.4f} seq[{p_ur['seq_clustered']['ci95_lo']:+.4f},{p_ur['seq_clustered']['ci95_hi']:+.4f}]"
            )

    # Per-pattern breakdown for theta_0 vs all 3 WSM methods
    recipes = ["undersampled_2x", "undersampled_4x", "random_rows_50", "random_rows_75", "line_gaps"]
    by_pattern = {}
    print("\n--- PER-PATTERN HELD-OUT COMPARISON (theta_0 vs Uniform Soup vs DARE-TIES vs Layer-Wise CMA-ES) ---")
    for r_name in recipes:
        by_pattern[r_name] = {}
        parts = []
        for mname in ("theta_0", "uniform_soup", "dare_ties", "cma_es_layerwise"):
            sub = [r for r in all_rows[mname] if r["label"] == r_name]
            sm = summarize_rows(sub)
            by_pattern[r_name][mname] = sm
            parts.append(f"{mname[:4]}:{sm['MissPSNR']:.2f}/{sm['SpecErr']:.4f}/{sm['u_r']:.4f}")
        print(f"  {r_name:16s} | " + " | ".join(parts))

    # Run held-out CUTE-MRI (45 frames) for theta_0 (fixed-point) and the Val-selected WSM winner
    adapt_params = json.loads((art / "adaptive_params.json").read_text())["best_params"]
    cute_results = {}
    cute_specs = [("theta_0", Path(args.base_ckpt), theta0_cal), (val_winner, merged_dir / f"{val_winner}.pt", cal_dir / f"conformal_{val_winner}.json")]
    if val_winner != "cma_es_layerwise":
        cute_specs.append(("cma_es_layerwise", merged_dir / "cma_es_layerwise.pt", cal_dir / "conformal_cma_es_layerwise.json"))
    for cname, ckpt_p, cal_p in cute_specs:
        cal_obj = json.loads(cal_p.read_text())
        tmp_cute_dir = Path("tmp/wsm_cute") / cname
        tmp_cute_dir.mkdir(parents=True, exist_ok=True)
        cute_results[cname] = run_cute_mri_heldout(
            art / "replay_adaptive_pack.npz",
            ckpt_p,
            cal_obj,
            adapt_params,
            tmp_cute_dir,
            device=args.device,
        )

    # Honest Keep/Kill evaluation (checks Pareto dominance + no cov90 regression)
    def _pareto_check(cand_name: str) -> dict[str, Any]:
        c = all_summaries[cand_name]
        t0_s = all_summaries["theta_0"]
        soup_s = all_summaries["uniform_soup"]
        beats_t0 = (
            c["MissPSNR"] >= t0_s["MissPSNR"] - 1e-4
            and c["SpecErr"] <= t0_s["SpecErr"] + 1e-6
            and c["u_r"] >= t0_s["u_r"] - 1e-6
            and (
                c["MissPSNR"] > t0_s["MissPSNR"] + 0.01
                or c["SpecErr"] < t0_s["SpecErr"] - 0.0005
                or c["u_r"] > t0_s["u_r"] + 0.0005
            )
        )
        cov_ok = (c["cov90_mean"] >= t0_s["cov90_mean"] - 0.015) and (c["cov90_n_ge_90"] >= t0_s["cov90_n_ge_90"] - 4)
        # Check Pareto non-dominance vs every specialist and vs uniform soup
        dominated_by = []
        for other in ("theta_0", "ckpt_psnr", "ckpt_spec", "ckpt_unc", "ckpt_heavy", "uniform_soup"):
            if other == cand_name:
                continue
            o = all_summaries[other]
            if (
                o["MissPSNR"] >= c["MissPSNR"] - 1e-6
                and o["SpecErr"] <= c["SpecErr"] + 1e-6
                and o["u_r"] >= c["u_r"] - 1e-6
                and (
                    o["MissPSNR"] > c["MissPSNR"] + 1e-4
                    or o["SpecErr"] < c["SpecErr"] - 1e-5
                    or o["u_r"] > c["u_r"] + 1e-5
                )
            ):
                dominated_by.append(other)
        return {
            "candidate": cand_name,
            "strictly_improves_over_theta0_all_3_axes": beats_t0,
            "cov90_no_regression": cov_ok,
            "dominated_by": dominated_by,
            "deltas_vs_theta0": {
                "dMissPSNR": c["MissPSNR"] - t0_s["MissPSNR"],
                "dFullPSNR": c["FullPSNR"] - t0_s["FullPSNR"],
                "dSpecErr": c["SpecErr"] - t0_s["SpecErr"],
                "du_r": c["u_r"] - t0_s["u_r"],
                "dcov90": c["cov90_mean"] - t0_s["cov90_mean"],
                "dn_ge_90": c["cov90_n_ge_90"] - t0_s["cov90_n_ge_90"],
            },
            "deltas_vs_uniform_soup": {
                "dMissPSNR": c["MissPSNR"] - soup_s["MissPSNR"],
                "dSpecErr": c["SpecErr"] - soup_s["SpecErr"],
                "du_r": c["u_r"] - soup_s["u_r"],
            },
        }

    keep_kill = {w: _pareto_check(w) for w in ("uniform_soup", "dare_ties", "cma_es_layerwise")}

    out_payload = {
        "val_selected_wsm_winner": val_winner,
        "overall_160": all_summaries,
        "by_pattern_160": by_pattern,
        "paired_cis_160": paired_by_wsm,
        "cute_mri_45": cute_results,
        "keep_kill_analysis": keep_kill,
        "wall_seconds": time.perf_counter() - t0,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_payload, indent=2))
    print(f"\n[eval_wsm] Saved frozen held-out WSM summary -> {out_p} in {out_payload['wall_seconds']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
