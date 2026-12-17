#!/usr/bin/env python3
"""
Full held-out evaluation suite for Challenge 1.2 (Fill the Gaps, EPFL):
  1. Static 4-method held-out test benchmark (160 cases = 32 test images x 5 mask families):
     - Linear (1D vertical) + naive EDT uncertainty
     - Official starter-kit `skimage` Biharmonic (naive EDT + self-supervised holdout calibration)
     - Physics-Informed Forward Kalman + Backward RTS Slow-Scan Smoother (analytical std)
     - Physics-Informed Probabilistic Partial-CNN (`PConvUNetUnc`, learned heteroscedastic std +
       Val scalar calibration + optional holdout calibration + MC-Dropout epistemic baseline)
  2. Validation-only hyperparameter tuning + held-out test evaluation of causal next-frame
     adaptive line skipping against 3 baselines: fixed uniform, staggered uniform, random rows.
  3. Synthetic periodic hexagonal STEM atomic-lattice sanity check (separated from real SICM).
  4. Saves compact per-image CSVs (< 1 MB total) and complete JSON summary with paired 95%
     bootstrap CIs, win counts, per-image cov90 histograms, and explicit "Where We Lose" audit.
"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from kalman_rts import kalman_rts_reconstruct
from method import (
    BRAGG_ROUTE_THRESHOLD,
    DEFAULT_ADAPTIVE_PARAMS,
    biharmonic_reconstruct,
    bragg_periodicity_score,
    linear_reconstruct,
    make_fixed_uniform_mask,
    make_random_rows_mask,
    make_staggered_uniform_mask,
    pconv_mc_dropout_reconstruct,
    pconv_reconstruct,
    routed_reconstruct,
    run_cute_mri_precision_stop,
    select_next_frame_skip_mask,
    stem_periodic_reconstruct_2d,
)
from metrics_utils import (
    clustered_bootstrap_ci,
    compute_metrics,
    compute_psnr_excl_top_rows,
    coverage_summary,
    paired_bootstrap_ci,
)
from pconv_model import load_pconv_checkpoint


def unpack_replay_test_cases(test_pack_path: Path) -> list[dict]:
    """Load the 160 strictly held-out test cases (32 images x 5 masks) from replay_test_pack.npz."""
    pack = np.load(test_pack_path)
    meta = json.loads(str(pack["meta_json"]))
    cases = []
    for item in meta["items"]:
        raw = pack[item["img_key"]]
        gt = np.repeat(raw[..., None], 3, axis=-1) if item["is_rgb3"] else raw
        H, W = gt.shape[:2]
        for recipe in meta["recipes"]:
            minfo = item["masks"][recipe]
            bits = np.unpackbits(pack[minfo["key"]])[: H * W]
            mask = bits.reshape((H, W)).astype(bool)
            dmg = np.where(mask[..., None] if gt.ndim == 3 else mask, 0, gt)
            cases.append({
                "id": f"{Path(item['filename']).stem}__{recipe}",
                "filename": item["filename"],
                "sequence": item["sequence"],
                "subgroup": item["subgroup"],
                "label": recipe,
                "seed": minfo["seed"],
                "gt": gt,
                "damaged": dmg,
                "mask": mask,
            })
    return cases


def _eval_biharmonic_worker(args: tuple) -> dict:
    c, calibrate, conformal_cal = args
    rec, unc = biharmonic_reconstruct(c["damaged"], c["mask"], calibrate=calibrate, conformal_cal=conformal_cal)
    met = compute_metrics(c["gt"], rec, c["mask"], unc)
    met["PSNR_excl_top4"] = compute_psnr_excl_top_rows(c["gt"], rec, c["mask"], n_top=4)
    ch_gt = c["gt"].mean(axis=-1) if c["gt"].ndim == 3 else c["gt"]
    dr = float(np.max(ch_gt) - np.min(ch_gt)) or 1.0
    rel_w = float(np.mean(1.645 * unc[c["mask"]]) / dr)
    return {
        "image": c["id"],
        "filename": c["filename"],
        "sequence": c["sequence"],
        "subgroup": c["subgroup"],
        "label": c["label"],
        "rel_width_90": rel_w,
        **met,
    }
def save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            out = {}
            for k in keys:
                v = r.get(k, "")
                if isinstance(v, float):
                    out[k] = f"{v:.6g}" if np.isfinite(v) else str(v)
                else:
                    out[k] = v
            w.writerow(out)


def run_static_benchmark(
    cases: list[dict],
    ckpt_path: Path,
    out_dir: Path,
    conformal_cal: dict | None = None,
    device: str = "cpu",
    use_tta: bool = True,
    include_extras: bool = True,
    v1_ckpt_path: Path | None = None,
) -> dict:
    """Evaluate all static methods on the exact same 160 held-out test cases."""
    model, ckpt_meta = load_pconv_checkpoint(str(ckpt_path), device=device)
    sf = float(ckpt_meta["sigma_cal_factor_tta" if use_tta else "sigma_cal_factor_notta"])
    print(
        f"[eval_static] Loaded {ckpt_path.name} on {device} | tta={use_tta} | "
        f"val_sigma_cal={sf:.4f} | conformal_cal={conformal_cal is not None}",
        flush=True,
    )

    methods = [
        ("linear", lambda d, m: linear_reconstruct(d, m)),
        ("biharmonic", lambda d, m: biharmonic_reconstruct(d, m, calibrate=False)),
        ("kalman_rts", lambda d, m: kalman_rts_reconstruct(d, m)),
        (
            "pconv_unet_unc",
            lambda d, m: routed_reconstruct(
                d,
                m,
                model,
                sigma_cal_factor=sf,
                device=device,
                tta=use_tta,
                conformal_cal=conformal_cal,
                conformal_mode="image_conformal",
                return_route=False,
            ),
        ),
    ]
    if include_extras:
        methods.append(("biharmonic_cal", lambda d, m: biharmonic_reconstruct(d, m, calibrate=True, conformal_cal=conformal_cal)))
        if conformal_cal is not None:
            methods.append((
                "pconv_v2_marginal",
                lambda d, m: pconv_reconstruct(
                    d,
                    m,
                    model,
                    sigma_cal_factor=sf,
                    device=device,
                    tta=use_tta,
                    conformal_cal=conformal_cal,
                    conformal_mode="marginal",
                ),
            ))
        methods.extend([
            (
                "pconv_ss_cal",
                lambda d, m: pconv_reconstruct(
                    d, m, model, sigma_cal_factor=sf, device=device, tta=use_tta, self_supervised_cal=True
                ),
            ),
            ("pconv_mc_drop", lambda d, m: pconv_mc_dropout_reconstruct(d, m, model, n_samples=8, device=device, seed=42)),
        ])

    if v1_ckpt_path is not None and v1_ckpt_path.exists():
        v1_model, v1_meta = load_pconv_checkpoint(str(v1_ckpt_path), device=device)
        v1_sf = float(v1_meta["sigma_cal_factor_tta" if use_tta else "sigma_cal_factor_notta"])
        methods.append((
            "pconv_v1",
            lambda d, m, _m=v1_model, _sf=v1_sf: pconv_reconstruct(
                d, m, _m, sigma_cal_factor=_sf, device=device, tta=use_tta, gate_outliers=False
            ),
        ))

    per_method_rows: dict[str, list[dict]] = {}
    timings: dict[str, float] = {}
    mean_widths: dict[str, list[float]] = {}

    # Also verify Bragg-peakiness router false-routing rate across all 160 real SICM cases
    sicm_bragg_scores = []
    sicm_routed_to_stem = 0
    for c in cases:
        ch0 = c["damaged"].mean(axis=-1) if c["damaged"].ndim == 3 else c["damaged"]
        bs = bragg_periodicity_score(ch0.astype(np.float64), c["mask"])
        sicm_bragg_scores.append(bs)
        if bs > BRAGG_ROUTE_THRESHOLD:
            sicm_routed_to_stem += 1
    router_sicm_check = {
        "n_sicm_cases": len(cases),
        "threshold": float(BRAGG_ROUTE_THRESHOLD),
        "false_routed_to_stem": int(sicm_routed_to_stem),
        "false_route_rate": float(sicm_routed_to_stem / max(len(cases), 1)),
        "bragg_min": float(min(sicm_bragg_scores)),
        "bragg_median": float(np.median(sicm_bragg_scores)),
        "bragg_max": float(max(sicm_bragg_scores)),
    }
    print(
        f"  [bragg_router] SICM false-route check: {sicm_routed_to_stem}/{len(cases)} "
        f"({router_sicm_check['false_route_rate']*100:.2f}%, max Bragg={router_sicm_check['bragg_max']:.2f} < {BRAGG_ROUTE_THRESHOLD})",
        flush=True,
    )

    for mname, fn in methods:
        t0 = time.perf_counter()
        if mname in ("biharmonic", "biharmonic_cal"):
            n_w = max(1, min(6, os.cpu_count() or 1))
            cal_flag = mname == "biharmonic_cal"
            cal_arg = conformal_cal if cal_flag else None
            with ProcessPoolExecutor(max_workers=n_w, mp_context=mp.get_context("spawn")) as ex:
                rows = list(ex.map(_eval_biharmonic_worker, [(c, cal_flag, cal_arg) for c in cases], chunksize=8))
            widths = [r["rel_width_90"] for r in rows]
        else:
            rows = []
            widths = []
            for idx, c in enumerate(cases, 1):
                rec, unc = fn(c["damaged"], c["mask"])
                met = compute_metrics(c["gt"], rec, c["mask"], unc)
                met["PSNR_excl_top4"] = compute_psnr_excl_top_rows(c["gt"], rec, c["mask"], n_top=4)
                ch_gt = c["gt"].mean(axis=-1) if c["gt"].ndim == 3 else c["gt"]
                dr = float(np.max(ch_gt) - np.min(ch_gt)) or 1.0
                rel_w = float(np.mean(1.645 * unc[c["mask"]]) / dr)
                widths.append(rel_w)
                rows.append({
                    "image": c["id"],
                    "filename": c["filename"],
                    "sequence": c["sequence"],
                    "subgroup": c["subgroup"],
                    "label": c["label"],
                    "rel_width_90": rel_w,
                    **met,
                })
        dt = time.perf_counter() - t0
        timings[mname] = dt
        mean_widths[mname] = widths
        per_method_rows[mname] = rows
        save_csv(out_dir / f"evaluation_{mname}.csv", rows)
        cs = coverage_summary([r["coverage_90"] for r in rows])
        print(
            f"  [{mname:17s}] {len(rows)} imgs in {dt:5.2f}s ({dt/len(rows):.3f}s/img) | "
            f"PSNR={np.mean([r['PSNR'] for r in rows]):6.2f} (-r0..3={np.mean([r['PSNR_excl_top4'] for r in rows]):6.2f}, full={np.mean([r['full_PSNR'] for r in rows]):6.2f}) | "
            f"SSIM={np.mean([r['SSIM'] for r in rows]):.4f} | "
            f"spec={np.mean([r['spectrum_error'] for r in rows]):.4f} | "
            f"u_r={np.mean([r['uncertainty_vs_error_Pearson'] for r in rows]):.4f} | "
            f"cov90={cs['mean']:.3f} (>=0.90: {cs['n_ge_90']}/{cs['n']}, p05={cs['p05']:.3f})",
            flush=True,
        )

    # Aggregate summaries, paired + image-clustered + sequence-clustered bootstrap CIs, win counts, and per-pattern breakdowns
    recipes = sorted(set(c["label"] for c in cases))
    summary: dict[str, dict] = {
        "timings_sec": timings,
        "bragg_router_sicm_check": router_sicm_check,
        "overall": {},
        "by_pattern": {},
        "by_subgroup": {},
        "paired_vs_pconv": {},
        "where_we_lose": [],
    }

    metric_keys = [
        "MSE", "PSNR", "PSNR_excl_top4", "SSIM", "Pearson", "MAE", "NRMSE", "max_error",
        "gradient_Pearson", "distribution_distance", "spectrum_error",
        "uncertainty_vs_error_Pearson", "coverage_90", "full_PSNR", "full_SSIM", "full_MSE",
        "rel_width_90",
    ]

    for mname, rows in per_method_rows.items():
        agg = {k: float(np.mean([r[k] for r in rows])) for k in metric_keys}
        agg["cov90_dist"] = coverage_summary([r["coverage_90"] for r in rows])
        summary["overall"][mname] = agg

    # Paired per-case, image-clustered (32 imgs), and sequence-clustered (7 seqs) 95% CIs
    pconv_rows = per_method_rows["pconv_unet_unc"]
    img_clusters = [r["filename"] for r in pconv_rows]
    seq_clusters = [r["sequence"] for r in pconv_rows]

    for bname in ("linear", "biharmonic", "biharmonic_cal", "kalman_rts", "pconv_v1"):
        if bname not in per_method_rows:
            continue
        brows = per_method_rows[bname]
        summary["paired_vs_pconv"][bname] = {
            "PSNR": paired_bootstrap_ci([r["PSNR"] for r in pconv_rows], [r["PSNR"] for r in brows], higher_is_better=True),
            "PSNR_img_clustered": clustered_bootstrap_ci(
                [r["PSNR"] for r in pconv_rows], [r["PSNR"] for r in brows], img_clusters, higher_is_better=True
            ),
            "PSNR_seq_clustered": clustered_bootstrap_ci(
                [r["PSNR"] for r in pconv_rows], [r["PSNR"] for r in brows], seq_clusters, higher_is_better=True
            ),
            "SSIM": paired_bootstrap_ci([r["SSIM"] for r in pconv_rows], [r["SSIM"] for r in brows], higher_is_better=True),
            "MSE": paired_bootstrap_ci([r["MSE"] for r in pconv_rows], [r["MSE"] for r in brows], higher_is_better=False),
            "spectrum_error": paired_bootstrap_ci([r["spectrum_error"] for r in pconv_rows], [r["spectrum_error"] for r in brows], higher_is_better=False),
            "uncertainty_vs_error_Pearson": paired_bootstrap_ci(
                [r["uncertainty_vs_error_Pearson"] for r in pconv_rows],
                [r["uncertainty_vs_error_Pearson"] for r in brows],
                higher_is_better=True,
            ),
        }

    # Per-subgroup breakdown (4 subgroups x 40 cases)
    subgroups = sorted(set(c["subgroup"] for c in cases))
    for sg in subgroups:
        summary["by_subgroup"][sg] = {}
        for mname, rows in per_method_rows.items():
            sub = [r for r in rows if r["subgroup"] == sg]
            summary["by_subgroup"][sg][mname] = {k: float(np.mean([r[k] for r in sub])) for k in metric_keys}

    # Per-pattern breakdown + complete explicit "Where We Lose" audit (including biharmonic_cal & max_error!)
    higher_better = {
        "PSNR": True, "SSIM": True, "Pearson": True, "gradient_Pearson": True,
        "uncertainty_vs_error_Pearson": True, "MSE": False, "MAE": False,
        "max_error": False, "distribution_distance": False, "spectrum_error": False,
    }
    compare_baselines = [b for b in ("linear", "biharmonic", "biharmonic_cal", "kalman_rts") if b in per_method_rows]

    for rec_name in recipes:
        summary["by_pattern"][rec_name] = {}
        for mname, rows in per_method_rows.items():
            sub = [r for r in rows if r["label"] == rec_name]
            agg = {k: float(np.mean([r[k] for r in sub])) for k in metric_keys}
            agg["cov90_dist"] = coverage_summary([r["coverage_90"] for r in sub])
            summary["by_pattern"][rec_name][mname] = agg

        sub_p = [r for r in pconv_rows if r["label"] == rec_name]
        for bname in compare_baselines:
            sub_b = [r for r in per_method_rows[bname] if r["label"] == rec_name]
            summary["by_pattern"][rec_name][f"paired_psnr_vs_{bname}"] = paired_bootstrap_ci(
                [r["PSNR"] for r in sub_p], [r["PSNR"] for r in sub_b], higher_is_better=True
            )
            for mk, hib in higher_better.items():
                vp = float(np.mean([r[mk] for r in sub_p]))
                vb = float(np.mean([r[mk] for r in sub_b]))
                if (hib and vb > vp + 1e-12) or ((not hib) and vb < vp - 1e-12):
                    summary["where_we_lose"].append({
                        "scope": f"SICM {rec_name}",
                        "metric": mk,
                        "winner": bname,
                        "winner_val": vb,
                        "pconv_val": vp,
                        "delta": vp - vb,
                    })

    return summary


def tune_adaptive_on_val(
    train_val_npz: Path,
    split_manifest: Path,
    ckpt_path: Path,
    device: str = "cpu",
) -> dict:
    """Tune adaptive line-skipping selector weights STRICTLY on Val sequence `seq_2020_06_16_17`
    (never touches any held-out Test sequence)."""
    model, ckpt_meta = load_pconv_checkpoint(str(ckpt_path), device=device)
    sf = float(ckpt_meta["sigma_cal_factor_notta"])

    split_info = json.loads(split_manifest.read_text())
    val_fns = split_info["adaptive_val_sequence"]["seq_2020_06_16_17"]
    pack = np.load(train_val_npz)
    meta = json.loads(str(pack["meta_json"]))
    fn_to_key = {m["filename"]: m["key"] for m in meta["val"]}
    frames = [pack[fn_to_key[fn]].astype(np.float64) for fn in val_fns]

    candidates = [
        {"w_spatial": 0.50, "w_unc": 0.25, "w_motion": 0.25, "floor_weight": 0.20, "power": 0.85, "smooth_sigma": 1.5, "motion_sigma": 3.0},
        {"w_spatial": 0.45, "w_unc": 0.30, "w_motion": 0.25, "floor_weight": 0.25, "power": 0.85, "smooth_sigma": 2.0, "motion_sigma": 3.5},
        {"w_spatial": 0.35, "w_unc": 0.40, "w_motion": 0.25, "floor_weight": 0.25, "power": 0.80, "smooth_sigma": 2.0, "motion_sigma": 3.5},
        {"w_spatial": 0.40, "w_unc": 0.35, "w_motion": 0.25, "floor_weight": 0.30, "power": 0.75, "smooth_sigma": 2.0, "motion_sigma": 4.0},
        {"w_spatial": 0.30, "w_unc": 0.45, "w_motion": 0.25, "floor_weight": 0.20, "power": 0.90, "smooth_sigma": 1.5, "motion_sigma": 3.0},
        {"w_spatial": 0.55, "w_unc": 0.30, "w_motion": 0.15, "floor_weight": 0.25, "power": 0.85, "smooth_sigma": 2.0, "motion_sigma": 3.5},
    ]

    print(f"[tune_adaptive] Tuning {len(candidates)} candidate weight sets strictly on Val seq_2020_06_16_17 ({len(frames)} frames)...", flush=True)
    best_score = -1e9
    best_params = DEFAULT_ADAPTIVE_PARAMS
    results = []

    for ci, params in enumerate(candidates):
        psnrs_50, psnrs_75 = [], []
        for skip_frac, bucket in [(0.50, psnrs_50), (0.75, psnrs_75)]:
            prev_rec, prev_prev, prev_unc = None, None, None
            for t, gt in enumerate(frames):
                if t == 0:
                    amask = make_fixed_uniform_mask(gt.shape[:2], skip_frac)
                else:
                    amask = select_next_frame_skip_mask(prev_rec, prev_unc, prev_prev, skip_fraction=skip_frac, params=params)
                dmg = np.where(amask, 0.0, gt)
                rec, unc = pconv_reconstruct(dmg, amask, model, sigma_cal_factor=sf, device=device, tta=False)
                if t >= 1:
                    bucket.append(compute_metrics(gt, rec, amask, unc)["full_PSNR"])
                prev_prev = prev_rec
                prev_rec = rec.astype(np.float64)
                prev_unc = unc.astype(np.float64)
        score = 0.5 * (float(np.mean(psnrs_50)) + float(np.mean(psnrs_75)))
        results.append({"candidate": ci, "params": params, "val_psnr_50": float(np.mean(psnrs_50)), "val_psnr_75": float(np.mean(psnrs_75)), "val_mean": score})
        print(f"  cand {ci}: val_50={np.mean(psnrs_50):.3f} dB | val_75={np.mean(psnrs_75):.3f} dB | avg={score:.3f} dB", flush=True)
        if score > best_score:
            best_score = score
            best_params = params

    return {"tuned_on": "val seq_2020_06_16_17 (16 frames, 0 test frames)", "best_params": best_params, "best_val_avg_psnr": best_score, "all_candidates": results}


def run_adaptive_heldout(
    adaptive_pack_path: Path,
    ckpt_path: Path,
    adaptive_params: dict[str, float],
    out_dir: Path,
    device: str = "cpu",
    use_tta: bool = False,
    skip_fractions: tuple[float, ...] = (0.50, 0.75),
) -> dict:
    """Evaluate causal next-frame adaptive skipping on 3 strictly held-out Test sequences
    against 3 baselines: fixed_uniform, staggered_uniform, and random_rows (H5)."""
    model, ckpt_meta = load_pconv_checkpoint(str(ckpt_path), device=device)
    sf = float(ckpt_meta["sigma_cal_factor_tta" if use_tta else "sigma_cal_factor_notta"])
    pack = np.load(adaptive_pack_path)
    meta = json.loads(str(pack["meta_json"]))

    summary = {"params": adaptive_params, "sequences": list(meta.keys()), "results": {}}

    for skip_frac in skip_fractions:
        pct = int(round(skip_frac * 100))
        frame_rows = []
        print(f"\n[eval_adaptive] Held-out Test Sequences — Skip {pct}% (tta={use_tta}):", flush=True)

        for seq_idx, (seq_name, sinfo) in enumerate(meta.items()):
            frames = pack[seq_name].astype(np.float64)
            H, W = frames.shape[1], frames.shape[2]
            n_keep = max(2, H - int(round(H * skip_frac)))
            rng = np.random.default_rng(7000 + pct * 10 + seq_idx)

            prev_rec, prev_prev, prev_unc = None, None, None
            for t in range(len(frames)):
                gt = frames[t]
                m_fixed = make_fixed_uniform_mask((H, W), skip_frac)
                m_stagg = make_staggered_uniform_mask((H, W), skip_frac, frame_idx=t)
                m_rand = make_random_rows_mask((H, W), skip_frac, rng)
                if t == 0:
                    m_adap = m_fixed.copy()
                else:
                    m_adap = select_next_frame_skip_mask(
                        prev_rec, prev_unc, prev_prev, skip_fraction=skip_frac, params=adaptive_params
                    )

                # Strict identical scan-line budget verification across all 4 strategies
                for tag, m_chk in [("fixed", m_fixed), ("staggered", m_stagg), ("random", m_rand), ("adaptive", m_adap)]:
                    if int((~m_chk).sum()) != n_keep * W:
                        raise RuntimeError(f"Budget mismatch for {tag} at {seq_name} t={t}: {(~m_chk).sum()} vs {n_keep * W}")

                # Reconstruct with PConv-UNet-Unc
                rec_a, unc_a = pconv_reconstruct(np.where(m_adap, 0.0, gt), m_adap, model, sigma_cal_factor=sf, device=device, tta=use_tta)
                prev_prev = prev_rec
                prev_rec = rec_a.astype(np.float64)
                prev_unc = unc_a.astype(np.float64)

                if t == 0:
                    continue  # t=0 excluded from scoring (no prior frame for causal prediction)

                row_entry = {"sequence": seq_name, "frame_idx": t, "filename": sinfo["filenames"][t], "skip_pct": pct, "n_keep": n_keep}
                ma = compute_metrics(gt, rec_a, m_adap, unc_a)
                for k in ("full_PSNR", "full_SSIM", "full_MSE", "PSNR", "uncertainty_vs_error_Pearson", "coverage_90"):
                    row_entry[f"adaptive_{k}"] = ma[k]

                for bname, bm in [("fixed_uniform", m_fixed), ("staggered_uniform", m_stagg), ("random_rows", m_rand)]:
                    rb, ub = pconv_reconstruct(np.where(bm, 0.0, gt), bm, model, sigma_cal_factor=sf, device=device, tta=use_tta)
                    mb = compute_metrics(gt, rb, bm, ub)
                    for k in ("full_PSNR", "full_SSIM", "full_MSE", "PSNR", "uncertainty_vs_error_Pearson", "coverage_90"):
                        row_entry[f"{bname}_{k}"] = mb[k]

                frame_rows.append(row_entry)

        save_csv(out_dir / f"adaptive_frames_skip{pct}.csv", frame_rows)

        # Aggregate & paired bootstrap CIs across all 45 held-out frames
        strategies = ["fixed_uniform", "staggered_uniform", "random_rows", "adaptive"]
        agg = {}
        for st in strategies:
            agg[st] = {
                "full_PSNR": float(np.mean([r[f"{st}_full_PSNR"] for r in frame_rows])),
                "full_SSIM": float(np.mean([r[f"{st}_full_SSIM"] for r in frame_rows])),
                "full_MSE": float(np.mean([r[f"{st}_full_MSE"] for r in frame_rows])),
                "mask_PSNR": float(np.mean([r[f"{st}_PSNR"] for r in frame_rows])),
                "u_r": float(np.mean([r[f"{st}_uncertainty_vs_error_Pearson"] for r in frame_rows])),
                "cov90": float(np.mean([r[f"{st}_coverage_90"] for r in frame_rows])),
            }

        paired = {}
        seq_clusters_f = [r["sequence"] for r in frame_rows]
        for base in ("fixed_uniform", "staggered_uniform", "random_rows"):
            p_psnr = paired_bootstrap_ci(
                [r["adaptive_full_PSNR"] for r in frame_rows],
                [r[f"{base}_full_PSNR"] for r in frame_rows],
                higher_is_better=True,
            )
            p_psnr_seq = clustered_bootstrap_ci(
                [r["adaptive_full_PSNR"] for r in frame_rows],
                [r[f"{base}_full_PSNR"] for r in frame_rows],
                seq_clusters_f,
                higher_is_better=True,
            )
            p_mse = paired_bootstrap_ci(
                [r["adaptive_full_MSE"] for r in frame_rows],
                [r[f"{base}_full_MSE"] for r in frame_rows],
                higher_is_better=False,
            )
            mse_red = (1.0 - agg["adaptive"]["full_MSE"] / agg[base]["full_MSE"]) * 100.0
            paired[base] = {
                "full_PSNR": p_psnr,
                "full_PSNR_seq_clustered": p_psnr_seq,
                "full_MSE": p_mse,
                "full_MSE_reduction_pct": float(mse_red),
            }
            print(
                f"  Adaptive vs {base:17s} ({len(frame_rows)} frames, 3 seqs): "
                f"dPSNR={p_psnr['mean_diff']:+.2f} dB (frame CI [{p_psnr['ci95_lo']:+.2f}, {p_psnr['ci95_hi']:+.2f}], "
                f"range across 3 seqs [{p_psnr_seq['ci95_lo']:+.2f}, {p_psnr_seq['ci95_hi']:+.2f}], "
                f"wins {p_psnr['wins']}/{p_psnr['n']}) | MSE red={mse_red:+.1f}%",
                flush=True,
            )

        # Per-sequence breakdown (including per-sequence gain & wins vs fixed_uniform)
        by_seq = {}
        for seq_name in meta.keys():
            srows = [r for r in frame_rows if r["sequence"] == seq_name]
            seq_entry = {
                st: {
                    "full_PSNR": float(np.mean([r[f"{st}_full_PSNR"] for r in srows])),
                    "full_SSIM": float(np.mean([r[f"{st}_full_SSIM"] for r in srows])),
                    "full_MSE": float(np.mean([r[f"{st}_full_MSE"] for r in srows])),
                }
                for st in strategies
            }
            diffs_fix = [r["adaptive_full_PSNR"] - r["fixed_uniform_full_PSNR"] for r in srows]
            seq_entry["dPSNR_vs_fixed_uniform"] = float(np.mean(diffs_fix))
            seq_entry["wins_vs_fixed_uniform"] = int(sum(d > 1e-12 for d in diffs_fix))
            seq_entry["n_frames"] = len(srows)
            by_seq[seq_name] = seq_entry

        summary["results"][f"skip_{pct}"] = {
            "n_frames": len(frame_rows),
            "strategies": agg,
            "paired_adaptive_vs_baselines": paired,
            "by_sequence": by_seq,
        }

    return summary


def run_cute_mri_heldout(
    adaptive_pack_path: Path,
    ckpt_path: Path,
    conformal_cal: dict,
    adaptive_params: dict[str, float],
    out_dir: Path,
    device: str = "cpu",
) -> dict:
    """Evaluate Val-calibrated CUTE-MRI precision-stopping policy on the 3 held-out Test sequences
    (45 causal frames), compared against exact matched-budget fixed_uniform, staggered_uniform,
    and random_rows baselines with both per-frame and sequence-clustered 95% CIs."""
    model, ckpt_meta = load_pconv_checkpoint(str(ckpt_path), device=device)
    sf_notta = float(ckpt_meta["sigma_cal_factor_notta"])
    cute_cfg = conformal_cal["cute_mri"]
    lam_cute = float(cute_cfg["lambda_cute"])
    target_tau = float(cute_cfg["target_rel_width"])
    init_keep = float(cute_cfg.get("init_keep_frac", 0.25))
    step_keep = float(cute_cfg.get("step_keep_frac", 0.05))
    max_keep = float(cute_cfg.get("max_keep_frac", 0.70))

    pack = np.load(adaptive_pack_path)
    meta = json.loads(str(pack["meta_json"]))

    print(
        f"\n[eval_cute_mri] Held-out Test Sequences — CUTE-MRI Precision Stopping "
        f"(Val-calibrated tau={target_tau:.5f}, lambda_cute={lam_cute:.4f}):",
        flush=True,
    )
    frame_rows = []
    for seq_idx, (seq_name, sinfo) in enumerate(meta.items()):
        frames = pack[seq_name].astype(np.float64)
        H, W = frames.shape[1], frames.shape[2]
        rng = np.random.default_rng(9500 + seq_idx)

        prev_r, prev_pr, prev_u = None, None, None
        for t in range(len(frames)):
            gt = frames[t]
            out = run_cute_mri_precision_stop(
                gt,
                model=model,
                sigma_cal_factor=sf_notta,
                conformal_cal=conformal_cal,
                lambda_cute=lam_cute,
                target_rel_width=target_tau,
                prev_rec=prev_r,
                prev_unc=prev_u,
                prev_prev_rec=prev_pr,
                adaptive_params=adaptive_params,
                init_keep_frac=init_keep,
                step_keep_frac=step_keep,
                max_keep_frac=max_keep,
                device=device,
                tta=False,
            )
            prev_pr = prev_r
            prev_r = out["rec"].astype(np.float64)
            prev_u = out["unc"].astype(np.float64)
            if t == 0:
                continue

            # Exact matched per-frame scan-line budget for all 3 static baselines
            skip_f = float(out["skip_frac"])
            n_keep = int(out["n_keep"])
            m_fix = make_fixed_uniform_mask((H, W), skip_f)
            m_stg = make_staggered_uniform_mask((H, W), skip_f, frame_idx=t)
            m_rnd = make_random_rows_mask((H, W), skip_f, rng)
            for tag, mc in [("fixed", m_fix), ("staggered", m_stg), ("random", m_rnd)]:
                if int((~mc).sum()) != n_keep * W:
                    raise RuntimeError(f"CUTE-MRI matched-budget mismatch for {tag}: {(~mc).sum()} vs {n_keep * W}")

            row_entry = {
                "sequence": seq_name,
                "frame_idx": t,
                "filename": sinfo["filenames"][t],
                "n_keep": n_keep,
                "keep_frac": float(out["keep_frac"]),
                "skip_frac": skip_f,
                "steps": int(out["steps"]),
                "final_rel_width": float(out["final_rel_width"]),
            }
            mc_met = compute_metrics(gt, out["rec"], out["mask"], out["unc"])
            for k in ("full_PSNR", "full_SSIM", "full_MSE", "PSNR", "uncertainty_vs_error_Pearson", "coverage_90"):
                row_entry[f"cute_mri_{k}"] = mc_met[k]

            for bname, bm in [("fixed_uniform", m_fix), ("staggered_uniform", m_stg), ("random_rows", m_rnd)]:
                rb, ub = pconv_reconstruct(
                    np.where(bm, 0.0, gt),
                    bm,
                    model,
                    sigma_cal_factor=sf_notta,
                    device=device,
                    tta=False,
                    conformal_cal=conformal_cal,
                    conformal_mode="image_conformal",
                )
                mb = compute_metrics(gt, rb, bm, ub)
                for k in ("full_PSNR", "full_SSIM", "full_MSE", "PSNR", "uncertainty_vs_error_Pearson", "coverage_90"):
                    row_entry[f"{bname}_{k}"] = mb[k]

            frame_rows.append(row_entry)

    save_csv(out_dir / "cute_mri_frames.csv", frame_rows)

    strategies = ["fixed_uniform", "staggered_uniform", "random_rows", "cute_mri"]
    agg = {}
    for st in strategies:
        agg[st] = {
            "full_PSNR": float(np.mean([r[f"{st}_full_PSNR"] for r in frame_rows])),
            "full_SSIM": float(np.mean([r[f"{st}_full_SSIM"] for r in frame_rows])),
            "full_MSE": float(np.mean([r[f"{st}_full_MSE"] for r in frame_rows])),
            "mask_PSNR": float(np.mean([r[f"{st}_PSNR"] for r in frame_rows])),
            "u_r": float(np.mean([r[f"{st}_uncertainty_vs_error_Pearson"] for r in frame_rows])),
            "cov90_dist": coverage_summary([r[f"{st}_coverage_90"] for r in frame_rows]),
        }

    seq_clusters_f = [r["sequence"] for r in frame_rows]
    paired = {}
    for base in ("fixed_uniform", "staggered_uniform", "random_rows"):
        p_psnr = paired_bootstrap_ci(
            [r["cute_mri_full_PSNR"] for r in frame_rows],
            [r[f"{base}_full_PSNR"] for r in frame_rows],
            higher_is_better=True,
        )
        p_psnr_seq = clustered_bootstrap_ci(
            [r["cute_mri_full_PSNR"] for r in frame_rows],
            [r[f"{base}_full_PSNR"] for r in frame_rows],
            seq_clusters_f,
            higher_is_better=True,
        )
        mse_red = (1.0 - agg["cute_mri"]["full_MSE"] / agg[base]["full_MSE"]) * 100.0
        paired[base] = {
            "full_PSNR": p_psnr,
            "full_PSNR_seq_clustered": p_psnr_seq,
            "full_MSE_reduction_pct": float(mse_red),
        }
        print(
            f"  CUTE-MRI vs {base:17s} (matched budget, mean skip={np.mean([r['skip_frac'] for r in frame_rows])*100:.1f}%): "
            f"dPSNR={p_psnr['mean_diff']:+.2f} dB (frame CI [{p_psnr['ci95_lo']:+.2f}, {p_psnr['ci95_hi']:+.2f}], "
            f"range across 3 seqs [{p_psnr_seq['ci95_lo']:+.2f}, {p_psnr_seq['ci95_hi']:+.2f}], wins {p_psnr['wins']}/{p_psnr['n']}) | MSE red={mse_red:+.1f}%",
            flush=True,
        )

    by_seq = {}
    total_cap_hits = int(sum(float(r["keep_frac"]) >= max_keep - 1e-6 for r in frame_rows))
    for seq_name in meta.keys():
        srows = [r for r in frame_rows if r["sequence"] == seq_name]
        seq_cap_hits = int(sum(float(r["keep_frac"]) >= max_keep - 1e-6 for r in srows))
        by_seq[seq_name] = {
            "n_frames": len(srows),
            "n_cap_hits": seq_cap_hits,
            "mean_skip_frac": float(np.mean([r["skip_frac"] for r in srows])),
            "mean_keep_frac": float(np.mean([r["keep_frac"] for r in srows])),
            "mean_steps": float(np.mean([r["steps"] for r in srows])),
            "cute_mri_full_PSNR": float(np.mean([r["cute_mri_full_PSNR"] for r in srows])),
            "fixed_uniform_full_PSNR": float(np.mean([r["fixed_uniform_full_PSNR"] for r in srows])),
            "dPSNR_vs_fixed": float(np.mean([r["cute_mri_full_PSNR"] - r["fixed_uniform_full_PSNR"] for r in srows])),
            "cute_mri_cov90_mean": float(np.mean([r["cute_mri_coverage_90"] for r in srows])),
            "cute_mri_frac_ge_90": float(np.mean([r["cute_mri_coverage_90"] >= 0.90 for r in srows])),
        }
        print(
            f"    seq {seq_name:16s}: skip={by_seq[seq_name]['mean_skip_frac']*100:4.1f}% (cap70={seq_cap_hits}/{len(srows)}) | "
            f"CUTE-MRI={by_seq[seq_name]['cute_mri_full_PSNR']:.2f} dB vs fixed={by_seq[seq_name]['fixed_uniform_full_PSNR']:.2f} dB "
            f"({by_seq[seq_name]['dPSNR_vs_fixed']:+.2f}) | cov90={by_seq[seq_name]['cute_mri_cov90_mean']:.3f}",
            flush=True,
        )
    print(f"    Total frames hitting max_keep={max_keep:.2f} cap: {total_cap_hits}/{len(frame_rows)}", flush=True)

    return {
        "n_frames": len(frame_rows),
        "n_sequences": len(meta),
        "n_frames_hitting_max_keep_cap": total_cap_hits,
        "val_calibration": cute_cfg,
        "mean_skip_frac": float(np.mean([r["skip_frac"] for r in frame_rows])),
        "mean_keep_frac": float(np.mean([r["keep_frac"] for r in frame_rows])),
        "strategies": agg,
        "paired_cute_mri_vs_baselines": paired,
        "by_sequence": by_seq,
    }


def run_stem_sanity(ckpt_path: Path, conformal_cal: dict | None = None, device: str = "cpu") -> dict:
    """Synthetic rotated hexagonal atomic-lattice STEM sanity check + verified Bragg router check
    (clearly separated from Zenodo 24306933 real SICM benchmark, which has 0 STEM images)."""
    model, ckpt_meta = load_pconv_checkpoint(str(ckpt_path), device=device)
    sf = float(ckpt_meta["sigma_cal_factor_tta"])

    yy, xx = np.mgrid[0:256, 0:256]
    k1 = 2.0 * np.pi / 16.0
    th = np.deg2rad(15.0)
    u = np.cos(th) * xx + np.sin(th) * yy
    v = -np.sin(th) * xx + np.cos(th) * yy
    lat = (
        np.cos(k1 * u)
        + np.cos(k1 * (0.5 * u + np.sqrt(3.0) / 2.0 * v))
        + np.cos(k1 * (-0.5 * u + np.sqrt(3.0) / 2.0 * v))
    )
    env = 1.0 + 0.15 * np.sin(2.0 * np.pi * xx / 256.0) * np.cos(2.0 * np.pi * yy / 256.0)
    rng = np.random.default_rng(7)
    stem_gt = np.clip((lat * env + 3.0) * 8000.0 + rng.normal(0, 350, (256, 256)), 0, 65535)

    # Exact deterministic masks matching scar.py seed=42
    rng_m = np.random.default_rng(42)
    m2 = np.zeros((256, 256), dtype=bool); m2[1::2, :] = True
    m4 = np.ones((256, 256), dtype=bool); m4[0::4, :] = False
    mr50 = np.zeros((256, 256), dtype=bool); mr50[rng_m.choice(256, 128, replace=False), :] = True
    masks = {"undersampled_2x": m2, "undersampled_4x": m4, "random_rows_50": mr50}

    print("\n[eval_stem] Synthetic Periodic Hexagonal STEM Sanity Check + Bragg Router (0 STEM in Zenodo 24306933):", flush=True)
    out = {}
    for pname, mask in masks.items():
        dmg = np.where(mask, 0.0, stem_gt)
        rec_rt, unc_rt, rt_info = routed_reconstruct(
            dmg, mask, model, sigma_cal_factor=sf, device=device, tta=True, conformal_cal=conformal_cal, return_route=True
        )
        res = {"bragg_score": float(rt_info["bragg_score"]), "router_selected": rt_info["route"]}
        for mname, (rec, unc) in [
            ("linear", linear_reconstruct(dmg, mask)),
            ("biharmonic", biharmonic_reconstruct(dmg, mask, calibrate=False)),
            ("kalman_rts", kalman_rts_reconstruct(dmg, mask)),
            ("pconv_sicm_zero_shot", pconv_reconstruct(dmg, mask, model, sigma_cal_factor=sf, device=device, tta=True)),
            ("stem_bragg_pocs", stem_periodic_reconstruct_2d(dmg, mask)),
            ("routed_unified", (rec_rt, unc_rt)),
        ]:
            met = compute_metrics(stem_gt, rec, mask, unc)
            res[mname] = {k: float(met[k]) for k in ("PSNR", "SSIM", "gradient_Pearson", "spectrum_error", "uncertainty_vs_error_Pearson", "coverage_90")}
        out[pname] = res
        print(f"  {pname:16s} (Bragg={rt_info['bragg_score']:.1f}, route={rt_info['route']}):", flush=True)
        for mname in ("linear", "biharmonic", "kalman_rts", "pconv_sicm_zero_shot", "stem_bragg_pocs", "routed_unified"):
            mm = res[mname]
            print(
                f"    {mname:20s}: PSNR={mm['PSNR']:6.2f} | SSIM={mm['SSIM']:.4f} | "
                f"grad_r={mm['gradient_Pearson']:.4f} | spec={mm['spectrum_error']:.4f} | "
                f"u_r={mm['uncertainty_vs_error_Pearson']:+.3f} | cov90={mm['coverage_90']:.3f}",
                flush=True,
            )
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--artifacts-dir", default="spikes/1.2-epfl-inpainting/artifacts")
    ap.add_argument("--ckpt", default="spikes/1.2-epfl-inpainting/weights/pconv_unet_unc_best.pt")
    ap.add_argument("--v1-ckpt", default=None, help="Optional V1 checkpoint for direct V1 vs V2 comparison")
    ap.add_argument("--conformal-cal", default="spikes/1.2-epfl-inpainting/artifacts/conformal_cal.json")
    ap.add_argument("--train-val-npz", default=None, help="Path to train_val_pack.npz (required when --tune-adaptive is set)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--tune-adaptive", action="store_true", help="Explicitly re-tune adaptive weights on Val sequence")
    args = ap.parse_args(argv)

    art = Path(args.artifacts_dir)
    ckpt = Path(args.ckpt)
    cal_path = Path(args.conformal_cal)
    conformal_cal = json.loads(cal_path.read_text()) if cal_path.exists() else None
    if conformal_cal is None:
        print(f"[eval_suite] Note: {cal_path} not found; running without empirical conformal-style calibration.", flush=True)
    else:
        print(f"[eval_suite] Loaded empirical conformal-style calibration -> {cal_path}", flush=True)

    # 1. Static held-out 160-case benchmark
    cases = unpack_replay_test_cases(art / "replay_test_pack.npz")
    static_summary = run_static_benchmark(
        cases,
        ckpt,
        art,
        conformal_cal=conformal_cal,
        device=args.device,
        use_tta=True,
        include_extras=True,
        v1_ckpt_path=Path(args.v1_ckpt) if args.v1_ckpt else None,
    )

    # 2. Adaptive params: explicit source tracking & fail-loud if --tune-adaptive lacks data (closes Audit H5)
    adapt_params_path = art / "adaptive_params.json"
    if args.tune_adaptive:
        if not args.train_val_npz or not Path(args.train_val_npz).exists():
            raise FileNotFoundError(
                f"--tune-adaptive requires an existing --train-val-npz file (got: {args.train_val_npz})"
            )
        print(f"[eval_suite] Adaptive params source: live Val tuning from {args.train_val_npz}", flush=True)
        tune_res = tune_adaptive_on_val(Path(args.train_val_npz), art / "split_manifest.json", ckpt, device=args.device)
        adapt_params_path.write_text(json.dumps(tune_res, indent=2))
        best_params = tune_res["best_params"]
    elif adapt_params_path.exists():
        print(f"[eval_suite] Adaptive params source: committed Val-tuned artifact {adapt_params_path}", flush=True)
        best_params = json.loads(adapt_params_path.read_text())["best_params"]
    else:
        raise FileNotFoundError(
            f"Missing {adapt_params_path}; pass --tune-adaptive --train-val-npz <path> to fit on Val."
        )

    # 3. Held-out adaptive evaluation against 3 baselines
    adaptive_summary = run_adaptive_heldout(
        art / "replay_adaptive_pack.npz", ckpt, best_params, art, device=args.device, use_tta=False
    )

    # 4. Held-out CUTE-MRI precision-stopping evaluation (when calibrated)
    cute_mri_summary = None
    if conformal_cal is not None and "cute_mri" in conformal_cal:
        cute_mri_summary = run_cute_mri_heldout(
            art / "replay_adaptive_pack.npz", ckpt, conformal_cal, best_params, art, device=args.device
        )

    # 5. Synthetic STEM periodic-lattice sanity check + Bragg router verification
    stem_summary = run_stem_sanity(ckpt, conformal_cal=conformal_cal, device=args.device)

    full = {
        "static_heldout_160": static_summary,
        "adaptive_heldout_45": adaptive_summary,
        "cute_mri_heldout_45": cute_mri_summary,
        "stem_synthetic_sanity": stem_summary,
    }
    (art / "eval_summary.json").write_text(json.dumps(full, indent=2))
    print(f"\n[eval_suite] Saved complete summary -> {art / 'eval_summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
