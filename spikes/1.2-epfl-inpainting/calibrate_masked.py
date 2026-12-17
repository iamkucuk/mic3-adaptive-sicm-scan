#!/usr/bin/env python3
"""
Image-Level Real-Mask Empirical Conformal-Style Calibration & Val-Only Uncertainty Fusion
for Challenge 1.2 (Fill the Gaps, EPFL).

Implements Opus Scout Idea #3:
  - Angelopoulos et al., "Image-to-Image Regression with Distribution-Free
    Uncertainty Quantification" (im2im-uq), arXiv:2202.05265, 2022.
  - Fischer et al., "CUTE-MRI: Conformalized Uncertainty-based framework for
    Time-adaptivE MRI", arXiv:2508.14952, 2025.

Strictly uses ONLY the sequence-disjoint Val split (84 images across 4 physical
sequences; 0 test images) with masks drawn from the exact test mask generator:
  1. Fits non-negative fused uncertainty weights (combining learned PConv-UNet-Unc
     sigma head with Kalman-RTS / linear disagreement, gradient*sqrt(EDT), and
     observed fast-scan roughness) strictly on Val to maximize uncertainty-error
     Pearson r across all 5 mask patterns.
  2. Computes per-image nonconformity scores s_i = Q_{0.90}(|x - x_hat| / u_hat)
     over missing pixels and empirical conformal-style quantiles
     lambda_hat = s_{(ceil((n + 1)(1 - alpha)))} per mask pattern.
  3. Calibrates the CUTE-MRI precision-stopping multiplier lambda_cute by running
     the full adaptive stopping policy (stop rule included) on held-out Val
     time-lapse sequences (seq_2020_06_16_17 and seq_2020_06_05).
  4. Saves the compact calibration artifact to `artifacts/conformal_cal.json`.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

from kalman_rts import detect_outlier_rows_2d, kalman_rts_reconstruct_2d
from make_benchmark import TEST_MASK_RECIPES
from method import (
    DEFAULT_ADAPTIVE_PARAMS,
    _biharmonic_core_2d,
    _biharmonic_raw_unc,
    _build_holdout_mask,
    compute_top_gated_features_2d,
    compute_uncertainty_feature_maps_2d,
    fuse_uncertainty_2d,
    pconv_gated_forward_2d,
    run_cute_mri_precision_stop,
)
from pconv_model import load_pconv_checkpoint, pconv_reconstruct_2d

FEATURE_NAMES = [
    "pc_std",
    "rts_std",
    "dis_rts",
    "dis_lin",
    "dis_lin_smooth",
    "grad_edt",
    "obs_rough",
    "pc_std_smooth",
    "top_row_target",
    "near_gated_anchor",
]


def _load_scar_module(scar_path: Path | None):
    if scar_path is not None and scar_path.exists():
        spec = importlib.util.spec_from_file_location("official_scar", str(scar_path))
        if spec is not None and spec.loader is not None:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    return None


def make_exact_test_mask(shape: tuple[int, int], recipe: str, seed: int, scar_mod=None) -> np.ndarray:
    """Generate mask strictly via the official organizer `starter_kit/scar.py` module.
    Fails loudly if `scar_mod` is None (legacy fallback removed to prevent mask drift)."""
    if scar_mod is None:
        raise RuntimeError(
            "make_exact_test_mask requires the official organizer scar.py module (scar_mod=None is disallowed)."
        )
    if recipe not in TEST_MASK_RECIPES:
        raise ValueError(f"Unknown test mask recipe: {recipe}")
    return scar_mod.make_mask(shape, TEST_MASK_RECIPES[recipe], seed=seed).astype(bool)


def finite_sample_conformal_quantile(scores: np.ndarray, alpha: float = 0.10) -> tuple[float, int]:
    """Unweighted empirical order-statistic quantile: k = ceil((n + 1)(1 - alpha))-th smallest score."""
    s = np.sort(np.asarray(scores, dtype=np.float64))
    n = s.size
    if n == 0:
        raise ValueError("Cannot compute conformal quantile on empty score array")
    k = min(n, int(math.ceil((n + 1) * (1.0 - alpha))))
    return float(s[k - 1]), k


def sequence_weighted_conformal_quantile(
    scores: np.ndarray,
    sequences: list[str],
    alpha: float = 0.10,
) -> tuple[float, float, float]:
    """Heuristic sequence-balanced weighted conformal-style quantile (Kish n_eff level inflation).

    Assigns equal total weight 1 / n_seq to each physical acquisition sequence so correlated
    frames in long time-lapses do not drown out short sequences, and applies a heuristic Kish
    effective-sample-size inflation (n_eff + 1) / n_eff.
    """
    s = np.asarray(scores, dtype=np.float64)
    if s.size != len(sequences) or s.size == 0:
        raise ValueError("scores and sequences must have equal non-zero length")
    seq_counts: dict[str, int] = {}
    for sq in sequences:
        seq_counts[sq] = seq_counts.get(sq, 0) + 1
    n_seq = len(seq_counts)
    w = np.array([1.0 / (n_seq * seq_counts[sq]) for sq in sequences], dtype=np.float64)
    w = w / w.sum()
    n_eff = float(1.0 / np.sum(w ** 2))
    q_level = min(1.0, (1.0 - alpha) * (n_eff + 1.0) / n_eff)

    order = np.argsort(s)
    s_sorted = s[order]
    cdf = np.cumsum(w[order])
    idx = int(np.searchsorted(cdf, q_level, side="left"))
    idx = min(idx, s_sorted.size - 1)
    return float(s_sorted[idx]), n_eff, q_level


def fit_fusion_weights_on_val(
    val_records: list[dict[str, Any]],
    recipes: list[str],
    per_pattern: bool = False,
) -> dict[str, Any]:
    """Fit non-negative linear fusion weights strictly on Val to maximize exact full-pixel
    mean uncertainty-error Pearson r across all 5 mask patterns (zero subsampling bias)."""
    K = len(FEATURE_NAMES)

    def _fit_subset(sub_recs: list[dict[str, Any]]) -> dict[str, float]:
        # Precompute exact full-pixel feature covariance matrices & error covariances
        stats = []
        for r in sub_recs:
            err = r["err"]
            em = err - err.mean()
            var_e = float(np.dot(em, em))
            F = np.stack([r["feats"][k] for k in FEATURE_NAMES], axis=0)  # (K, M)
            Fm = F - F.mean(axis=1, keepdims=True)
            stats.append((Fm @ em, Fm @ Fm.T, var_e))

        n_items = max(len(stats), 1)

        def _obj_and_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
            w = np.maximum(x, 0.0)
            if w.sum() <= 1e-12:
                return 0.0, np.zeros(K, dtype=np.float64)
            num_r = 0.0
            grad = np.zeros(K, dtype=np.float64)
            for cFe, CFF, var_e in stats:
                num = float(np.dot(w, cFe))
                v_u = float(w @ (CFF @ w)) + 1e-24
                denom = math.sqrt(v_u * var_e + 1e-24)
                corr = num / denom
                num_r += corr
                grad += cFe / denom - (corr / v_u) * (CFF @ w)
            return -(num_r / n_items), -(grad / n_items)

        x0 = np.array([0.50 if i == 0 else 0.05 for i in range(K)], dtype=np.float64)
        res = minimize(
            _obj_and_grad,
            x0,
            jac=True,
            method="L-BFGS-B",
            bounds=[(0.0, 100.0)] * K,
            options={"maxiter": 500, "ftol": 1e-12},
        )
        w = np.maximum(res.x, 0.0)
        w = w / (w.sum() + 1e-12)
        return {k: float(v) for k, v in zip(FEATURE_NAMES, w)}

    shared_w = _fit_subset(val_records)
    out: dict[str, Any] = {
        "weights": shared_w,
        "combine_mode": "linear",
        "floor_frac": 0.002,
    }
    if per_pattern:
        out["weights_by_pattern"] = {
            r_name: _fit_subset([rec for rec in val_records if rec["recipe"] == r_name])
            for r_name in recipes
        }
    return out


def _biharmonic_val_worker(item: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Compute exact 3-feature sufficient stats for fair `biharmonic_cal` Val fitting."""
    gt2, mask = item
    obs = ~mask
    dmg = np.where(mask, 0.0, gt2)
    rec = _biharmonic_core_2d(dmg, mask)
    raw_u = _biharmonic_raw_unc(dmg, mask, rec)
    cal = _build_holdout_mask(obs)
    if int(cal.sum()) >= 30:
        comb = mask | cal
        rec_c = _biharmonic_core_2d(dmg, comb)
        u_c = _biharmonic_raw_unc(dmg, comb, rec_c)
        err_c = np.abs(dmg[cal] - rec_c[cal])
        scale = float(np.quantile(err_c / np.maximum(u_c[cal], 1e-8), 0.90)) / 1.645
    else:
        scale = 1.0
    base_u = raw_u * scale
    gated_rows = detect_outlier_rows_2d(dmg, mask)
    top_f, ng_f = compute_top_gated_features_2d(dmg, mask, gated_rows=gated_rows)

    err = np.abs(gt2[mask] - rec[mask])
    em = err - err.mean()
    ve = float(np.dot(em, em))
    F = np.stack([base_u[mask], top_f[mask], ng_f[mask]], axis=0)
    Fm = F - F.mean(axis=1, keepdims=True)
    base_r = float(np.corrcoef(base_u[mask], err)[0, 1]) if base_u[mask].std() > 1e-12 else 0.0
    return Fm @ em, Fm @ Fm.T, ve, base_r


def fit_biharmonic_extra_on_val(
    val_bih_items: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, float]:
    """Fit the exact same 2 mask-only features (`top_row_target`, `near_gated_anchor`)
    for `biharmonic_cal` strictly on the 84 Val images for 100% fairness."""
    n_w = max(1, min(8, os.cpu_count() or 1))
    with ProcessPoolExecutor(max_workers=n_w, mp_context=mp.get_context("spawn")) as ex:
        stats = list(ex.map(_biharmonic_val_worker, val_bih_items, chunksize=8))

    base_ur = float(np.mean([s[3] for s in stats]))

    def _obj(x: np.ndarray) -> float:
        w = np.array([1.0, max(float(x[0]), 0.0), max(float(x[1]), 0.0)], dtype=np.float64)
        tot = 0.0
        for cFe, CFF, ve, _ in stats:
            num = float(np.dot(w, cFe))
            vu = float(w @ (CFF @ w)) + 1e-24
            tot += num / math.sqrt(vu * ve + 1e-24)
        return -tot / max(len(stats), 1)

    res = minimize(_obj, [0.15, 0.05], method="L-BFGS-B", bounds=[(0.0, 50.0), (0.0, 50.0)])
    w_top = float(max(res.x[0], 0.0))
    w_ng = float(max(res.x[1], 0.0))
    aug_ur = float(-_obj(np.array([w_top, w_ng])))
    return {
        "w_top_row_target": w_top,
        "w_near_gated_anchor": w_ng,
        "val_u_r_base": base_ur,
        "val_u_r_with_top_gated": aug_ur,
        "n_val_cases": len(stats),
    }


def calibrate_cute_mri_on_val(
    pack,
    val_meta: list[dict],
    model,
    sigma_cal_factor: float,
    conformal_cal: dict[str, Any],
    adaptive_params: dict[str, float],
    device: str = "cpu",
    alpha: float = 0.10,
    target_keep_frac: float = 0.45,
    max_bisect_steps: int = 6,
    tol: float = 0.002,
) -> dict[str, Any]:
    """Self-consistent fixed-point calibration of CUTE-MRI precision-stopping multiplier `lambda_cute`
    on the 2 Val time-lapse sequences (`seq_2020_06_16_17` and `seq_2020_06_05`, 16 frames each -> 30 causal frames).

    Finds the smallest `lambda` such that running the EXACT deployed stop rule at `lambda_cute = lambda`
    produces empirical conformal-style quantile `q_hat(lambda) <= lambda` AND verified Val frame coverage >= (1 - alpha)
    under that identical deployed policy (closing V3 Audit Blocker B2).
    """
    val_seq_names = ["seq_2020_06_16_17", "seq_2020_06_05"]
    val_seqs: dict[str, list[np.ndarray]] = {}
    for sname in val_seq_names:
        items = sorted([m for m in val_meta if m["sequence"] == sname], key=lambda x: x["filename"])[:16]
        val_seqs[sname] = [pack[m["key"]].astype(np.float64) for m in items]

    # Pass 1: Use pooled static image-level lambda to pick target_rel_width achieving ~target_keep_frac on Val
    lam_init = float(conformal_cal["lambda_image_pooled"])
    probe_widths = []
    for sname, frames in val_seqs.items():
        for gt in frames[1::4]:
            out = run_cute_mri_precision_stop(
                gt,
                model=model,
                sigma_cal_factor=sigma_cal_factor,
                conformal_cal=conformal_cal,
                lambda_cute=lam_init,
                target_rel_width=0.0,  # force running to max_keep_frac=target_keep_frac
                adaptive_params=adaptive_params,
                init_keep_frac=target_keep_frac,
                step_keep_frac=0.05,
                max_keep_frac=target_keep_frac,
                device=device,
                tta=False,
            )
            probe_widths.append(out["final_rel_width"])
    target_tau = float(np.median(probe_widths))

    def _eval_policy_at_lambda(lam: float) -> dict[str, Any]:
        val_scores = []
        val_keeps = []
        n_cap_hits = 0
        per_seq_scores: dict[str, list[float]] = {s: [] for s in val_seq_names}
        for sname, frames in val_seqs.items():
            prev_r, prev_pr, prev_u = None, None, None
            for t, gt in enumerate(frames):
                out = run_cute_mri_precision_stop(
                    gt,
                    model=model,
                    sigma_cal_factor=sigma_cal_factor,
                    conformal_cal=conformal_cal,
                    lambda_cute=lam,
                    target_rel_width=target_tau,
                    prev_rec=prev_r,
                    prev_unc=prev_u,
                    prev_prev_rec=prev_pr,
                    adaptive_params=adaptive_params,
                    init_keep_frac=0.25,
                    step_keep_frac=0.05,
                    max_keep_frac=0.70,
                    device=device,
                    tta=False,
                )
                prev_pr = prev_r
                prev_r = out["rec"].astype(np.float64)
                prev_u = out["unc"].astype(np.float64)
                if t == 0:
                    continue
                m = out["mask"]
                err = np.abs(gt[m] - out["rec"].astype(np.float64)[m])
                ru = np.maximum(out["raw_u"].astype(np.float64)[m], 1e-8)
                s_t = float(np.quantile(err / ru, 0.90))
                val_scores.append(s_t)
                per_seq_scores[sname].append(s_t)
                val_keeps.append(float(out["keep_frac"]))
                if float(out["keep_frac"]) >= 0.70 - 1e-6:
                    n_cap_hits += 1
        q_hat, k_idx = finite_sample_conformal_quantile(np.asarray(val_scores), alpha=alpha)
        n_ge90 = int(sum(float(s) <= lam + 1e-12 for s in val_scores))
        return {
            "lam": float(lam),
            "q_hat": float(q_hat),
            "k_idx": int(k_idx),
            "n_frames": int(len(val_scores)),
            "n_ge90": n_ge90,
            "rate_ge90": float(n_ge90 / max(len(val_scores), 1)),
            "mean_keep": float(np.mean(val_keeps)),
            "mean_skip": float(1.0 - np.mean(val_keeps)),
            "n_cap_hits": int(n_cap_hits),
            "per_seq_scores": per_seq_scores,
            "self_consistent": bool(q_hat <= lam + 1e-12),
        }

    # Pass 2: Fixed-point bracket + bisection so the EXACT deployed lambda satisfies q_hat(lam) <= lam
    trace: list[dict[str, Any]] = []

    def _record(ev: dict[str, Any]) -> None:
        trace.append({
            "lam": ev["lam"],
            "q_hat": ev["q_hat"],
            "n_ge90": ev["n_ge90"],
            "rate_ge90": ev["rate_ge90"],
            "mean_skip": ev["mean_skip"],
            "self_consistent": ev["self_consistent"],
        })
        print(
            f"  [cute_fp] lam={ev['lam']:.4f} -> q_hat={ev['q_hat']:.4f} | "
            f"val_cov90>=0.90: {ev['n_ge90']}/{ev['n_frames']} ({ev['rate_ge90']*100:.1f}%) | "
            f"skip={ev['mean_skip']*100:.1f}% | ok={ev['self_consistent']}",
            flush=True,
        )

    ev_hi = _eval_policy_at_lambda(lam_init)
    _record(ev_hi)
    # Ensure upper bracket is self-consistent
    while not ev_hi["self_consistent"]:
        next_hi = max(ev_hi["q_hat"] * 1.03, ev_hi["lam"] + 0.05)
        ev_hi = _eval_policy_at_lambda(next_hi)
        _record(ev_hi)

    # Probe lower candidate at q_hat(lam_init)
    lam_probe = max(0.50, ev_hi["q_hat"])
    ev_probe = _eval_policy_at_lambda(lam_probe)
    _record(ev_probe)

    if ev_probe["self_consistent"]:
        # Already self-consistent at lam_probe; check slightly lower to tighten bracket
        ev_best = ev_probe
        lo = max(0.50, ev_probe["q_hat"] * 0.96)
        hi = ev_probe["lam"]
        ev_lo = _eval_policy_at_lambda(lo)
        _record(ev_lo)
        if ev_lo["self_consistent"]:
            ev_best = ev_lo
        else:
            for _ in range(max_bisect_steps):
                if (hi - lo) <= tol:
                    break
                mid = 0.5 * (lo + hi)
                ev_mid = _eval_policy_at_lambda(mid)
                _record(ev_mid)
                if ev_mid["self_consistent"]:
                    hi = mid
                    ev_best = ev_mid
                else:
                    lo = mid
    else:
        # Fixed point lies in (ev_probe["lam"], hi]: bisect between ev_probe and tight upper bound
        lo = ev_probe["lam"]
        hi_try = min(ev_hi["lam"], max(ev_probe["q_hat"] + 0.005, lo + 0.02))
        ev_best = ev_hi
        if hi_try < ev_hi["lam"] - tol:
            ev_ht = _eval_policy_at_lambda(hi_try)
            _record(ev_ht)
            if ev_ht["self_consistent"]:
                ev_best = ev_ht
                hi = hi_try
            else:
                lo = hi_try
                hi = ev_hi["lam"]
        else:
            hi = ev_hi["lam"]

        for _ in range(max_bisect_steps):
            if (hi - lo) <= tol:
                break
            mid = 0.5 * (lo + hi)
            ev_mid = _eval_policy_at_lambda(mid)
            _record(ev_mid)
            if ev_mid["self_consistent"]:
                hi = mid
                ev_best = ev_mid
            else:
                lo = mid

    if not ev_best["self_consistent"] or ev_best["rate_ge90"] < (1.0 - alpha) - 1e-12:
        raise RuntimeError(
            f"CUTE-MRI fixed-point calibration failed to reach self-consistent >= {(1.0-alpha)*100:.0f}% Val coverage: {ev_best}"
        )

    return {
        "calibration_mode": "fixed_point_self_consistent",
        "alpha": float(alpha),
        "target_rel_width": float(target_tau),
        "lambda_cute": float(ev_best["lam"]),
        "q_hat_at_deployed_lambda": float(ev_best["q_hat"]),
        "lambda_init_static_pooled": float(lam_init),
        "finite_sample_k": int(ev_best["k_idx"]),
        "n_val_frames": int(ev_best["n_frames"]),
        "n_val_sequences": int(len(val_seq_names)),
        "val_sequences": val_seq_names,
        "val_mean_keep_frac": float(ev_best["mean_keep"]),
        "val_mean_skip_frac": float(ev_best["mean_skip"]),
        "val_frame_ge90_count_at_deployed_lambda": int(ev_best["n_ge90"]),
        "val_frame_ge90_rate_after_cal": float(ev_best["rate_ge90"]),
        "val_frames_hitting_max_keep_cap": int(ev_best["n_cap_hits"]),
        "fixed_point_trace": trace,
        "per_seq_score_median": {s: float(np.median(v)) for s, v in ev_best["per_seq_scores"].items()},
        "init_keep_frac": 0.25,
        "step_keep_frac": 0.05,
        "max_keep_frac": 0.70,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-val-npz", default="/tmp/mic3-spike-102/bench_v2/train_val_pack.npz")
    ap.add_argument("--ckpt", default="spikes/1.2-epfl-inpainting/weights/pconv_unet_unc_best.pt")
    ap.add_argument("--adaptive-params", default="spikes/1.2-epfl-inpainting/artifacts/adaptive_params.json")
    ap.add_argument("--scar-script", default=None, help="Optional path to official starter_kit/scar.py")
    ap.add_argument("--out-json", default="spikes/1.2-epfl-inpainting/artifacts/conformal_cal.json")
    ap.add_argument("--alpha", type=float, default=0.10, help="Image-level miscoverage rate (0.10 -> 90% target coverage)")
    ap.add_argument("--per-pattern-fusion", action="store_true", help="Fit separate fusion weights per mask pattern")
    ap.add_argument("--skip-cute-mri", action="store_true", help="Skip CUTE-MRI fixed-point calibration (static only)")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    pack = np.load(args.train_val_npz)
    meta = json.loads(str(pack["meta_json"]))
    val_meta = meta["val"]
    recipes = list(TEST_MASK_RECIPES.keys())
    scar_mod = _load_scar_module(Path(args.scar_script) if args.scar_script else None)

    model, ckpt_meta = load_pconv_checkpoint(args.ckpt, device=args.device)
    sf_tta = float(ckpt_meta["sigma_cal_factor_tta"])
    sf_notta = float(ckpt_meta["sigma_cal_factor_notta"])
    val_seqs = sorted(set(m["sequence"] for m in val_meta))
    print(
        f"[calibrate_masked] Loaded {len(val_meta)} Val images across {len(val_seqs)} sequences "
        f"({val_seqs}); 0 test images | device={args.device} | official_scar={scar_mod is not None}",
        flush=True,
    )

    # 1. Run gated PConv-UNet-Unc V2 + fast feature extraction on all 84 x 5 = 420 real-mask Val cases
    val_records: list[dict[str, Any]] = []
    val_bih_items: list[tuple[np.ndarray, np.ndarray]] = []
    for img_idx, m_info in enumerate(val_meta):
        gt = pack[m_info["key"]].astype(np.float64)
        gt2 = gt.mean(axis=-1) if gt.ndim == 3 else gt
        for r_idx, r_name in enumerate(recipes):
            item_seed = args.seed + 50000 + img_idx * 100 + r_idx
            mask = make_exact_test_mask(gt2.shape[:2], r_name, seed=item_seed, scar_mod=scar_mod)
            obs = ~mask
            dmg = np.where(mask, 0.0, gt2)
            val_bih_items.append((gt2, mask))
            rec, pc_std_raw, rts_mu, rts_std, eff_ch, eff_m, gated_rows = pconv_gated_forward_2d(
                model, dmg, mask, device=args.device, sigma_cal_factor=1.0, tta=True, gate_outliers=True
            )
            feat_maps = compute_uncertainty_feature_maps_2d(
                eff_ch, eff_m, rec, pc_std_raw, rts_mu, rts_std,
                orig_mask=mask, gated_rows=gated_rows, orig_ch=dmg,
            )
            err = np.abs(gt2[mask] - rec[mask])
            val_records.append({
                "img_idx": img_idx,
                "filename": m_info["filename"],
                "sequence": m_info["sequence"],
                "recipe": r_name,
                "obs_std": float(np.std(dmg[obs])) if obs.any() else 1.0,
                "err": err,
                "feats": {k: v[mask] for k, v in feat_maps.items()},
                "pc_std_raw_masked": pc_std_raw[mask],
            })
    print(f"[calibrate_masked] Extracted {len(val_records)} real-mask Val records in {time.perf_counter()-t0:.1f}s", flush=True)

    # 2. Fit Val-only uncertainty fusion weights (+ fair biharmonic_cal 2-feature weights on same 84 Val images)
    fusion_cfg = fit_fusion_weights_on_val(val_records, recipes, per_pattern=args.per_pattern_fusion)
    print(f"[calibrate_masked] Val-fitted fusion weights: { {k: round(v, 4) for k, v in fusion_cfg['weights'].items()} }", flush=True)
    t_bih = time.perf_counter()
    bih_extra = fit_biharmonic_extra_on_val(val_bih_items)
    print(
        f"[calibrate_masked] Fair biharmonic_cal +2 feats fitted on {bih_extra['n_val_cases']} Val cases in {time.perf_counter()-t_bih:.1f}s: "
        f"w_top={bih_extra['w_top_row_target']:.4f}, w_ng={bih_extra['w_near_gated_anchor']:.4f} | "
        f"Val u_r: {bih_extra['val_u_r_base']:.4f} -> {bih_extra['val_u_r_with_top_gated']:.4f}",
        flush=True,
    )

    # 3. Compute exact image-level nonconformity scores s_i = Q_0.90(|x - x_hat| / u_hat)
    #    and sequence-weighted empirical conformal-style quantiles lambda_hat per mask pattern
    lambda_img_by_pat: dict[str, float] = {}
    lambda_img_unw_by_pat: dict[str, float] = {}
    lambda_marg_by_pat: dict[str, float] = {}
    per_pat_diag: dict[str, dict[str, Any]] = {}
    all_s_scores: list[float] = []
    all_s_seqs: list[str] = []
    all_pix_ratios: list[np.ndarray] = []

    for r_name in recipes:
        sub = [rec for rec in val_records if rec["recipe"] == r_name]
        w_dict = (
            fusion_cfg["weights_by_pattern"][r_name]
            if args.per_pattern_fusion and "weights_by_pattern" in fusion_cfg
            else fusion_cfg["weights"]
        )
        s_scores = []
        s_seqs = []
        urs_raw_pc = []
        urs_fused = []
        pat_ratios = []
        seq_s: dict[str, list[float]] = {}

        for rec in sub:
            err = rec["err"]
            u = np.full_like(err, fusion_cfg["floor_frac"] * rec["obs_std"], dtype=np.float64)
            for k, w in w_dict.items():
                u += float(w) * rec["feats"][k]
            u = np.maximum(u, 1e-8)

            s_i = float(np.quantile(err / u, 0.90))
            s_scores.append(s_i)
            s_seqs.append(rec["sequence"])
            all_s_scores.append(s_i)
            all_s_seqs.append(rec["sequence"])
            seq_s.setdefault(rec["sequence"], []).append(s_i)

            step = max(1, err.size // 400)
            pat_ratios.append(err[::step] / u[::step])
            all_pix_ratios.append(err[::step] / u[::step])

            pc_u = rec["pc_std_raw_masked"]
            urs_raw_pc.append(float(np.corrcoef(pc_u, err)[0, 1]) if pc_u.std() > 1e-12 else 0.0)
            urs_fused.append(float(np.corrcoef(u, err)[0, 1]) if u.std() > 1e-12 else 0.0)

        lam_img_unw, k_idx = finite_sample_conformal_quantile(np.asarray(s_scores), alpha=args.alpha)
        lam_img_sw, n_eff, q_eff = sequence_weighted_conformal_quantile(np.asarray(s_scores), s_seqs, alpha=args.alpha)
        lam_marg = float(np.quantile(np.concatenate(pat_ratios), 0.90))
        lambda_img_by_pat[r_name] = lam_img_sw
        lambda_img_unw_by_pat[r_name] = lam_img_unw
        lambda_marg_by_pat[r_name] = lam_marg
        per_pat_diag[r_name] = {
            "n_val_images": len(s_scores),
            "n_val_sequences": len(seq_s),
            "kish_n_eff": float(n_eff),
            "weighted_q_level": float(q_eff),
            "finite_sample_k_unweighted": int(k_idx),
            "lambda_image": float(lam_img_sw),
            "lambda_image_unweighted": float(lam_img_unw),
            "lambda_marginal": float(lam_marg),
            "width_ratio_img_vs_marg": float(lam_img_sw / max(lam_marg, 1e-8)),
            "val_u_r_pconv_only": float(np.mean(urs_raw_pc)),
            "val_u_r_fused": float(np.mean(urs_fused)),
            "s_i_median": float(np.median(s_scores)),
            "s_i_p90": float(np.percentile(s_scores, 90)),
            "s_i_max": float(np.max(s_scores)),
            "s_i_median_by_seq": {sq: float(np.median(vals)) for sq, vals in sorted(seq_s.items())},
        }
        print(
            f"  [{r_name:16s}] n={len(s_scores)} (n_eff={n_eff:.1f}) | lam_sw={lam_img_sw:.4f} (unw={lam_img_unw:.4f}, "
            f"marg={lam_marg:.4f}, ratio={lam_img_sw/lam_marg:.2f}x) | val u_r: {np.mean(urs_raw_pc):.4f} -> {np.mean(urs_fused):.4f}",
            flush=True,
        )

    lam_img_pooled, _, _ = sequence_weighted_conformal_quantile(np.asarray(all_s_scores), all_s_seqs, alpha=args.alpha)
    lam_marg_pooled = float(np.quantile(np.concatenate(all_pix_ratios), 0.90))

    conformal_cal: dict[str, Any] = {
        "method": "empirical_sequence_weighted_conformal_style_per_pattern",
        "alpha": float(args.alpha),
        "target_pixel_coverage": 0.90,
        "calibration_note": (
            "Empirical conformal-style per-pattern calibration using heuristic 1/n_seq sequence "
            "weighting with Kish n_eff level adjustment; checkpoint selection, fusion weights, "
            "and quantiles share the 84-image Val split (empirical coverage target, not a formal "
            "distribution-free finite-sample guarantee)."
        ),
        "n_val_images_per_pattern": len(val_meta),
        "n_val_sequences": len(val_seqs),
        "val_sequences": val_seqs,
        "test_images_seen": 0,
        "fusion": fusion_cfg,
        "biharmonic_cal_extra": bih_extra,
        "lambda_image_by_pattern": lambda_img_by_pat,
        "lambda_image_unweighted_by_pattern": lambda_img_unw_by_pat,
        "lambda_image_pooled": float(lam_img_pooled),
        "lambda_marginal_by_pattern": lambda_marg_by_pat,
        "lambda_marginal_pooled": float(lam_marg_pooled),
        "per_pattern_val_diagnostics": per_pat_diag,
    }

    # 4. Fixed-point self-consistent CUTE-MRI precision-stopping calibration strictly on Val
    if not args.skip_cute_mri:
        adapt_p = DEFAULT_ADAPTIVE_PARAMS
        ap_path = Path(args.adaptive_params)
        if ap_path.exists():
            adapt_p = json.loads(ap_path.read_text()).get("best_params", DEFAULT_ADAPTIVE_PARAMS)
        print("[calibrate_masked] Fixed-point calibrating CUTE-MRI precision stopping on 2 Val time-lapse sequences...", flush=True)
        cute_cal = calibrate_cute_mri_on_val(
            pack=pack,
            val_meta=val_meta,
            model=model,
            sigma_cal_factor=sf_notta,
            conformal_cal=conformal_cal,
            adaptive_params=adapt_p,
            device=args.device,
            alpha=args.alpha,
            target_keep_frac=0.45,
        )
        conformal_cal["cute_mri"] = cute_cal
        print(
            f"[calibrate_masked] CUTE-MRI Val fixed-point cal: n_frames={cute_cal['n_val_frames']} "
            f"(n_seqs={cute_cal['n_val_sequences']}), tau={cute_cal['target_rel_width']:.5f}, "
            f"lam_cute={cute_cal['lambda_cute']:.4f} (q_hat={cute_cal['q_hat_at_deployed_lambda']:.4f}), "
            f"val_cov90>=0.90={cute_cal['val_frame_ge90_count_at_deployed_lambda']}/{cute_cal['n_val_frames']} "
            f"({cute_cal['val_frame_ge90_rate_after_cal']*100:.1f}%), val_skip={cute_cal['val_mean_skip_frac']*100:.1f}%",
            flush=True,
        )

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(conformal_cal, indent=2))
    print(f"[calibrate_masked] Saved calibration artifact -> {out_path} in {time.perf_counter()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
