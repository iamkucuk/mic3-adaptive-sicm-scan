#!/usr/bin/env python3
"""
Zero-Dependency Judge Replay CLI for Challenge 1.2 (Fill the Gaps, EPFL).

Usage:
  python3 spikes/1.2-epfl-inpainting/replay.py --replay

What is recomputed LIVE on plain CPU (zero external dataset paths required):
  1. All 4 headline static methods (Linear, starter-kit `skimage` Biharmonic,
     Forward Kalman + Backward RTS Smoother, and `PConvUNetUnc` V2 with Val-fitted
     fused uncertainty + empirical image-level real-mask conformal-style
     calibration) across ALL 160 strictly held-out test cases (`replay_test_pack.npz`).
  2. Paired per-case, image-clustered (32 imgs), and sequence-clustered (7 seqs)
     95% bootstrap CIs, win counts, and per-image cov90 distributions.
  3. Bragg-peakiness router verification across all 160 SICM cases (<5% false routing)
     and synthetic STEM `random_rows_50` (live Linear, Biharmonic, Bragg-POCS, Routed).
  4. Live causal spot-verification of adaptive skipping (seq_2020_06_04 t=1..3),
     single-sweep variable-spacing + optional self-certifying random audit lines +
     Puglisi-inspired Val static heuristic (3/45 frames live at 50% skip, revisits=0;
     remaining 42 frames at 50% and all 45 frames at 75% loaded from committed CSVs),
     and CUTE-MRI precision stopping (seq_2020_06_04 t=1..2) against committed CSVs.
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

# Ensure sibling modules are importable regardless of working directory
THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from eval_suite import unpack_replay_test_cases
from kalman_rts import kalman_rts_reconstruct, kalman_rts_reconstruct_2d
from method import (
    BRAGG_ROUTE_THRESHOLD,
    _is_identical_rgb,
    apply_conformal_calibration_2d,
    biharmonic_reconstruct,
    bragg_periodicity_score,
    certify_audit_lines_2d,
    classify_mask_pattern,
    fuse_uncertainty_2d,
    linear_reconstruct,
    make_fixed_uniform_mask,
    make_puglisi_static_mask,
    pconv_gated_forward_2d,
    pconv_reconstruct,
    routed_reconstruct,
    run_cute_mri_precision_stop,
    run_single_sweep_scan,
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
from pconv_model import (
    LAPLACE_TO_GAUSS90,
    _pad_to_mult16,
    load_pconv_checkpoint,
    prepare_inputs_2d,
)


_WORKER_MODEL = None
_WORKER_CFG = None


def _init_cpu_worker(ckpt_path_str: str, use_tta: bool, conformal_cal: dict | None, sf: float) -> None:
    global _WORKER_MODEL, _WORKER_CFG
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    torch.set_num_threads(1)
    _WORKER_MODEL, _ = load_pconv_checkpoint(ckpt_path_str, device="cpu")
    _WORKER_MODEL.eval()
    _WORKER_CFG = (use_tta, conformal_cal, sf)


def _run_cpu_chunk(chunk_items: list[tuple[int, dict]]) -> dict:
    """Process a small dynamic chunk of (orig_idx, case) items across all 4 live methods
    under BOTH equal-footing outlier-gating regimes:
      - gated   (`gate_outliers=True`  on ALL 4 methods: linear, biharmonic, kalman_rts, pconv_unet_unc)
      - ungated (`gate_outliers=False` on ALL 4 methods: linear, biharmonic, kalman_rts, pconv_unet_unc)
    Executes `routed_reconstruct` directly on every SICM case (closing V3 Audit H4 & Gate 2 Finding 1).
    """
    model = _WORKER_MODEL
    use_tta, conformal_cal, sf = _WORKER_CFG

    rows_gated = {k: [] for k in ("linear", "kalman_rts", "biharmonic", "pconv_unet_unc")}
    rows_ungated = {k: [] for k in ("linear", "kalman_rts", "biharmonic", "pconv_unet_unc")}
    sicm_false_routes = 0
    max_sicm_bragg = 0.0

    for orig_idx, c in chunk_items:
        dmg = c["damaged"].astype(np.float64)
        mask = c["mask"]
        gt = c["gt"]
        is_rgb = _is_identical_rgb(dmg)
        ch0 = dmg[..., 0] if is_rgb else (dmg.mean(axis=-1) if dmg.ndim == 3 else dmg)

        for gate, bucket in ((True, rows_gated), (False, rows_ungated)):
            r_l, u_l = linear_reconstruct(c["damaged"], mask, gate_outliers=gate)
            bucket["linear"].append((orig_idx, {
                "image": c["id"], "filename": c["filename"], "sequence": c["sequence"], "label": c["label"],
                **compute_metrics(gt, r_l, mask, u_l),
                "PSNR_excl_top4": compute_psnr_excl_top_rows(gt, r_l, mask, n_top=4),
            }))

            rec2d_rts, std2d_rts = kalman_rts_reconstruct_2d(ch0, mask, gate_outliers=gate)
            rec_rts_out = np.repeat(rec2d_rts[..., None], 3, axis=-1).astype(np.float32) if is_rgb else rec2d_rts.astype(np.float32)
            bucket["kalman_rts"].append((orig_idx, {
                "image": c["id"], "filename": c["filename"], "sequence": c["sequence"], "label": c["label"],
                **compute_metrics(gt, rec_rts_out, mask, std2d_rts.astype(np.float32)),
                "PSNR_excl_top4": compute_psnr_excl_top_rows(gt, rec_rts_out, mask, n_top=4),
            }))

            r_b, u_b = biharmonic_reconstruct(c["damaged"], mask, calibrate=False, gate_outliers=gate)
            bucket["biharmonic"].append((orig_idx, {
                "image": c["id"], "filename": c["filename"], "sequence": c["sequence"], "label": c["label"],
                **compute_metrics(gt, r_b, mask, u_b),
                "PSNR_excl_top4": compute_psnr_excl_top_rows(gt, r_b, mask, n_top=4),
            }))

            rec_rt, unc_rt, rt_info = routed_reconstruct(
                c["damaged"],
                mask,
                model=model,
                sigma_cal_factor=sf,
                device="cpu",
                tta=use_tta,
                conformal_cal=conformal_cal,
                conformal_mode="image_conformal",
                return_route=True,
                gate_outliers=gate,
            )
            if gate:
                bs = float(rt_info["bragg_score"])
                if bs > max_sicm_bragg:
                    max_sicm_bragg = bs
                if rt_info["route"] != "pconv_unet_unc":
                    sicm_false_routes += 1
            bucket["pconv_unet_unc"].append((orig_idx, {
                "image": c["id"], "filename": c["filename"], "sequence": c["sequence"], "label": c["label"],
                **compute_metrics(gt, rec_rt, mask, unc_rt),
                "PSNR_excl_top4": compute_psnr_excl_top_rows(gt, rec_rt, mask, n_top=4),
            }))

    return {
        "gated": rows_gated,
        "ungated": rows_ungated,
        "sicm_false_routes": sicm_false_routes,
        "max_sicm_bragg": max_sicm_bragg,
    }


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


def _save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    cols = list(rows[0].keys())
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def run_replay(device: str = "cpu", use_tta: bool = True, max_seconds: float = 600.0, refresh_csvs: bool = False) -> int:
    t0 = time.perf_counter()
    art = THIS_DIR / "artifacts"
    ckpt = THIS_DIR / "weights" / "pconv_unet_unc_best.pt"
    cal_path = art / "conformal_cal.json"
    if not cal_path.exists():
        raise FileNotFoundError(f"Missing required calibration artifact: {cal_path}")
    conformal_cal = json.loads(cal_path.read_text())

    # 1. Verify strictly sequence-disjoint split manifest
    split = json.loads((art / "split_manifest.json").read_text())
    s_tr = set(split["sequences_by_split"]["train"])
    s_va = set(split["sequences_by_split"]["val"])
    s_te = set(split["sequences_by_split"]["test"])
    assert not (s_tr & s_va) and not (s_tr & s_te) and not (s_va & s_te), "Sequence overlap detected!"

    print("====================================================================================")
    print("  CHALLENGE 1.2 (EPFL FILL THE GAPS) — ZERO-DEPENDENCY JUDGE REPLAY (PLAIN CPU)")
    print("====================================================================================")
    print(
        f"Split verified (0 sequence overlap): train={split['counts']['train']} ({len(s_tr)} seqs), "
        f"val={split['counts']['val']} ({len(s_va)} seqs), test={split['counts']['test']} ({len(s_te)} seqs), "
        f"total={split['total_images']} images (Zenodo 24306933, CC-BY-SA-4.0)."
    )

    # 2. Load trained compact checkpoint & held-out 160-case test pack
    model, ckpt_meta = load_pconv_checkpoint(str(ckpt), device=device)
    sf = float(ckpt_meta["sigma_cal_factor_tta" if use_tta else "sigma_cal_factor_notta"])
    ckpt_mb = ckpt.stat().st_size / 1e6
    pack_sha = ckpt_meta["config"].get("train_val_pack_sha256", "unrecorded")[:12]
    print(
        f"Loaded weights: {ckpt.name} ({ckpt_mb:.2f} MB fp16, {ckpt_meta['config']['n_params']:,} params, "
        f"version={ckpt_meta['config'].get('version', 'v1')}, trained on {ckpt_meta.get('gpu_name', 'unknown')}, "
        f"pack_sha256={pack_sha}, test_images_seen={ckpt_meta['config']['test_images_seen']}, "
        f"conformal={conformal_cal is not None}, tta={use_tta})."
    )

    cases = unpack_replay_test_cases(art / "replay_test_pack.npz")
    print(f"\n[1/3] Running LIVE {device.upper()} inference on {len(cases)} development test cases (32 test imgs x 5 masks)...")

    results: dict[str, list[dict]] = {}
    results_ungated: dict[str, list[dict]] = {}
    t_static = time.perf_counter()

    if device == "cpu":
        n_workers = max(1, min(10, os.cpu_count() or 1))
        # Dynamic 4-case chunks so workers load-balance cleanly with zero straggler tail
        indexed = list(enumerate(cases))
        chunks = [indexed[i : i + 4] for i in range(0, len(indexed), 4)]
        with ProcessPoolExecutor(
            max_workers=n_workers,
            mp_context=mp.get_context("spawn"),
            initializer=_init_cpu_worker,
            initargs=(str(ckpt), use_tta, conformal_cal, sf),
        ) as ex:
            shard_outs = list(ex.map(_run_cpu_chunk, chunks))

        # Reassemble in exact original case order
        n_cases = len(cases)
        for mkey in ("linear", "kalman_rts", "biharmonic", "pconv_unet_unc"):
            ord_g: list[dict | None] = [None] * n_cases
            ord_u: list[dict | None] = [None] * n_cases
            for so in shard_outs:
                for orig_idx, row in so["gated"][mkey]:
                    ord_g[orig_idx] = row
                for orig_idx, row in so["ungated"][mkey]:
                    ord_u[orig_idx] = row
            results[mkey] = [r for r in ord_g if r is not None]
            results_ungated[mkey] = [r for r in ord_u if r is not None]
        sicm_false_routes = sum(so["sicm_false_routes"] for so in shard_outs)
        max_sicm_bragg = max(so["max_sicm_bragg"] for so in shard_outs)
        dt_st = time.perf_counter() - t_static
        assert sicm_false_routes / len(cases) < 0.05, f"SICM false routing >= 5%: {sicm_false_routes}/{len(cases)}"
        print(
            f"  done all 4 live methods x 2 equal-footing regimes ({len(cases)} cases x 8 = {len(cases)*8} reconstructions) in {dt_st:.2f}s "
            f"({n_workers} CPU workers x 1 thread, dynamic chunks) | Bragg router SICM false-routes: {sicm_false_routes}/{len(cases)} "
            f"(max={max_sicm_bragg:.2f} < {BRAGG_ROUTE_THRESHOLD})"
        )
    else:
        _init_cpu_worker(str(ckpt), use_tta, conformal_cal, sf)
        so = _run_cpu_chunk(list(enumerate(cases)))
        for mkey in ("linear", "kalman_rts", "biharmonic", "pconv_unet_unc"):
            results[mkey] = [row for _, row in sorted(so["gated"][mkey], key=lambda x: x[0])]
            results_ungated[mkey] = [row for _, row in sorted(so["ungated"][mkey], key=lambda x: x[0])]
        sicm_false_routes = so["sicm_false_routes"]
        max_sicm_bragg = so["max_sicm_bragg"]
        dt_st = time.perf_counter() - t_static
        assert sicm_false_routes / len(cases) < 0.05, f"SICM false routing >= 5%: {sicm_false_routes}/{len(cases)}"
        print(
            f"  done all 4 live methods x 2 equal-footing regimes in {dt_st:.2f}s | Bragg router SICM false-routes: {sicm_false_routes}/{len(cases)} "
            f"(max={max_sicm_bragg:.2f} < {BRAGG_ROUTE_THRESHOLD})"
        )

    if refresh_csvs:
        for mkey in ("linear", "biharmonic", "kalman_rts", "pconv_unet_unc"):
            _save_csv(art / f"evaluation_{mkey}.csv", results[mkey])
            _save_csv(art / f"evaluation_{mkey}_ungated.csv", results_ungated[mkey])
        print("  [refresh-csvs] Wrote equal-footing gated + ungated unclipped evaluation CSVs.")

    # Assert live static headline means and cov90>=0.90 counts match committed CSVs (both equal-footing regimes)
    assert_metrics = ("PSNR", "PSNR_excl_top4", "full_PSNR", "SSIM", "spectrum_error", "uncertainty_vs_error_Pearson", "coverage_90")
    max_static_diff = 0.0
    for regime_tag, res_dict, suf in (("gated", results, ""), ("ungated", results_ungated, "_ungated")):
        for mkey in ("linear", "biharmonic", "kalman_rts", "pconv_unet_unc"):
            csv_p = art / f"evaluation_{mkey}{suf}.csv"
            if not csv_p.exists():
                raise FileNotFoundError(f"Missing committed headline CSV for live assertion: {csv_p}")
            ref_rows = _load_csv_floats(csv_p)
            live_rows = res_dict[mkey]
            assert len(live_rows) == len(ref_rows), f"Row count mismatch for {mkey}({regime_tag}): {len(live_rows)} vs {len(ref_rows)}"
            for mk in assert_metrics:
                v_live = float(np.mean([r[mk] for r in live_rows]))
                v_ref = float(np.mean([r[mk] for r in ref_rows]))
                diff = abs(v_live - v_ref)
                if diff > max_static_diff:
                    max_static_diff = diff
                assert diff <= 1e-3, f"Live vs committed CSV mismatch for {mkey}({regime_tag}).{mk}: live={v_live:.6f} vs ref={v_ref:.6f} (diff={diff:.6f} > 1e-3)"
            c_live = coverage_summary([r["coverage_90"] for r in live_rows])["n_ge_90"]
            c_ref = coverage_summary([r["coverage_90"] for r in ref_rows])["n_ge_90"]
            assert c_live == c_ref, f"Live vs committed cov90>=0.90 count mismatch for {mkey}({regime_tag}): live={c_live} vs ref={c_ref}"
    print(f"  Live vs committed CSV assertions PASSED (4 methods x 2 equal-footing regimes x {len(assert_metrics)} metrics max|diff|={max_static_diff:.2e} <= 1e-3)")

    # Equal-footing tables (BOTH ungated AND shared outlier-gated)
    for reg_title, reg_res in (
        ("EQUAL-FOOTING UNGATED (gate_outliers=False on ALL 4 methods, unclipped)", results_ungated),
        ("EQUAL-FOOTING SHARED-GATED (gate_outliers=True on ALL 4 methods, unclipped)", results),
    ):
        print(f"\n--- {reg_title} (160 Cases = 32 Development Test Images x 5 Mask Families) ---")
        hdr = f"{'Method':17s} | {'PSNR':>6s} | {'-r0..3':>6s} | {'FullP':>6s} | {'SSIM':>6s} | {'SpecErr':>7s} | {'Unc r':>6s} | {'cov90 mean [min/p10/med/max] (>=.90)':>36s}"
        print(hdr)
        print("-" * len(hdr))
        for name, rows in [
            ("linear", reg_res["linear"]),
            ("biharmonic", reg_res["biharmonic"]),
            ("kalman_rts", reg_res["kalman_rts"]),
            ("pconv_v2_conf", reg_res["pconv_unet_unc"]),
        ]:
            cs = coverage_summary([r["coverage_90"] for r in rows])
            p_ex = float(np.mean([r.get("PSNR_excl_top4", float("nan")) for r in rows]))
            print(
                f"{name:17s} | {np.mean([r['PSNR'] for r in rows]):6.2f} | "
                f"{p_ex:6.2f} | "
                f"{np.mean([r['full_PSNR'] for r in rows]):6.2f} | "
                f"{np.mean([r['SSIM'] for r in rows]):6.4f} | "
                f"{np.mean([r['spectrum_error'] for r in rows]):7.4f} | "
                f"{np.mean([r['uncertainty_vs_error_Pearson'] for r in rows]):6.4f} | "
                f"{cs['mean']:5.3f} [{cs['min']:.3f}/{cs['p10']:.3f}/{cs['median']:.3f}/{cs['max']:.3f}] ({cs['n_ge_90']:3d}/{cs['n']})"
            )

    # Load committed extra uncertainty/V1 baselines for reference
    extras = {}
    for ename in ("biharmonic_cal", "pconv_v1", "pconv_v2_marginal", "pconv_mc_drop"):
        ep = art / f"evaluation_{ename}.csv"
        if not ep.exists():
            raise FileNotFoundError(f"Missing required baseline CSV: {ep}")
        extras[ename] = _load_csv_floats(ep)

    # Paired per-case, image-clustered (32 imgs), and sequence-clustered (7 seqs) 95% CIs
    print("\n--- PAIRED BOOTSTRAP 95% CIs (5,000 resamples, n=160): PConv-UNet-Unc V2 vs Baselines ---")
    p_rows = results["pconv_unet_unc"]
    img_cl = [r["filename"] for r in p_rows]
    seq_cl = [r["sequence"] for r in p_rows]
    for bname in ("linear", "biharmonic", "kalman_rts"):
        b_rows = results[bname]
        ci_img = clustered_bootstrap_ci([r["PSNR"] for r in p_rows], [r["PSNR"] for r in b_rows], img_cl, higher_is_better=True)
        ci_seq = clustered_bootstrap_ci([r["PSNR"] for r in p_rows], [r["PSNR"] for r in b_rows], seq_cl, higher_is_better=True)
        ci_sp = paired_bootstrap_ci([r["spectrum_error"] for r in p_rows], [r["spectrum_error"] for r in b_rows], higher_is_better=False)
        print(
            f"  vs {bname:11s}: dPSNR={ci_img['mean_diff']:+.2f} dB | img-CI [{ci_img['ci95_lo']:+.2f}, {ci_img['ci95_hi']:+.2f}] "
            f"| seq-CI [{ci_seq['ci95_lo']:+.2f}, {ci_seq['ci95_hi']:+.2f}] (wins {ci_img['wins']}/{ci_img['n']}) | dSpec={ci_sp['mean_diff']:+.4f}"
        )

    # Per-pattern PSNR & u_r breakdown
    print("\n--- PER-PATTERN DEVELOPMENT TEST PSNR & UNCERTAINTY r (32 Development Test Images per Pattern) ---")
    recipes = ["undersampled_2x", "undersampled_4x", "random_rows_50", "random_rows_75", "line_gaps"]
    print(f"{'Pattern':16s} | {'Lin':>6s} | {'Bih':>6s} | {'RTS':>6s} | {'PConv2':>6s} | {'u_r(P2)':>7s} | {'u_r(Bcal)':>9s} | {'cov90>=.90':>10s}")
    for rec_name in recipes:
        sub = {m: [r for r in results[m] if r["label"] == rec_name] for m in ("linear", "biharmonic", "kalman_rts", "pconv_unet_unc")}
        bcal_ur = (
            float(np.mean([r["uncertainty_vs_error_Pearson"] for r in extras["biharmonic_cal"] if r["label"] == rec_name]))
            if "biharmonic_cal" in extras
            else float("nan")
        )
        cs_r = coverage_summary([r["coverage_90"] for r in sub["pconv_unet_unc"]])
        print(
            f"{rec_name:16s} | {np.mean([r['PSNR'] for r in sub['linear']]):6.2f} | "
            f"{np.mean([r['PSNR'] for r in sub['biharmonic']]):6.2f} | "
            f"{np.mean([r['PSNR'] for r in sub['kalman_rts']]):6.2f} | "
            f"{np.mean([r['PSNR'] for r in sub['pconv_unet_unc']]):6.2f} | "
            f"{np.mean([r['uncertainty_vs_error_Pearson'] for r in sub['pconv_unet_unc']]):7.4f} | "
            f"{bcal_ur:9.4f} | {cs_r['n_ge_90']:2d}/{cs_r['n']:2d} ({cs_r['frac_ge_90']*100:4.1f}%)"
        )

    # 3. Held-out Causal Adaptive Line-Skipping + CUTE-MRI Verification
    if device == "cpu":
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    print("\n[2/3] Verifying Development-Test Causal Adaptive Skipping & CUTE-MRI Precision Stopping (spot-checked live + full CSVs)...")
    adapt_params = json.loads((art / "adaptive_params.json").read_text())["best_params"]
    adapt_pack = np.load(art / "replay_adaptive_pack.npz")
    sf_notta = float(ckpt_meta["sigma_cal_factor_notta"])
    seq0_frames = adapt_pack["seq_2020_06_04"][:4].astype(np.float64)
    prev_r, prev_pr, prev_u = None, None, None
    live_psnrs = []
    for t, gt in enumerate(seq0_frames):
        m_u = make_fixed_uniform_mask(gt.shape[:2], 0.50)
        m_a = m_u.copy() if t == 0 else select_next_frame_skip_mask(prev_r, prev_u, prev_pr, skip_fraction=0.50, params=adapt_params)
        assert int(m_a.sum()) == int(m_u.sum()), "Adaptive budget mismatch!"
        ra, ua = pconv_reconstruct(np.where(m_a, 0.0, gt), m_a, model, sigma_cal_factor=sf_notta, device=device, tta=False)
        if t >= 1:
            live_psnrs.append(compute_metrics(gt, ra, m_a, ua)["full_PSNR"])
        prev_pr, prev_r, prev_u = prev_r, ra.astype(np.float64), ua.astype(np.float64)

    for pct in (50, 75):
        frows = _load_csv_floats(art / f"adaptive_frames_skip{pct}.csv")
        if pct == 50:
            csv_first3 = [r["adaptive_full_PSNR"] for r in frows[:3]]
            max_err = max(abs(a - b) for a, b in zip(live_psnrs, csv_first3))
            assert max_err < 1e-2, f"Live adaptive replay mismatch: {max_err}"
            print(f"  Live causal replay verification (seq_2020_06_04 t=1..3, skip 50%): max |diff| vs CSV = {max_err:.2e} dB (within 1e-2 dB tolerance)")
        seq_cl_f = [r["sequence"] for r in frows]
        print(f"  Skip {pct}% ({len(frows)} development predicted frames across 3 test sequences):")
        for base in ("fixed_uniform", "staggered_uniform", "random_rows"):
            ci_f = paired_bootstrap_ci([r["adaptive_full_PSNR"] for r in frows], [r[f"{base}_full_PSNR"] for r in frows], higher_is_better=True)
            ci_s = clustered_bootstrap_ci([r["adaptive_full_PSNR"] for r in frows], [r[f"{base}_full_PSNR"] for r in frows], seq_cl_f, higher_is_better=True)
            print(
                f"    Adaptive vs {base:17s}: dPSNR={ci_f['mean_diff']:+.2f} dB | "
                f"frame-CI [{ci_f['ci95_lo']:+.2f}, {ci_f['ci95_hi']:+.2f}] | "
                f"range across 3 seqs [{ci_s['ci95_lo']:+.2f}, {ci_s['ci95_hi']:+.2f}] (wins {ci_f['wins']}/{ci_f['n']})"
            )

    cute_csv = art / "cute_mri_frames.csv"
    if not cute_csv.exists():
        raise FileNotFoundError(f"Missing required CUTE-MRI CSV: {cute_csv}")
    if "cute_mri" not in conformal_cal:
        raise KeyError(f"Missing required 'cute_mri' block in {cal_path}")
    crows = _load_csv_floats(cute_csv)
    cute_cfg = conformal_cal["cute_mri"]
    # Live 2-frame CUTE-MRI spot check on seq_2020_06_04
    pr_c, ppr_c, pu_c = None, None, None
    live_c = []
    for t, gt in enumerate(seq0_frames[:3]):
        out_c = run_cute_mri_precision_stop(
            gt, model=model, sigma_cal_factor=sf_notta, conformal_cal=conformal_cal,
            lambda_cute=float(cute_cfg["lambda_cute"]), target_rel_width=float(cute_cfg["target_rel_width"]),
            prev_rec=pr_c, prev_unc=pu_c, prev_prev_rec=ppr_c, adaptive_params=adapt_params,
            init_keep_frac=float(cute_cfg["init_keep_frac"]), step_keep_frac=float(cute_cfg["step_keep_frac"]),
            max_keep_frac=float(cute_cfg["max_keep_frac"]), device=device, tta=False,
        )
        if t >= 1:
            live_c.append(compute_metrics(gt, out_c["rec"], out_c["mask"], out_c["unc"])["full_PSNR"])
        ppr_c, pr_c, pu_c = pr_c, out_c["rec"].astype(np.float64), out_c["unc"].astype(np.float64)
    c_err = max(abs(a - b) for a, b in zip(live_c, [r["cute_mri_full_PSNR"] for r in crows[:2]]))
    assert c_err < 1e-2, f"Live CUTE-MRI replay mismatch: {c_err}"
    seq_cl_c = [r["sequence"] for r in crows]
    cs_c = coverage_summary([r["cute_mri_coverage_90"] for r in crows])
    n_cap_c = int(sum(float(r["keep_frac"]) >= float(cute_cfg["max_keep_frac"]) - 1e-6 for r in crows))
    print(
        f"  CUTE-MRI Precision Stopping (live spot max|diff|={c_err:.2e} dB within 1e-2 dB | mean skip={np.mean([r['skip_frac'] for r in crows])*100:.1f}% | "
        f"cap70={n_cap_c}/{len(crows)} | cov90={cs_c['mean']:.3f}, >=0.90: {cs_c['n_ge_90']}/{cs_c['n']}):"
    )
    for base in ("fixed_uniform", "staggered_uniform", "random_rows"):
        ci_f = paired_bootstrap_ci([r["cute_mri_full_PSNR"] for r in crows], [r[f"{base}_full_PSNR"] for r in crows], higher_is_better=True)
        ci_s = clustered_bootstrap_ci([r["cute_mri_full_PSNR"] for r in crows], [r[f"{base}_full_PSNR"] for r in crows], seq_cl_c, higher_is_better=True)
        print(
            f"    CUTE-MRI vs {base:17s}: dPSNR={ci_f['mean_diff']:+.2f} dB | "
            f"frame-CI [{ci_f['ci95_lo']:+.2f}, {ci_f['ci95_hi']:+.2f}] | "
            f"range across 3 seqs [{ci_s['ci95_lo']:+.2f}, {ci_s['ci95_hi']:+.2f}] (wins {ci_f['wins']}/{ci_f['n']})"
        )

    # 3b. Live Single-Sweep Online Variable-Spacing + Audit Lines + Puglisi Static Mask Verification
    ss_params_path = art / "single_sweep_params.json"
    if not ss_params_path.exists():
        raise FileNotFoundError(f"Missing required Wave 4 single-sweep params: {ss_params_path}")
    ss_params = json.loads(ss_params_path.read_text())
    assert int(ss_params.get("test_images_seen", -1)) == 0, "single_sweep_params.json leaked test images!"
    pug_cfg = ss_params["puglisi_static"]
    hyb_cfg = ss_params["single_sweep_hybrid"]
    n_aud = int(ss_params["audit_config"]["n_audit"])
    fusion_cfg = conformal_cal["fusion"]

    pr_h, ppr_h, pu_h = None, None, None
    pr_a, ppr_a, pu_a = None, None, None
    rng_aud_live = np.random.default_rng(8100 + 50 * 10 + 0)
    live_pug, live_hyb, live_aud_best, live_aud_lam = [], [], [], []
    m_pug0 = make_puglisi_static_mask(seq0_frames[0].shape[:2], 0.50, pug_cfg)
    for t, gt in enumerate(seq0_frames):
        m_u0 = make_fixed_uniform_mask(gt.shape[:2], 0.50)
        assert int(m_pug0.sum()) == int(m_u0.sum()), "Puglisi budget mismatch!"
        out_h = run_single_sweep_scan(
            gt, skip_fraction=0.50,
            prev_rec=pr_h if t > 0 else None, prev_unc=pu_h if t > 0 else None, prev_prev_rec=ppr_h if t > 0 else None,
            adaptive_params=adapt_params, sweep_params=hyb_cfg, n_audit=0,
        )
        assert out_h["revisits"] == 0 and int(out_h["mask_full"].sum()) == int(m_u0.sum())
        rh, uh = pconv_reconstruct(np.where(out_h["mask_full"], 0.0, gt), out_h["mask_full"], model, sigma_cal_factor=sf_notta, device=device, tta=False)
        ppr_h, pr_h, pu_h = pr_h, rh.astype(np.float64), uh.astype(np.float64)

        out_a = run_single_sweep_scan(
            gt, skip_fraction=0.50,
            prev_rec=pr_a if t > 0 else None, prev_unc=pu_a if t > 0 else None, prev_prev_rec=ppr_a if t > 0 else None,
            adaptive_params=adapt_params, sweep_params=hyb_cfg, n_audit=n_aud, rng_audit=rng_aud_live,
        )
        assert out_a["revisits"] == 0 and int(out_a["mask_full"].sum()) == int(m_u0.sum())
        dmg_p = np.where(out_a["mask_plan"], 0.0, gt)
        rc_a, pcs_a, rtm_a, rts_a, ec_a, em_a, g_a = pconv_gated_forward_2d(
            model, dmg_p, out_a["mask_plan"], device=device, sigma_cal_factor=1.0, tta=False, gate_outliers=True
        )
        ru_a = fuse_uncertainty_2d(
            ec_a, em_a, rc_a, pcs_a, rtm_a, rts_a,
            fusion_cfg=fusion_cfg, pattern="random_rows_50", orig_mask=out_a["mask_plan"], gated_rows=g_a, orig_ch=dmg_p,
        )
        cert_a = certify_audit_lines_2d(gt, rc_a, ru_a, out_a["mask_plan"], out_a["audit_rows"], alpha=0.10, target_pix_cov=0.90)
        assert cert_a["certified"], "Audit line certificate unexpectedly failed!"
        rb_a, ub_a = pconv_reconstruct(np.where(out_a["mask_full"], 0.0, gt), out_a["mask_full"], model, sigma_cal_factor=sf_notta, device=device, tta=False)
        ppr_a, pr_a, pu_a = pr_a, rb_a.astype(np.float64), ub_a.astype(np.float64)

        if t >= 1:
            rp, up = pconv_reconstruct(np.where(m_pug0, 0.0, gt), m_pug0, model, sigma_cal_factor=sf_notta, device=device, tta=False)
            live_pug.append(compute_metrics(gt, rp, m_pug0, up)["full_PSNR"])
            live_hyb.append(compute_metrics(gt, rh, out_h["mask_full"], uh)["full_PSNR"])
            live_aud_best.append(compute_metrics(gt, rb_a, out_a["mask_full"], ub_a)["full_PSNR"])
            live_aud_lam.append(float(cert_a["lambda_cert"]))

    for pct in (50, 75):
        ss_csv = art / f"single_sweep_frames_skip{pct}.csv"
        if not ss_csv.exists():
            raise FileNotFoundError(f"Missing required Single-Sweep CSV: {ss_csv}")
        srows = _load_csv_floats(ss_csv)
        assert all(int(r["revisits_hybrid"]) == 0 and int(r["revisits_audit"]) == 0 for r in srows), "Revisit > 0 in CSV!"
        if pct == 50:
            err_pug = max(abs(a - b) for a, b in zip(live_pug, [r["puglisi_static_full_PSNR"] for r in srows[:3]]))
            err_hyb = max(abs(a - b) for a, b in zip(live_hyb, [r["single_sweep_hybrid_full_PSNR"] for r in srows[:3]]))
            err_aud = max(abs(a - b) for a, b in zip(live_aud_best, [r["single_sweep_audit_best_full_PSNR"] for r in srows[:3]]))
            err_lam = max(abs(a - b) for a, b in zip(live_aud_lam, [r["audit_lambda_cert"] for r in srows[:3]]))
            assert max(err_pug, err_hyb, err_aud) < 1e-2, f"Live single-sweep mismatch: pug={err_pug}, hyb={err_hyb}, aud={err_aud}"
            assert err_lam < 1e-2, f"Live audit lambda mismatch: {err_lam}"
            print(
                f"  Live Single-Sweep + Audit + Puglisi-heuristic spot check (3/45 frames: seq_2020_06_04 t=1..3, skip 50%, revisits=0; rest from CSVs): "
                f"max|diff| pug={err_pug:.2e}, hyb={err_hyb:.2e}, aud={err_aud:.2e} dB, lam={err_lam:.2e} (within 1e-2 tolerance)"
            )
        n_cert = int(sum(int(r["audit_certified"]) for r in srows))
        emp_cov = float(np.mean([r["audit_emp_pix_cov"] for r in srows]))
        true_pix = float(np.mean([r["audit_unmeas_true_pix_cov"] for r in srows]))
        true_line = float(np.mean([r["audit_unmeas_true_line_cov"] for r in srows]))
        n_ge90_p = int(sum(float(r["audit_unmeas_true_pix_cov"]) >= 0.90 for r in srows))
        w_rat = float(np.mean([r["audit_width_ratio_vs_val"] for r in srows]))
        hyb_m = float(np.mean([r["single_sweep_hybrid_full_PSNR"] for r in srows]))
        aud_m = float(np.mean([r["single_sweep_audit_best_full_PSNR"] for r in srows]))
        aud_c = float(np.mean([r["single_sweep_audit_cert_full_PSNR"] for r in srows]))
        pug_m = float(np.mean([r["puglisi_static_full_PSNR"] for r in srows]))
        fix_m = float(np.mean([r["fixed_uniform_full_PSNR"] for r in srows]))
        stg_m = float(np.mean([r["staggered_uniform_full_PSNR"] for r in srows]))
        prv_m = float(np.mean([r["prev_frame_adaptive_full_PSNR"] for r in srows]))
        ci_p = paired_bootstrap_ci([r["single_sweep_hybrid_full_PSNR"] for r in srows], [r["puglisi_static_full_PSNR"] for r in srows], higher_is_better=True)
        ci_f = paired_bootstrap_ci([r["single_sweep_hybrid_full_PSNR"] for r in srows], [r["fixed_uniform_full_PSNR"] for r in srows], higher_is_better=True)
        ci_s = paired_bootstrap_ci([r["single_sweep_hybrid_full_PSNR"] for r in srows], [r["staggered_uniform_full_PSNR"] for r in srows], higher_is_better=True)
        ci_pr = paired_bootstrap_ci([r["single_sweep_hybrid_full_PSNR"] for r in srows], [r["prev_frame_adaptive_full_PSNR"] for r in srows], higher_is_better=True)
        print(
            f"  Single-Sweep Skip {pct}% (revisits=0, 45 frames from CSV): Hybrid={hyb_m:.2f} dB | AuditBest={aud_m:.2f} (Cert={aud_c:.2f}) | "
            f"PrevFrame={prv_m:.2f} | Staggered={stg_m:.2f} | Fixed={fix_m:.2f} | PuglisiHeur={pug_m:.2f} dB"
        )
        print(
            f"    Hybrid vs Staggered: {ci_s['mean_diff']:+.2f} dB (wins {ci_s['wins']}/45) | "
            f"vs Fixed: {ci_f['mean_diff']:+.2f} dB (wins {ci_f['wins']}/45) | "
            f"vs PuglisiHeur: {ci_p['mean_diff']:+.2f} dB (wins {ci_p['wins']}/45) | "
            f"vs PrevFrame: {ci_pr['mean_diff']:+.2f} dB (wins {ci_pr['wins']}/45)"
        )
        print(
            f"    Audit Lines (n={n_aud}, no offline cal for lam; Val-fitted fusion; covers rec_cert): "
            f"certComputed={n_cert}/45 | trueLineCov={true_line:.3f} (target 0.909) | "
            f"truePixCov={true_pix:.3f} (>=.90: {n_ge90_p}/45, emp={emp_cov:.3f}) | widthRatio={w_rat:.2f}x"
        )

    # 4. Live Synthetic STEM Periodic-Lattice Sanity Check + Bragg Router Verification
    print("\n[3/3] Live Synthetic Periodic Hexagonal STEM Sanity Check + Bragg Router:")
    yy, xx = np.mgrid[0:256, 0:256]
    k1 = 2.0 * np.pi / 16.0
    th = np.deg2rad(15.0)
    u = np.cos(th) * xx + np.sin(th) * yy
    v = -np.sin(th) * xx + np.cos(th) * yy
    lat = np.cos(k1 * u) + np.cos(k1 * (0.5 * u + np.sqrt(3.0) / 2.0 * v)) + np.cos(k1 * (-0.5 * u + np.sqrt(3.0) / 2.0 * v))
    env = 1.0 + 0.15 * np.sin(2.0 * np.pi * xx / 256.0) * np.cos(2.0 * np.pi * yy / 256.0)
    stem_gt = np.clip((lat * env + 3.0) * 8000.0 + np.random.default_rng(7).normal(0, 350, (256, 256)), 0, 65535)
    rng_m = np.random.default_rng(42)
    m_r50 = np.zeros((256, 256), dtype=bool); m_r50[rng_m.choice(256, 128, replace=False), :] = True
    dmg_s = np.where(m_r50, 0.0, stem_gt)
    rec_rt, unc_rt, rt_info = routed_reconstruct(
        dmg_s, m_r50, model, sigma_cal_factor=sf, device=device, tta=True, conformal_cal=conformal_cal, return_route=True
    )
    assert rt_info["route"] == "stem_bragg_pocs", f"Bragg router failed to route STEM: {rt_info}"
    for tag, (rec_s, unc_s) in [
        ("Linear", linear_reconstruct(dmg_s, m_r50)),
        ("Biharmonic", biharmonic_reconstruct(dmg_s, m_r50, calibrate=False)),
        ("Routed (Bragg)", (rec_rt, unc_rt)),
    ]:
        ms = compute_metrics(stem_gt, rec_s, m_r50, unc_s)
        print(
            f"  random_rows_50 (Bragg={rt_info['bragg_score']:.1f}, route={rt_info['route']}) {tag:15s}: PSNR={ms['PSNR']:6.2f} dB | "
            f"SSIM={ms['SSIM']:.4f} | spec={ms['spectrum_error']:.4f} | "
            f"u_r={ms['uncertainty_vs_error_Pearson']:+.3f} | cov90={ms['coverage_90']:.3f}"
        )

    elapsed = time.perf_counter() - t0
    if elapsed > 120.0:
        print(f"[WARN] Replay exceeded 120s soft target ({elapsed:.2f}s); contract limit is <= 600s.", flush=True)
    if max_seconds > 0 and elapsed > max_seconds:
        raise RuntimeError(f"Replay exceeded time budget: {elapsed:.2f}s > {max_seconds:.1f}s")
    budget_note = f"enforced budget <= {max_seconds:.0f}s" if max_seconds > 0 else "budget check disabled"
    print(f"\n[REPLAY COMPLETE] All checks passed in {elapsed:.2f}s on {device.upper()} ({budget_note}). Exit 0.")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--replay", action="store_true", required=True, help="Run full zero-dependency CPU replay")
    ap.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--max-seconds", type=float, default=600.0, help="Enforced replay wall-time budget in seconds (0 disables)")
    ap.add_argument("--refresh-csvs", action="store_true", help="Regenerate committed equal-footing evaluation CSVs")
    args = ap.parse_args(argv)
    return run_replay(device=args.device, use_tta=not args.no_tta, max_seconds=args.max_seconds, refresh_csvs=args.refresh_csvs)


if __name__ == "__main__":
    raise SystemExit(main())
