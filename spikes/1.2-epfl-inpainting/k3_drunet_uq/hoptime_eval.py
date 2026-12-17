#!/usr/bin/env python3
"""Slope-weighted hop-time study for predict-to-omit 2D hopping-mode SICM (post-hoc, held-out 45 frames).

The committed comparison (`../predict_to_omit/RESULTS.md`) matches strategies on the number of measured
pixels (hops). In hopping mode the time of one hop grows with the backstep (retract) height, and a
backstep that follows the local surface slope costs more on cell edges than on flat glass. This script
replaces "equal hops" with a slope-weighted time model and asks how much of the adaptive-scan gain remains.

Time model (fixed before any result was seen):
  t_hop(p) = t_base * (1 + c * g(p)),   g = |grad z_s| / mean_frame(|grad z_s|)
  z_s = gaussian_filter(z, 1 px) of the ground-truth frame (pixel noise on glass is not topography);
  |grad| by central differences (np.gradient). g has frame mean 1, so c is the extra hop time at a pixel of
  average slope, in units of t_base. Full-raster time = N * t_base * (1 + c); a strategy measuring set M has
  time fraction tau = (|M| + c * sum_M g) / (N * (1 + c)). c = 0 is the committed equal-hop comparison.
  Sensitivity: the same with the raw (unsmoothed) gradient. Ground truth is used for the cost only; no
  planner sees it (the planners are the committed, unchanged functions).

Strategies (committed planners and solvers, frozen constants from val_killtest_summary.json):
  uniform_2d_grid_fp, single_sweep_hybrid_pc (the committed 1D baseline, PConv-V2 solver),
  single_sweep_hybrid_fp (same 1D planner, Fast-Physics solver), mode1_hybrid_fp (0 revisits),
  mode2_scout_zoom_fp (1 revisit pass).
Each strategy is run causally over each held-out sequence (t = 0 warm-up, 15 scored frames) at every
keep fraction in KEEPS. At keep 0.50 and 0.25 every PSNR is asserted equal to the committed
heldout_frames_keep{50,25}.csv. Other keep fractions use the same frozen constants, which were validated
only at 0.50 and 0.25. The 1D planners measure whole rows, so off those two budgets their hop count can be up
to one row (W pixels) below the target; the time model always uses the actual hop count.

Writes hoptime_per_frame.csv and hoptime_results.json next to this script (aggregates by the stdlib replay).
Usage: OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python hoptime_eval.py --workers 4
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SPIKE = HERE.parent
PTO = SPIKE / "predict_to_omit"
for p in (str(SPIKE), str(PTO), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

KEEPS = (0.0625, 0.07, 0.08, 0.10, 0.125, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70)
STRATS = ("uniform_2d_grid_fp", "single_sweep_hybrid_pc", "single_sweep_hybrid_fp", "mode1_hybrid_fp",
          "mode2_scout_zoom_fp")
SMOOTH_SIGMA = 1.0
OUT_CSV = "hoptime_per_frame.csv"
OUT_JSON = "hoptime_results.json"


def slope_maps(gt: np.ndarray) -> dict:
    from scipy.ndimage import gaussian_filter
    out = {}
    for name, z in (("smooth", gaussian_filter(gt, SMOOTH_SIGMA)), ("raw", gt)):
        gy, gx = np.gradient(z)
        g = np.hypot(gy, gx)
        out[name] = g / g.mean()
    return out


def _worker(task):
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[v] = "1"
    import torch
    torch.set_num_threads(1)
    from method import DEFAULT_SINGLE_SWEEP_PARAMS, run_single_sweep_scan
    from metrics_utils import compute_metrics
    from pconv_model import load_pconv_checkpoint
    from planners_2d import exact_hop_budget, make_uniform_2d_grid_mask, run_mode1_online_2d_scan, run_mode2_scout_zoom_scan
    from solvers_2d import reconstruct_fast_physics_2d, reconstruct_pconv_v2_fair

    seq_name, filenames, frames, keep, mode1_params, adapt_params, ckpt = task
    model, meta = load_pconv_checkpoint(ckpt, device="cpu")
    sf = float(meta["sigma_cal_factor_notta"])
    H, W = frames.shape[1:]
    n_hops = exact_hop_budget((H, W), keep)
    m_2d = make_uniform_2d_grid_mask((H, W), keep)
    st_pc, st_fp, st_m1 = (None, None, None), (None, None, None), (None, None)
    rows = []
    for t in range(len(frames)):
        gt = frames[t].astype(np.float64)
        pr, ppr, pu = st_pc
        m_pc = run_single_sweep_scan(gt, 1.0 - keep, prev_rec=pr if t else None, prev_unc=pu if t else None,
                                     prev_prev_rec=ppr if t else None, adaptive_params=adapt_params,
                                     sweep_params=DEFAULT_SINGLE_SWEEP_PARAMS, n_audit=0)["mask_full"]
        pr2, ppr2, pu2 = st_fp
        m_fp = run_single_sweep_scan(gt, 1.0 - keep, prev_rec=pr2 if t else None, prev_unc=pu2 if t else None,
                                     prev_prev_rec=ppr2 if t else None, adaptive_params=adapt_params,
                                     sweep_params=DEFAULT_SINGLE_SWEEP_PARAMS, n_audit=0)["mask_full"]
        pm, ppm = st_m1
        m_m1 = run_mode1_online_2d_scan(gt, keep_frac=keep, prev_rec=pm if t else None, prev_prev_rec=ppm if t else None,
                                        params=mode1_params, n_audit=0)["mask_full"]
        rec_fp, unc_fp = reconstruct_fast_physics_2d(gt, m_fp, gate_outliers=True)
        st_fp = (rec_fp, pr2, unc_fp)
        rec_pc, unc_pc = reconstruct_pconv_v2_fair(gt, m_pc, model, sf, device="cpu", tta=False)
        st_pc = (rec_pc, pr, unc_pc)
        rec_m1, _ = reconstruct_fast_physics_2d(gt, m_m1, gate_outliers=False)
        st_m1 = (rec_m1, pm)
        if t == 0:
            continue
        m_m2 = run_mode2_scout_zoom_scan(gt, keep_frac=keep, n_audit=0)["mask_full"]
        rec_u2d, _ = reconstruct_fast_physics_2d(gt, m_2d, gate_outliers=False)
        rec_m2, _ = reconstruct_fast_physics_2d(gt, m_m2, gate_outliers=False)
        g = slope_maps(gt)
        for name, mk, rc in (("uniform_2d_grid_fp", m_2d, rec_u2d), ("single_sweep_hybrid_pc", m_pc, rec_pc),
                             ("single_sweep_hybrid_fp", m_fp, rec_fp), ("mode1_hybrid_fp", m_m1, rec_m1),
                             ("mode2_scout_zoom_fp", m_m2, rec_m2)):
            meas = ~mk
            n = int(meas.sum())
            # whole-row 1D planners can only hit multiples of W; elsewhere the budget is exact
            row_slack = W if (name.startswith("single_sweep") and keep not in (0.5, 0.25)) else 1
            if abs(n - n_hops) >= row_slack:
                raise RuntimeError(f"budget mismatch {name} {seq_name} t={t} keep={keep}: {n} != {n_hops}")
            mt = compute_metrics(gt, rc, mk)
            rows.append({"sequence": seq_name, "frame_idx": t, "filename": filenames[t], "keep": repr(keep),
                         "strategy": name, "H": H, "W": W, "n_target": n_hops, "n_hops": n,
                         "sum_g_smooth": repr(float(g["smooth"][meas].sum())),
                         "sum_g_raw": repr(float(g["raw"][meas].sum())),
                         "psnr": repr(mt["full_PSNR"]), "mse": repr(mt["full_MSE"]), "ssim": repr(mt["full_SSIM"])})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    assert a.workers <= 4
    t0 = time.time()
    val = json.loads((PTO / "artifacts" / "val_killtest_summary.json").read_text())
    assert int(val["test_images_seen"]) == 0 and bool(val["val_pass_bar"]["passed"])
    mode1_params = val["frozen_constants"]["mode1_params"]
    adapt = json.loads((SPIKE / "artifacts" / "adaptive_params.json").read_text())["best_params"]
    pack = np.load(SPIKE / "artifacts" / "replay_adaptive_pack.npz")
    meta = json.loads(str(pack["meta_json"]))
    ckpt = str(SPIKE / "weights" / "pconv_unet_unc_best.pt")
    tasks = [(s, meta[s]["filenames"], pack[s].astype(np.float64), k, mode1_params, adapt, ckpt)
             for k in KEEPS for s in meta]
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i, r in enumerate(ex.map(_worker, tasks)):
            rows.extend(r)
            print(f"{i + 1}/{len(tasks)} sequence x keep runs done ({time.time() - t0:.0f}s)", flush=True)
    order = {s: i for i, s in enumerate(STRATS)}
    rows.sort(key=lambda r: (float(r["keep"]), r["sequence"], int(r["frame_idx"]), order[r["strategy"]]))
    with open(HERE / OUT_CSV, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    import replay_k3_drunet_uq as R
    agg = R.hoptime_aggregate(R.load_hop_rows(HERE / OUT_CSV))
    import scipy
    import torch
    header = {"keeps": list(KEEPS), "strategies": list(STRATS), "c_values": R.C_VALUES, "smooth_sigma_px": SMOOTH_SIGMA,
              "time_model": "t_hop = t_base * (1 + c * g), g = |grad z_s| / frame mean; tau = (n + c*sum_M g) / (N (1 + c))",
              "n_frames": len({(r["sequence"], r["frame_idx"]) for r in rows}), "numpy": np.__version__,
              "scipy": scipy.__version__, "torch": torch.__version__, "python": sys.version.split()[0],
              "workers": a.workers, "seconds": round(time.time() - t0, 1)}
    (HERE / OUT_JSON).write_text(json.dumps({"header": header, "aggregates": agg}, indent=1) + "\n")
    print(json.dumps(agg["summary_lines"], indent=1))
    print(f"done in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
