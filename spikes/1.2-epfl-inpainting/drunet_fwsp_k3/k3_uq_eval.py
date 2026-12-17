#!/usr/bin/env python3
"""Strict K=3 calibrated-uncertainty evaluation on the same 2,950 out-of-fold cases (Challenge 1.2).

Adds probabilistic rows to the K=3 table in `RESULTS_K3.md`, on exactly the same cases
(590 images x 5 official `scar.py` masks, seed = 42 + gidx*100 + recipe index, folds from
`k3_split_manifest.json`):

  bih_edt    Biharmonic (starter-kit method) + the starter's naive uncertainty EDT * std(observed)
  bih_het    Biharmonic + heteroscedastic proxy (`method._biharmonic_raw_unc`: biharmonic-vs-linear
             disagreement, local gradient x sqrt(gap distance), small floor)
  kalman     Stage-1 gated Kalman-RTS + its analytic posterior std (raw, unclipped)

Calibration (out-of-fold, identical for every row): for test fold k and mask recipe r, one scale
c[k, r] is fitted on the cases of the two OTHER folds with recipe r, so that 90% of their missing
pixels satisfy |error| <= 1.645 * c * u (each image weighted equally). The test fold is never used to
fit its own scale. The predictive distribution is Gaussian(mean = reconstruction, std = c * u).

Per case (missing pixels only, official `evaluate.py` conventions):
  cov90_raw / cov90   fraction of missing pixels with |error| <= 1.645 * u   (raw u / calibrated c*u)
  calerr              mean |coverage - nominal| over nominal 50/80/90/95% (z = 0.6745/1.2816/1.645/1.96)
  crps                mean closed-form Gaussian CRPS / data range (lower is better)
  width90             mean 90% interval width (2 * 1.645 * c * u) / data range
  u_r                 Pearson correlation of u with |error| (scale-free, so calibration leaves it unchanged)
  psnr/ssim/spec      official point metrics (`metrics_utils.compute_metrics`)

The Stage-1 point metrics are asserted equal (<= 1e-9 dB) to the committed `k3_per_case_metrics.csv`
for all 2,950 cases, so these rows are the same reconstructions as the committed table.
DRUNet Stage-2 uncertainty is NOT computed here: its fine-tuned fold weights are not on this machine.

Usage (CPU only; needs requirements.txt):
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 k3_uq_eval.py --pack k3_pack.npz --scar scar.py \
      --scratch "$(mktemp -d)" --workers 4
Writes k3_uq_per_case.csv and k3_uq_results.json next to this script and appends their hashes to SHA256SUMS.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SPIKE = HERE.parent
sys.path.insert(0, str(SPIKE))
sys.path.insert(0, str(HERE))

VARIANTS = ["bih_edt", "bih_het", "kalman"]
RECON_OF = {"bih_edt": "biharmonic", "bih_het": "biharmonic", "kalman": "stage1"}
LEVELS = ((0.50, 0.6745), (0.80, 1.2816), (0.90, 1.645), (0.95, 1.96))
Z90 = 1.645
TARGET = 0.90
OUT_CSV = "k3_uq_per_case.csv"
OUT_JSON = "k3_uq_results.json"
COLS = ["fold", "gidx", "sequence", "recipe", "variant", "psnr_missing", "ssim_missing", "spectrum_error",
        "mse_missing", "data_range", "n_missing", "n_u_floored", "cal_scale", "cov90_raw", "cov90", "calerr",
        "crps", "width90", "u_r"]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------ pass 1 (workers)
_W: dict = {}


def _init(pack_path: str, scar_path: str, scratch: str) -> None:
    import colab_drunet_fwsp_k3 as C
    _W["C"] = C
    _W["pack"] = np.load(pack_path)
    _W["scar"] = C.load_module(scar_path, "official_scar")
    _W["scratch"] = Path(scratch)


def _case(job):
    from scipy.ndimage import distance_transform_edt
    from kalman_rts import kalman_rts_reconstruct_2d
    from method import _biharmonic_core_2d, _biharmonic_raw_unc
    from metrics_utils import compute_metrics
    C = _W["C"]
    gidx, j = job
    y = _W["pack"][f"img_{gidx:03d}"].astype(np.float64)
    mask = C.make_mask(_W["scar"], y.shape, j, C.EVAL_SEED + gidx * 100 + j)
    y_in = np.where(mask, 0.0, y)
    obs = ~mask
    o = y_in[obs]
    u_floor = 1e-6 * (float(o.max() - o.min()) or 1.0)  # observed-data floor (no ground truth used)

    rec_k, std_k = kalman_rts_reconstruct_2d(y_in, mask)
    rec_k = rec_k.astype(np.float32).astype(np.float64)  # same float32 round trip as the committed run
    rec_b = _biharmonic_core_2d(y_in, mask)
    u_edt = distance_transform_edt(mask) * (float(np.std(o)) or 1.0)
    u_het = _biharmonic_raw_unc(y_in, mask, rec_b)

    point = {}
    for name, rec in (("stage1", rec_k), ("biharmonic", rec_b)):
        m = compute_metrics(y, rec, mask)
        point[name] = {"psnr_missing": m["PSNR"], "ssim_missing": m["SSIM"], "spectrum_error": m["spectrum_error"],
                       "mse_missing": m["MSE"]}
    dr = float(np.nanmax(y) - np.nanmin(y)) or 1.0
    arrays = {"e_stage1": (y - rec_k)[mask], "e_biharmonic": (y - rec_b)[mask]}
    n_floor = {}
    for v, u in (("kalman", std_k), ("bih_edt", u_edt), ("bih_het", u_het)):
        um = u[mask]
        n_floor[v] = int((um < u_floor).sum())
        arrays[f"u_{v}"] = np.maximum(um, u_floor)
    np.savez(_W["scratch"] / f"c_{gidx:03d}_{j}.npz", **arrays)
    return {"gidx": gidx, "j": j, "dr": dr, "n_missing": int(mask.sum()), "point": point, "n_floor": n_floor}


# ------------------------------------------------------------------ pass 2 (parent)
def gaussian_crps(e: np.ndarray, sd: np.ndarray) -> np.ndarray:
    from scipy.special import erf
    z = e / sd
    phi = np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    Phi = 0.5 * (1.0 + erf(z / math.sqrt(2.0)))
    return sd * (z * (2.0 * Phi - 1.0) + 2.0 * phi - 1.0 / math.sqrt(math.pi))


def weighted_quantile(values: list[np.ndarray], q: float) -> float:
    """Quantile of the pooled pixels where every case carries total weight 1 (image-equal weighting)."""
    v = np.concatenate(values)
    w = np.concatenate([np.full(x.size, 1.0 / x.size) for x in values])
    order = np.argsort(v, kind="stable")
    cw = np.cumsum(w[order])
    k = int(np.searchsorted(cw, q * cw[-1], side="left"))
    return float(v[order][min(k, v.size - 1)])


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--scar", required=True)
    ap.add_argument("--scratch", required=True, help="empty temp folder for per-case pixel arrays (~4 GB)")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    assert a.workers <= 4, "use at most 4 CPU workers"

    import colab_drunet_fwsp_k3 as C
    res_k3 = json.loads((HERE / "k3_results.json").read_text())
    pack_sha = sha256(Path(a.pack))
    assert pack_sha == res_k3["header"]["pack_sha256"], "image pack differs from the one used for the K=3 run"
    man = json.loads((HERE / "k3_split_manifest.json").read_text())
    fold_of = {x["gidx"]: x["fold"] for x in man["items"]}
    seq_of = {x["gidx"]: x["sequence"] for x in man["items"]}
    committed = {}
    with open(HERE / "k3_per_case_metrics.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["method"] == "stage1":
                committed[(int(r["gidx"]), r["recipe"])] = float(r["psnr_missing"])

    t0 = time.time()
    jobs = [(g, j) for g in range(590) for j in range(len(C.RECIPE_NAMES))]
    ctx = mp.get_context("spawn")
    cases = {}
    with ctx.Pool(a.workers, initializer=_init, initargs=(a.pack, a.scar, a.scratch)) as pool:
        for i, r in enumerate(pool.imap_unordered(_case, jobs, chunksize=4)):
            cases[(r["gidx"], r["j"])] = r
            if (i + 1) % 250 == 0:
                print(f"pass 1: {i + 1}/{len(jobs)} cases ({time.time() - t0:.0f}s)", flush=True)
    t1 = time.time()

    # Stage-1 reconstructions must be the committed ones
    worst = max(abs(c["point"]["stage1"]["psnr_missing"] - committed[(g, C.RECIPE_NAMES[j])]) for (g, j), c in cases.items())
    assert worst <= 1e-9, f"Stage-1 PSNR differs from committed CSV by {worst}"
    print(f"Stage-1 parity vs committed k3_per_case_metrics.csv: max |dPSNR| = {worst:.2e} dB over {len(cases)} cases")

    rows, scales = [], {}
    scratch = Path(a.scratch)
    for j, recipe in enumerate(C.RECIPE_NAMES):
        gids = sorted(g for g in range(590))
        data = {g: dict(np.load(scratch / f"c_{g:03d}_{j}.npz")) for g in gids}
        for v in VARIANTS:
            e_key = f"e_{RECON_OF[v]}"
            ratio = {g: np.abs(data[g][e_key]) / data[g][f"u_{v}"] for g in gids}
            for k in range(3):
                cal = [ratio[g] for g in gids if fold_of[g] != k]
                c_scale = weighted_quantile(cal, TARGET) / Z90
                scales[f"{v}|{recipe}|fold{k}"] = c_scale
                for g in (g for g in gids if fold_of[g] == k):
                    e = data[g][e_key]
                    u = data[g][f"u_{v}"]
                    ae = np.abs(e)
                    sd = c_scale * u
                    dr = cases[(g, j)]["dr"]
                    covs = [float(np.mean(ae <= z * sd)) for _, z in LEVELS]
                    p = cases[(g, j)]["point"][RECON_OF[v]]
                    rows.append({
                        "fold": k, "gidx": g, "sequence": seq_of[g], "recipe": recipe, "variant": v,
                        "psnr_missing": repr(p["psnr_missing"]), "ssim_missing": repr(p["ssim_missing"]),
                        "spectrum_error": repr(p["spectrum_error"]), "mse_missing": repr(p["mse_missing"]),
                        "data_range": repr(dr), "n_missing": int(e.size), "n_u_floored": cases[(g, j)]["n_floor"][v],
                        "cal_scale": repr(c_scale),
                        "cov90_raw": repr(float(np.mean(ae <= Z90 * u))), "cov90": repr(covs[2]),
                        "calerr": repr(float(np.mean([abs(cv - nom) for cv, (nom, _) in zip(covs, LEVELS)]))),
                        "crps": repr(float(np.mean(gaussian_crps(e, sd))) / dr),
                        "width90": repr(float(np.mean(2.0 * Z90 * sd)) / dr),
                        "u_r": repr(pearson(u, ae)),
                    })
        del data
        print(f"pass 2: recipe {recipe} done ({time.time() - t0:.0f}s)", flush=True)

    rows.sort(key=lambda r: (r["gidx"], C.RECIPE_NAMES.index(r["recipe"]), VARIANTS.index(r["variant"])))
    with open(HERE / OUT_CSV, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    import replay_k3
    agg = replay_k3.uq_aggregate(replay_k3.load_uq_rows(HERE / OUT_CSV))
    import scipy
    import skimage
    header = {
        "cases": len(cases), "variants": VARIANTS, "pack_sha256": pack_sha, "scar_sha256": sha256(Path(a.scar)),
        "k3_per_case_metrics_sha256": sha256(HERE / "k3_per_case_metrics.csv"),
        "stage1_parity_max_abs_dpsnr_db": worst, "calibration": "per (test fold, recipe): image-weighted 0.90 "
        "quantile of |error|/u on the other two folds' cases, divided by 1.645",
        "numpy": np.__version__, "scipy": scipy.__version__, "scikit_image": skimage.__version__,
        "python": sys.version.split()[0], "workers": a.workers, "pass1_seconds": round(t1 - t0, 1),
        "total_seconds": round(time.time() - t0, 1),
    }
    (HERE / OUT_JSON).write_text(json.dumps({"header": header, "cal_scales": scales, "aggregates": agg}, indent=1) + "\n")
    lines = [ln for ln in (HERE / "SHA256SUMS").read_text().splitlines() if not ln.endswith((OUT_CSV, OUT_JSON))]
    lines += [f"{sha256(HERE / f)}  {f}" for f in (OUT_CSV, OUT_JSON)]
    (HERE / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    for v in VARIANTS:
        s = agg["pooled"][v]
        print(f"{v:8s} PSNR {s['psnr_missing_mean']:.3f}  cov90_raw {s['cov90_raw_mean']:.3f}  cov90 {s['cov90_mean']:.3f}  "
              f"calerr {s['calerr_mean']:.4f}  crps {s['crps_mean']:.5f}  u_r {s['u_r_mean']:.3f}")
    print(f"done in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    sys.exit(main())
