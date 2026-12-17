#!/usr/bin/env python3
"""Strict K=3 calibrated uncertainty for the fine-tuned DRUNet Stage 2 (Challenge 1.2), on the same
2,950 out-of-fold cases as `../drunet_fwsp_k3/RESULTS_K3.md` (590 images x 5 official `scar.py` masks).

Point prediction (unchanged): the committed row (c) "DRUNet fine-tuned per fold". Each case is filled by
the fold model that never saw its sequence (fold weights `drunet_fold_k_fp16.pt`, SHA-256 pinned below).
Its missing-pixel PSNR is asserted equal to `k3_per_case_metrics.csv` (|dPSNR| < 0.01 dB, every case),
and the Stage-1 Kalman-RTS base likewise.

Raw uncertainty maps u (all fixed before any run; every one is reported):
  dru_kal    Stage-1 Kalman-RTS posterior std (the input noise map DRUNet receives, unclipped)
  dru_het    `method._biharmonic_raw_unc` evaluated around the DRUNet fill (DRUNet-vs-linear disagreement,
             gradient of the DRUNet fill x sqrt(gap distance), small floor)
  dru_res    Stage-2 local residual: gaussian_filter(|DRUNet - Stage 1|, sigma=1) in height units
  dru_tta4   std of the 4 flip test-time augmentations (identity, h-flip, v-flip, both) of (x, s) through
             the same fold model; flips are the augmentations used in fine-tuning
  dru_tta8   std of the 8 dihedral augmentations (adds transposes: row gaps become column gaps, which the
             model never saw in training; reported separately for that reason)
  dru_mix    sqrt(sum_i w_i * (c_i u_i)^2) over {kal, het, res, tta4}; each component first scaled by its own
             out-of-fold calibration scale c_i, weights w on the 0.25-step simplex (35 points) chosen per test
             fold by the lowest mean CRPS on the OTHER two folds' cases (every 10th missing pixel, for speed);
             then calibrated like every row on all pixels.
The TTA maps change only the spread; the mean stays the identity forward (the committed fill).

Calibration (identical to `../drunet_fwsp_k3/k3_uq_eval.py`): for test fold k and recipe r one scale is fitted
on the other two folds' cases with recipe r (image-weighted 0.90 quantile of |error|/u, divided by 1.645).
Each case's error comes from its own out-of-fold model, so no in-sample residual is ever used.
Caveat: the two calibration folds were predicted by models that were trained on fold k's images.

Leakage checks: entry sanitisation y_in = where(mask, 0, y); ground truth is used only for metrics. Per fold,
10 cases are rerun with every masked pixel set to NaN; the fill and all 5 raw maps must be identical
(max |diff| == 0) and finite.

Usage (one process, Apple-Silicon MPS):
  PYTHONDONTWRITEBYTECODE=1 python k3_drunet_uq_eval.py --pack k3_pack.npz --scar scar.py \
      --weights-dir <dir with drunet_fold_{0,1,2}_fp16.pt> --scratch "$(mktemp -d)" --device mps
  --parity-only N   stop after the parity check on N cases of fold 0 (plus its 10 highest-PSNR cases)
Writes k3_drunet_uq_per_case.csv.gz and k3_drunet_uq_results.json next to this script.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SPIKE = HERE.parent
K3 = SPIKE / "drunet_fwsp_k3"
for p in (str(SPIKE), str(K3), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

# SHA-256 of the FP16 fold weights, as recorded in ../drunet_fwsp_k3/RESULTS_K3.md ("Fold weights" table).
WEIGHT_SHA256 = {
    0: "861e719fed302d001e021b57992bf44ef2b9511ac9c54fc1ee736cc796f430e1",
    1: "ddcf7c8592bbb23f7f8614a298a36167934c50bb90496a997cf3a54d5bbb4bbc",
    2: "4248b95884b5286a6900fbed7bcb21f37b32286d870250bba870a4cf7af47a8d",
}
RAW = ["dru_kal", "dru_het", "dru_res", "dru_tta4", "dru_tta8"]
MIX_OF = ["dru_kal", "dru_het", "dru_res", "dru_tta4"]
VARIANTS = RAW + ["dru_mix"]
PARITY_TOL_DB = 0.01
N_NAN = 10
SUB = 10  # mixture-weight selection only: every 10th missing pixel of each calibration case
OUT_CSV = "k3_drunet_uq_per_case.csv.gz"  # gzip (mtime 0, deterministic): keeps the repo under its 35 MB budget
OUT_JSON = "k3_drunet_uq_results.json"
COLS = ["fold", "gidx", "sequence", "recipe", "variant", "psnr_missing", "ssim_missing", "spectrum_error",
        "mse_missing", "data_range", "n_missing", "n_u_floored", "cal_scale", "cov90_raw", "cov90", "calerr",
        "crps", "width90", "u_r"]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv_gz(path: Path, rows: list) -> None:
    """Deterministic gzip CSV (no file name, mtime 0), readable with the standard library."""
    import gzip
    import io
    with open(path, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
        with io.TextIOWrapper(gz, encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=COLS, lineterminator="\n")
            w.writeheader()
            w.writerows(rows)


def simplex(n: int, step: int = 4) -> list:
    return [tuple(c / step for c in comb) for comb in itertools.product(range(step + 1), repeat=n) if sum(comb) == step]


class Runner:
    def __init__(self, pack_path: str, scar_path: str, device: str):
        import torch
        import torch.nn.functional as F
        import colab_drunet_fwsp_k3 as C
        self.torch, self.F, self.C = torch, F, C
        self.pack = np.load(pack_path)
        self.scar = C.load_module(scar_path, "official_scar")
        self.dev = torch.device(device)
        self.model = None

    def load_fold(self, path: Path):
        from deepinv.models import DRUNet
        torch = self.torch
        sd = torch.load(path, map_location="cpu", weights_only=True)
        assert all(torch.isfinite(v.float()).all() for v in sd.values()), "non-finite weight"
        m = DRUNet(in_channels=1, out_channels=1, pretrained=None)
        m.load_state_dict({k: v.float() for k, v in sd.items()}, strict=True)
        self.model = m.to(self.dev).eval()

    def mask(self, gidx: int, j: int, shape) -> np.ndarray:
        C = self.C
        return C.make_mask(self.scar, shape, j, C.EVAL_SEED + gidx * 100 + j)

    def forward(self, x: np.ndarray, s: np.ndarray) -> np.ndarray:
        torch, F = self.torch, self.F
        H, W = x.shape
        inp = torch.from_numpy(np.ascontiguousarray(np.stack([x, s])[None])).to(self.dev)
        ph, pw = (-H) % 8, (-W) % 8
        if ph or pw:
            inp = F.pad(inp, (0, pw, 0, ph), mode="reflect")
        with torch.no_grad():
            d = self.model.forward_unet(inp)
        return d[0, 0, :H, :W].float().cpu().numpy().astype(np.float64)

    def case(self, y: np.ndarray, mask: np.ndarray) -> dict:
        """Everything a deployed system would compute from (observed pixels, mask). y at masked pixels is ignored."""
        from kalman_rts import kalman_rts_reconstruct_2d
        from method import _biharmonic_raw_unc
        from scipy.ndimage import gaussian_filter
        C = self.C
        y_in = np.where(mask, 0.0, y)
        rec, std = kalman_rts_reconstruct_2d(y_in, mask)
        o = y_in[~mask]
        lo = float(o.min())
        rng = float(o.max() - lo) or 1.0
        x = ((rec - lo) / rng).astype(np.float32)
        s = np.clip(std / rng, 0.0, C.SIG_MAX).astype(np.float32)
        outs = []
        for tr in range(8):                      # 0..3 flips, 4..7 transpose + flips
            xt, st = x, s
            if tr >= 4:
                xt, st = xt.T, st.T
            if tr & 1:
                xt, st = xt[:, ::-1], st[:, ::-1]
            if tr & 2:
                xt, st = xt[::-1, :], st[::-1, :]
            d = self.forward(xt, st)
            if tr & 2:
                d = d[::-1, :]
            if tr & 1:
                d = d[:, ::-1]
            if tr >= 4:
                d = d.T
            outs.append(d)
        D = outs[0]
        fill = np.where(mask, lo + rng * np.clip(D, 0.0, 1.0), y_in)     # == C.compose (x + (D - x) == D)
        stack = np.stack([lo + rng * np.clip(d, 0.0, 1.0) for d in outs])
        maps = {
            "dru_kal": std,
            "dru_het": _biharmonic_raw_unc(y_in, mask, fill),
            "dru_res": gaussian_filter(np.abs(D - x.astype(np.float64)), sigma=1.0) * rng,
            "dru_tta4": stack[:4].std(axis=0),
            "dru_tta8": stack.std(axis=0),
        }
        return {"stage1": rec.astype(np.float32).astype(np.float64), "fill": fill, "maps": maps,
                "obs_range": rng}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--scar", required=True)
    ap.add_argument("--weights-dir", required=True)
    ap.add_argument("--scratch", required=True, help="empty temp folder for per-case pixel arrays")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--parity-only", type=int, default=0)
    a = ap.parse_args()

    from metrics_utils import compute_metrics
    from k3_uq_eval import LEVELS, TARGET, Z90, gaussian_crps, pearson, weighted_quantile
    import replay_k3_drunet_uq as R

    t0 = time.time()
    res_k3 = json.loads((K3 / "k3_results.json").read_text())
    pack_sha = sha256(Path(a.pack))
    assert pack_sha == res_k3["header"]["pack_sha256"], "image pack differs from the K=3 run's pack"
    scar_sha = sha256(Path(a.scar))
    assert scar_sha == json.loads((K3 / "k3_uq_results.json").read_text())["header"]["scar_sha256"], "scar.py differs"
    wdir = Path(a.weights_dir)

    def checked_weights(k: int) -> Path:
        """Require the fold file and its pinned SHA-256 (checked just before the fold is loaded)."""
        p = wdir / f"drunet_fold_{k}_fp16.pt"
        assert p.is_file(), f"fold {k} weights missing: {p.name}"
        got = sha256(p)
        assert got == WEIGHT_SHA256[k], f"fold {k} weights SHA-256 {got} != pinned {WEIGHT_SHA256[k]}"
        print(f"fold {k}: weights SHA-256 matches the hash recorded in RESULTS_K3.md", flush=True)
        return p

    man = json.loads((K3 / "k3_split_manifest.json").read_text())
    fold_of = {x["gidx"]: x["fold"] for x in man["items"]}
    seq_of = {x["gidx"]: x["sequence"] for x in man["items"]}
    committed = {}
    with open(K3 / "k3_per_case_metrics.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["method"] in ("stage1", "drunet_ft"):
                committed[(int(r["gidx"]), r["recipe"], r["method"])] = float(r["psnr_missing"])

    run = Runner(a.pack, a.scar, a.device)
    C = run.C
    recipes = C.RECIPE_NAMES
    scratch = Path(a.scratch)
    cases, parity, nan_tests = {}, [], []
    for k in range(3):
        run.load_fold(checked_weights(k))
        test = [(g, j) for g in sorted(g for g in fold_of if fold_of[g] == k) for j in range(len(recipes))]
        if a.parity_only:
            top = sorted(test, key=lambda c: -committed[(c[0], recipes[c[1]], "drunet_ft")])[:10]
            test = test[:: max(1, len(test) // a.parity_only)][: a.parity_only] + top
        tk = time.time()
        for i, (g, j) in enumerate(test):
            y = run.pack[f"img_{g:03d}"].astype(np.float64)
            mask = run.mask(g, j, y.shape)
            out = run.case(y, mask)
            m_s1 = compute_metrics(y, out["stage1"], mask)
            m_dr = compute_metrics(y, out["fill"], mask)
            d_s1 = m_s1["PSNR"] - committed[(g, recipes[j], "stage1")]
            d_dr = m_dr["PSNR"] - committed[(g, recipes[j], "drunet_ft")]
            parity.append((g, j, d_s1, d_dr))
            o = np.where(mask, 0.0, y)[~mask]
            u_floor = 1e-6 * (float(o.max() - o.min()) or 1.0)
            arrays = {"e": (y - out["fill"])[mask]}
            n_floor = {}
            for v, u in out["maps"].items():
                um = u[mask]
                assert np.isfinite(um).all(), f"non-finite {v} map at case {(g, j)}"
                n_floor[v] = int((um < u_floor).sum())
                arrays[f"u_{v}"] = np.maximum(um, u_floor)
            np.savez(scratch / f"c_{g:03d}_{j}.npz", **arrays)
            cases[(g, j)] = {"dr": float(np.nanmax(y) - np.nanmin(y)) or 1.0, "n_floor": n_floor,
                             "point": {"psnr_missing": m_dr["PSNR"], "ssim_missing": m_dr["SSIM"],
                                       "spectrum_error": m_dr["spectrum_error"], "mse_missing": m_dr["MSE"]}}
            if (i + 1) % 100 == 0:
                print(f"fold {k}: {i + 1}/{len(test)} cases ({time.time() - tk:.0f}s)", flush=True)
        # NaN-poisoning: masked pixels -> NaN must not change the fill or any raw uncertainty map
        for g, j in test[:: max(1, len(test) // N_NAN)][:N_NAN]:
            y = run.pack[f"img_{g:03d}"].astype(np.float64)
            mask = run.mask(g, j, y.shape)
            yp = y.copy()
            yp[mask] = np.nan
            A, B = run.case(y, mask), run.case(yp, mask)
            diffs = {"fill": float(np.max(np.abs(A["fill"] - B["fill"])))}
            diffs.update({v: float(np.max(np.abs(A["maps"][v] - B["maps"][v]))) for v in RAW})
            finite = bool(np.isfinite(B["fill"]).all() and all(np.isfinite(B["maps"][v]).all() for v in RAW))
            nan_tests.append({"fold": k, "gidx": g, "recipe": recipes[j], "n_nan_input_pixels": int(mask.sum()),
                              "max_abs_diff": diffs, "outputs_finite": finite})
            assert max(diffs.values()) == 0.0 and finite, f"masked-pixel leakage at {(g, j)}: {diffs}"
        worst = max(max(abs(p[2]), abs(p[3])) for p in parity)
        print(f"fold {k}: {len(test)} cases in {time.time() - tk:.0f}s; parity max |dPSNR| so far {worst:.2e} dB; "
              f"NaN test {N_NAN}/{N_NAN} identical", flush=True)
        if a.parity_only:
            for g, j, d1, d2 in parity:
                print(f"  gidx {g} {recipes[j]:16s} dStage1 {d1:+.2e} dDRUNet {d2:+.2e}")
            return 0
    max_s1 = max(abs(p[2]) for p in parity)
    max_dr = max(abs(p[3]) for p in parity)
    assert len(cases) == 2950 and max_s1 < PARITY_TOL_DB and max_dr < PARITY_TOL_DB, (len(cases), max_s1, max_dr)
    t1 = time.time()

    # ---- pass 2: out-of-fold calibration, mixture-weight selection, per-case metrics
    gids = sorted(fold_of)
    scales, mix_w, rows = {}, {}, []

    def crps_mean(e, sd, dr):
        return float(np.mean(gaussian_crps(e, sd))) / dr

    data = {j: {g: dict(np.load(scratch / f"c_{g:03d}_{j}.npz")) for g in gids} for j in range(len(recipes))}

    def scale(v, j, k, u_of, sub=1):
        cal = [np.abs(data[j][g]["e"][::sub]) / u_of(g, j)[::sub] for g in gids if fold_of[g] != k]
        return weighted_quantile(cal, TARGET) / Z90

    # component scales fitted on folds != k (used to put the mixture components into error units)
    comp = {(v, j, k): scale(v, j, k, lambda g, jj, v=v: data[jj][g][f"u_{v}"]) for v in MIX_OF
            for j in range(len(recipes)) for k in range(3)}
    grid = simplex(len(MIX_OF))
    for k in range(3):
        best = None
        for w in grid:
            tot, n = 0.0, 0
            for j in range(len(recipes)):
                def u_w(g, jj, w=w):
                    return np.sqrt(sum(wi * (comp[(v, jj, k)] * data[jj][g][f"u_{v}"]) ** 2
                                       for wi, v in zip(w, MIX_OF) if wi > 0))
                c_in = scale("mix", j, k, u_w, SUB)
                for g in gids:
                    if fold_of[g] != k:
                        tot += crps_mean(data[j][g]["e"][::SUB], c_in * u_w(g, j)[::SUB], cases[(g, j)]["dr"])
                        n += 1
            if best is None or tot / n < best[0] - 1e-15:
                best = (tot / n, w)
        mix_w[str(k)] = {"weights": dict(zip(MIX_OF, best[1])), "other_folds_mean_crps": best[0]}
        print(f"fold {k}: mixture weights chosen on the other two folds: {mix_w[str(k)]}", flush=True)

    def u_of_variant(v, g, j):
        if v != "dru_mix":
            return data[j][g][f"u_{v}"]
        k = fold_of[g]
        w = mix_w[str(k)]["weights"]
        return np.sqrt(sum(w[c] * (comp[(c, j, k)] * data[j][g][f"u_{c}"]) ** 2 for c in MIX_OF if w[c] > 0))

    for j, recipe in enumerate(recipes):
        for v in VARIANTS:
            for k in range(3):
                if v == "dru_mix":   # mixture of fold k uses fold-k weights on the other folds' cases
                    w = mix_w[str(k)]["weights"]
                    cal = [np.abs(data[j][g]["e"]) / np.sqrt(sum(w[c] * (comp[(c, j, k)] * data[j][g][f"u_{c}"]) ** 2
                                                                 for c in MIX_OF if w[c] > 0))
                           for g in gids if fold_of[g] != k]
                    c_scale = weighted_quantile(cal, TARGET) / Z90
                else:
                    c_scale = scale(v, j, k, lambda g, jj, v=v: data[jj][g][f"u_{v}"])
                scales[f"{v}|{recipe}|fold{k}"] = c_scale
                for g in (g for g in gids if fold_of[g] == k):
                    e = data[j][g]["e"].astype(np.float64)
                    u = u_of_variant(v, g, j).astype(np.float64)
                    ae, sd, dr = np.abs(e), c_scale * u, cases[(g, j)]["dr"]
                    covs = [float(np.mean(ae <= z * sd)) for _, z in LEVELS]
                    p = cases[(g, j)]["point"]
                    nf = cases[(g, j)]["n_floor"]
                    rows.append({
                        "fold": k, "gidx": g, "sequence": seq_of[g], "recipe": recipe, "variant": v,
                        "psnr_missing": repr(p["psnr_missing"]), "ssim_missing": repr(p["ssim_missing"]),
                        "spectrum_error": repr(p["spectrum_error"]), "mse_missing": repr(p["mse_missing"]),
                        "data_range": repr(dr), "n_missing": int(e.size),
                        "n_u_floored": sum(nf[c] for c in MIX_OF) if v == "dru_mix" else nf[v],
                        "cal_scale": repr(c_scale),
                        "cov90_raw": repr(float(np.mean(ae <= Z90 * u))), "cov90": repr(covs[2]),
                        "calerr": repr(float(np.mean([abs(cv - nom) for cv, (nom, _) in zip(covs, LEVELS)]))),
                        "crps": repr(crps_mean(e, sd, dr)),
                        "width90": repr(float(np.mean(2.0 * Z90 * sd)) / dr),
                        "u_r": repr(pearson(u, ae)),
                    })
        print(f"pass 2: recipe {recipe} done ({time.time() - t0:.0f}s)", flush=True)

    rows.sort(key=lambda r: (r["gidx"], recipes.index(r["recipe"]), VARIANTS.index(r["variant"])))
    write_csv_gz(HERE / OUT_CSV, rows)

    import deepinv
    import scipy
    import skimage
    import torch
    header = {
        "cases": len(cases), "variants": VARIANTS, "pack_sha256": pack_sha, "scar_sha256": scar_sha,
        "fold_weight_sha256": {str(k): h for k, h in WEIGHT_SHA256.items()},
        "fold_weight_format": "FP16 state dict saved after fine-tuning; cast to float32 for inference",
        "k3_per_case_metrics_sha256": sha256(K3 / "k3_per_case_metrics.csv"),
        "parity_max_abs_dpsnr_db": {"stage1": max_s1, "drunet_ft": max_dr},
        "parity_mean_abs_dpsnr_db": {"stage1": float(np.mean([abs(p[2]) for p in parity])),
                                     "drunet_ft": float(np.mean([abs(p[3]) for p in parity]))},
        "parity_tolerance_db": PARITY_TOL_DB,
        "nan_poisoning": {"cases": len(nan_tests), "max_abs_diff": max(max(t["max_abs_diff"].values()) for t in nan_tests),
                          "all_outputs_finite": all(t["outputs_finite"] for t in nan_tests), "detail": nan_tests},
        "calibration": "per (test fold, recipe): image-weighted 0.90 quantile of |error|/u on the other two folds' "
                       "cases, divided by 1.645 (same rule as k3_uq_eval.py)",
        "mixture": {"components": MIX_OF, "grid": "0.25-step simplex, 35 points",
                    "selection": "lowest mean CRPS on the other two folds (every 10th missing pixel per case)", "per_test_fold": mix_w},
        "device": a.device, "torch": torch.__version__, "deepinv": deepinv.__version__, "numpy": np.__version__,
        "scipy": scipy.__version__, "scikit_image": skimage.__version__, "python": sys.version.split()[0],
        "pass1_seconds": round(t1 - t0, 1), "total_seconds": round(time.time() - t0, 1),
    }
    agg = R.drunet_uq_aggregate(R.load_uq_rows(HERE / OUT_CSV), R.load_uq_rows(K3 / "k3_uq_per_case.csv"))
    (HERE / OUT_JSON).write_text(json.dumps({"header": header, "cal_scales": scales, "aggregates": agg}, indent=1) + "\n")
    for v in VARIANTS:
        s = agg["pooled"][v]
        print(f"{v:9s} PSNR {s['psnr_missing_mean']:.3f} cov90_raw {s['cov90_raw_mean']:.3f} cov90 {s['cov90_mean']:.3f} "
              f"calerr {s['calerr_mean']:.4f} crps {s['crps_mean']:.5f} width {s['width90_mean']:.5f} u_r {s['u_r_mean']:.3f}")
    print(f"done in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
