#!/usr/bin/env python3
"""
eval_ayar_faithful.py - Score the two Ayar 2025 Partial-CNN rows exactly as eval_102b.py scores its
neural fillers, plus the blueprint's paper-like secondary comparison.

Fillers:
  ayar2025_pcnn_paper        row (a): paper recipe, paper row masks (train_ayar_faithful.py --mode paper)
  ayar2025_pcnn_10recipe     row (b): Ayar architecture and loss, our 10-recipe masks (--mode 10recipe)

Primary (challenge) benchmark, identical to eval_102b.py:
  - unmodified organizer scar.py CLI, 10 official recipes, --seed 2026 --variants 1 = 5,900 cases;
  - out-of-fold: each case is reconstructed by the model of the fold whose TEST set holds its image;
  - prediction bounded only to the physical dtype [0, dtype_max]; observed pixels pasted back;
  - uncertainty proxy local_heteroscedastic_unc(y_in, mask, rec, lin) + OOF per-recipe split-conformal
    scaling (lambda fitted on the 2 other folds), as eval_102b.py does for its PConv fillers;
  - unmodified evaluate.py --manifest on manifest.csv and the derived row-0-excluded manifest.
  The 5,900 stems and missing fractions are checked against the committed side_102b per-case CSV.

Paper-like secondary (blueprint 5.4): one paper row mask per image (30-35% rows, <= 3 consecutive,
seed 50_000_000 + gidx), written in the organizer's format and scored by unmodified evaluate.py;
fillers: the two rows above, biharmonic, linear.
(Ported from commit `fb0f080`; the side-study 1.2-B `bih_drunet_10recipe` arm is excluded on `pvs-hw-102-ayar-rows`.)
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

HERE = Path(__file__).resolve().parent
SIDE = HERE.parent
PARENT = SIDE.parent
for _p in (str(HERE), str(SIDE), str(PARENT / "pvs_hw"), str(PARENT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import hw_generator as hg  # noqa: E402
import kalman_rts as kr  # noqa: E402
from eval_102b import (  # noqa: E402
    Z90,
    load_gt_and_dtype_max,
    sample_cal_ratios,
    save_recon,
    steep_edge_metrics,
)
from model_ayar_faithful import AyarPartialCNN, pad_to_8  # noqa: E402
from models_102b import (  # noqa: E402
    biharmonic_2d,
    clip_physical,
    linear_2d,
    local_heteroscedastic_unc,
    validate_2d_inputs,
)
from train_ayar_faithful import paper_row_mask, max_consecutive  # noqa: E402

EXPECTED_SPLIT_SHA256 = "84d127c3614a97dc750887bfd98a08d37b79acc0af7464a8c7eb20464e980fb3"
FILLERS = {"ayar2025_pcnn_paper": "paper", "ayar2025_pcnn_10recipe": "10recipe"}
PAPERLIKE_SEED_BASE = 50_000_000
METRIC_COLS = (
    "missing_fraction", "MSE", "PSNR", "SSIM", "MAE", "NRMSE", "max_error", "full_PSNR",
    "gradient_Pearson", "distribution_distance", "spectrum_error", "uncertainty_vs_error_Pearson", "coverage_90",
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _f(v: str) -> float:
    if v == "":
        return float("nan")
    return float(v)


# --------------------------------------------------------------------------- model inference

def load_model(mode: str, fold: int, weights_dir: Path, dev) -> AyarPartialCNN:
    blob = torch.load(weights_dir / f"ayar_faithful_{mode}_fold_{fold}.pt", map_location="cpu", weights_only=True)
    if int(blob["meta"]["fold"]) != fold or blob["meta"]["mode"] != mode:
        raise RuntimeError(f"checkpoint meta mismatch for {mode} fold {fold}")
    m = AyarPartialCNN()
    m.load_state_dict(blob["state_dict"], strict=True)
    return m.to(dev).eval()


@torch.no_grad()
def ayar_reconstruct(model, y_in: np.ndarray, eff_m: np.ndarray, dmax: float, dev):
    """Input = observed pixels / dtype max (missing = 0) and the observed mask. Returns the raw
    prediction in data units and the model's final updated mask (True = the network had support)."""
    validate_2d_inputs(y_in, eff_m)  # raises on all-masked or non-finite observed input
    obs = ~eff_m
    x = np.where(obs, y_in / dmax, 0.0).astype(np.float32)
    xt = torch.from_numpy(x)[None, None].to(dev)
    mt = torch.from_numpy(obs.astype(np.float32))[None, None].to(dev)
    xp, mp, H, W = pad_to_8(xt, mt)
    out, mo = model(xp, mp, return_mask=True)
    pred = out[0, 0, :H, :W].double().cpu().numpy() * dmax
    return pred, mo[0, 0, :H, :W].cpu().numpy() > 0.5


def run_forced_failure_tests(model, dev) -> dict:
    y = np.linspace(0.0, 100.0, 32 * 32).reshape(32, 32)
    m_all = np.ones((32, 32), bool)
    m_part = np.zeros((32, 32), bool)
    m_part[8:16] = True
    y_nan = y.copy()
    y_nan[0, 0] = np.nan
    out = {}
    for tag, arr, msk in (("all_masked", y, m_all), ("nan_observed", y_nan, m_part)):
        try:
            ayar_reconstruct(model, arr, msk, 65535.0, dev)
        except ValueError:
            out[tag] = "raised ValueError"
            continue
        raise AssertionError(f"forced-failure check FAILED: no ValueError on {tag}")
    return out


# --------------------------------------------------------------------------- CPU stage

def _cpu_init():
    os.environ["OMP_NUM_THREADS"] = "1"
    torch.set_num_threads(1)


def _cpu_case(args):
    """Per case and regime: effective mask (gated rows), lo/rng, and the clipped linear fill used by the
    uncertainty proxy -- the same quantities eval_102b.py's _cpu_case_worker computes."""
    idx, src_path, mask_npy, regime, out_npz = args
    gt, dmax = load_gt_and_dtype_max(Path(src_path))
    mask = np.load(mask_npy).astype(bool)
    obs = ~mask
    y_in = np.where(mask, 0.0, gt)
    use_gate = regime == "gated"
    gated_rows = kr.detect_outlier_rows_2d(y_in, mask) if (use_gate and mask.any()) else np.zeros(gt.shape[0], bool)
    eff_m = mask
    if gated_rows.any() and (~(mask | gated_rows[:, None])).any():
        eff_m = mask | gated_rows[:, None]
    o = y_in[~eff_m]
    lo = float(o.min()) if o.size else 0.0
    rng = float(o.max() - lo) or 1.0
    if mask.any():
        lin_raw = linear_2d(y_in, eff_m)
        lin_raw[obs] = gt[obs]
        lin, _ = clip_physical(lin_raw, mask, dmax)
    else:
        lin = gt.copy()
    np.savez(out_npz, lin=lin.astype(np.float32), eff_m=eff_m)
    return {"idx": idx, "lo": lo, "rng": rng, "dtype_max": dmax, "n_gated_rows": int(gated_rows.sum())}


# --------------------------------------------------------------------------- main benchmark

def score_regime(reg, fname, mode, cases, base_cases, s1_dir, reg_tmp, weights_dir, dev, eval_py,
                 man_all, man_nr0, bench_dir, lam_table, eval_logs):
    rec_dir = reg_tmp / f"rec_{fname}"
    unc_dir = reg_tmp / f"unc_raw_{fname}"
    rec_dir.mkdir(parents=True, exist_ok=True)
    unc_dir.mkdir(parents=True, exist_ok=True)
    ratios, clips, steep, lat, hole0 = {}, {}, {}, {}, {}
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for k in (0, 1, 2):
        model = load_model(mode, k, weights_dir, dev)
        for c in [c for c in cases if c["fold"] == k]:
            gt, dmax = load_gt_and_dtype_max(Path(c["src_path"]))
            mask = np.load(c["mask_npy"]).astype(bool)
            obs = ~mask
            y_in = np.where(mask, 0.0, gt)
            s1 = np.load(s1_dir / f"{c['stem']}.npz")
            eff_m = s1["eff_m"].astype(bool)
            if not mask.any():
                rec, u_map, n_clip, dt, h0 = gt.copy(), np.zeros_like(gt), 0, 0.0, 0
            else:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                pred_raw, mfin = ayar_reconstruct(model, y_in, eff_m, dmax, dev)
                torch.cuda.synchronize()
                dt = (time.perf_counter() - t0) * 1e3
                pred_c, n_clip = clip_physical(pred_raw, mask, dmax)
                rec = np.where(mask, pred_c, gt)
                u_map = local_heteroscedastic_unc(y_in, mask, rec, s1["lin"].astype(np.float64))
                h0 = int((mask & ~mfin).sum())
            save_recon(rec, rec_dir / f"{c['stem']}.npy", c["is_rgb"])
            np.save(unc_dir / f"{c['stem']}.npy", u_map.astype(np.float32))
            ratios[c["idx"]] = sample_cal_ratios(gt, rec, u_map, mask, c["rng"])
            clips[c["idx"]] = n_clip
            steep[c["idx"]] = steep_edge_metrics(gt, rec, mask)
            lat[c["idx"]] = dt
            hole0[c["idx"]] = h0
        del model
        torch.cuda.empty_cache()

    lam_table.setdefault(reg, {})[fname] = {}
    for rc in hg.OFFICIAL_RECIPES:
        lam_table[reg][fname][rc] = {}
        for k in (0, 1, 2):
            pools = [ratios[c["idx"]] for c in cases if c["recipe"] == rc and c["fold"] != k and ratios[c["idx"]].size]
            if not pools:
                raise RuntimeError(f"empty OOF calibration pool {reg}/{fname}/{rc}/fold{k}")
            lam_table[reg][fname][rc][str(k)] = float(np.quantile(np.concatenate(pools), 0.90))
    cal_dir = reg_tmp / f"unc_cal_{fname}"
    cal_dir.mkdir(parents=True, exist_ok=True)
    for c in cases:
        u = np.load(unc_dir / f"{c['stem']}.npy").astype(np.float64)
        lam = lam_table[reg][fname][c["recipe"]][str(c["fold"])]
        np.save(cal_dir / f"{c['stem']}.npy", (lam * u / Z90).astype(np.float32))

    csv_all = reg_tmp / f"eval_{reg}_{fname}_all.csv"
    csv_nr0 = reg_tmp / f"eval_{reg}_{fname}_norow0.csv"
    return {"reg": reg, "fname": fname, "rec_dir": rec_dir, "unc_dir": unc_dir, "cal_dir": cal_dir,
            "csv_all": csv_all, "csv_nr0": csv_nr0, "clips": clips, "hole0": hole0, "steep": steep, "lat": lat}


def collect_rows(job, base_cases, eval_logs):
    reg, fname = job["reg"], job["fname"]
    clips, hole0, steep, lat = job["clips"], job["hole0"], job["steep"], job["lat"]
    ra = {r["image"]: r for r in csv.DictReader(open(job["csv_all"], newline=""))}
    rn = {r["image"]: r for r in csv.DictReader(open(job["csv_nr0"], newline=""))}
    rows = []
    for bc in base_cases:
        i = bc["idx"]
        a, n = ra[bc["stem"]], rn[bc["stem"]]
        row = {"regime": reg, "filler": fname, "image": bc["stem"], "filename": bc["src_name"], "gidx": bc["gidx"],
               "sequence": bc["sequence"], "fold": bc["fold"], "recipe": bc["recipe"], "coverage": bc["coverage"],
               "n_clipped_px": int(clips[i]), "hole_mask0_px": int(hole0[i]),
               "steep10_mae_pct": float(steep[i][0]), "steep10_p95_pct": float(steep[i][1]),
               "latency_ms": float(lat[i])}
        for col in METRIC_COLS:
            row[col] = _f(a.get(col, ""))
            row[f"nr0_{col}"] = _f(n.get(col, ""))
        rows.append(row)
    for d in (job["rec_dir"], job["unc_dir"], job["cal_dir"]):
        shutil.rmtree(d, ignore_errors=True)
    ps = [r["PSNR"] for r in rows if np.isfinite(r["PSNR"])]
    print(f"    [{reg}] {fname}: PSNR={np.mean(ps):.3f} n={len(rows)} hole_mask0_px={sum(hole0.values())}", flush=True)
    return rows


def run_eval_jobs(jobs, eval_py, man_all, man_nr0, bench_dir, eval_logs, n_par=4):
    """Unmodified evaluate.py --manifest on both manifests for every job, n_par subprocesses at a time."""
    with ThreadPoolExecutor(max_workers=n_par) as ex:
        futs = {}
        for j in jobs:
            futs[f"{j['reg']}_{j['fname']}_all"] = ex.submit(hg.run_evaluate, eval_py, man_all, j["rec_dir"], j["cal_dir"], j["csv_all"], bench_dir)
            futs[f"{j['reg']}_{j['fname']}_norow0"] = ex.submit(hg.run_evaluate, eval_py, man_nr0, j["rec_dir"], j["cal_dir"], j["csv_nr0"], bench_dir)
        for k, fu in futs.items():
            eval_logs[k] = fu.result()


# --------------------------------------------------------------------------- paper-like secondary

def _paperlike_classical(args):
    """biharmonic + linear (clipped, observed pasted back), ungated."""
    gidx, src_path, mask_npy, out_npz = args
    gt, dmax = load_gt_and_dtype_max(Path(src_path))
    mask = np.load(mask_npy).astype(bool)
    obs = ~mask
    y_in = np.where(mask, 0.0, gt)
    lin_raw = linear_2d(y_in, mask)
    lin_raw[obs] = gt[obs]
    lin, _ = clip_physical(lin_raw, mask, dmax)
    bih_s1 = biharmonic_2d(y_in, mask)
    bih_raw = bih_s1.copy()
    bih_raw[obs] = gt[obs]
    bih, _ = clip_physical(bih_raw, mask, dmax)
    u_bih = local_heteroscedastic_unc(y_in, mask, bih, lin)
    edt = np.clip(distance_transform_edt(mask) / 16.0, 0.0, 4.0).astype(np.float32)
    np.savez(out_npz, lin=lin, bih=bih, bih_s1=bih_s1, u_bih=u_bih, edt=edt)
    return gidx


def run_paperlike(scar_mod, eval_py, items, data_dir: Path, weights_dir: Path, tmp: Path,
                  dev, workers: int, eval_logs: dict) -> list[dict]:
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pl = tmp / "paperlike"
    pl.mkdir(parents=True, exist_ok=True)
    mrows, cases = [], []
    for it in sorted(items, key=lambda x: int(x["gidx"])):
        g = int(it["gidx"])
        src = data_dir / it["filename"]
        clean = scar_mod.read_image(src)
        H, W = scar_mod.spatial_shape(clean)
        m = paper_row_mask(H, W, np.random.default_rng(PAPERLIKE_SEED_BASE + g))
        rows_m = m[:, 0]
        if max_consecutive(rows_m) > 3 or not (0.29 <= rows_m.mean() <= 0.36):
            raise RuntimeError(f"paper-like mask out of spec for gidx {g}")
        name = f"g{g:03d}__paperrows"
        mrows.append(hg.to_organizer_case(scar_mod, m, clean, str(src), pl, name, "paper_rows_30_35",
                                          PAPERLIKE_SEED_BASE + g, clean_path=src))
        cases.append({"gidx": g, "stem": Path(mrows[-1]["output"]).stem, "src": str(src), "fold": int(it["fold"]),
                      "sequence": it["sequence"], "mask_npy": str(pl / "masks" / f"{name}_mask.npy"),
                      "is_rgb": (mrows[-1]["dtype"] == "uint8") and ("2022-" in it["filename"])})
    man = hg.write_manifest(pl / "manifest.csv", mrows)
    s_dir = tmp / "paperlike_s1"
    s_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(c["gidx"], c["src"], c["mask_npy"], str(s_dir / f"{c['stem']}.npz")) for c in cases]
    with ProcessPoolExecutor(max_workers=workers, initializer=_cpu_init) as ex:
        list(ex.map(_paperlike_classical, jobs, chunksize=4))

    recs = {f: tmp / f"pl_rec_{f}" for f in ("biharmonic", "linear", *FILLERS)}
    for d in recs.values():
        d.mkdir(parents=True, exist_ok=True)
    hole0 = {f: {} for f in FILLERS}
    with torch.no_grad():
        for k in (0, 1, 2):
            models = {f: load_model(mode, k, weights_dir, dev) for f, mode in FILLERS.items()}
            for c in [c for c in cases if c["fold"] == k]:
                gt, dmax = load_gt_and_dtype_max(Path(c["src"]))
                mask = np.load(c["mask_npy"]).astype(bool)
                y_in = np.where(mask, 0.0, gt)
                s1 = np.load(s_dir / f"{c['stem']}.npz")
                save_recon(s1["bih"], recs["biharmonic"] / f"{c['stem']}.npy", c["is_rgb"])
                save_recon(s1["lin"], recs["linear"] / f"{c['stem']}.npy", c["is_rgb"])
                for f, mdl in models.items():
                    pr, mfin = ayar_reconstruct(mdl, y_in, mask, dmax, dev)
                    pc, _ = clip_physical(pr, mask, dmax)
                    save_recon(np.where(mask, pc, gt), recs[f] / f"{c['stem']}.npy", c["is_rgb"])
                    hole0[f][c["stem"]] = int((mask & ~mfin).sum())
            del models
            torch.cuda.empty_cache()

    out_rows = []
    with ThreadPoolExecutor(max_workers=5) as ex:
        futs = {f: ex.submit(hg.run_evaluate, eval_py, man, d, None, tmp / f"pl_eval_{f}.csv", pl) for f, d in recs.items()}
        for f, fu in futs.items():
            eval_logs[f"paperlike_{f}"] = fu.result()
    for f in recs:
        rr = {r["image"]: r for r in csv.DictReader(open(tmp / f"pl_eval_{f}.csv", newline=""))}
        for c in cases:
            r = rr[c["stem"]]
            out_rows.append({"filler": f, "image": c["stem"], "gidx": c["gidx"], "sequence": c["sequence"],
                             "fold": c["fold"], "missing_fraction": _f(r["missing_fraction"]),
                             "PSNR": _f(r["PSNR"]), "full_PSNR": _f(r["full_PSNR"]), "SSIM": _f(r["SSIM"]),
                             "MAE": _f(r["MAE"]),
                             "hole_mask0_px": hole0[f][c["stem"]] if f in hole0 else 0})
    return out_rows


def write_csv_gz(path: Path, rows: list[dict]) -> None:
    # mtime=0 so the gzip bytes depend only on the content
    with open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
        import io
        tw = io.TextIOWrapper(gz, newline="", encoding="utf-8")
        w = csv.DictWriter(tw, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
        tw.flush()
        tw.detach()


def main() -> int:
    global FILLERS
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--starter-kit", required=True)
    ap.add_argument("--split-manifest", required=True)
    ap.add_argument("--weights-dir", required=True)
    ap.add_argument("--ref-csv", required=True, help="committed k3_10recipes_per_case.csv.gz (stem check)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tmp-dir", required=True)
    ap.add_argument("--regimes", default="ungated")
    ap.add_argument("--skip-paperlike", action="store_true")
    ap.add_argument("--fillers", default=",".join(FILLERS))
    ap.add_argument("--tag", required=True, help="suffix of the output files")
    ap.add_argument("--main-fillers", default=None,
                    help="fillers scored on the 5,900-case benchmark (default: --fillers); "
                         "the paper-like comparison always uses every --fillers entry")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    t_start = time.time()
    FILLERS = {f: FILLERS[f] for f in args.fillers.split(",")}
    main_fillers = {f: FILLERS[f] for f in (args.main_fillers or args.fillers).split(",") if f}
    torch.set_num_threads(1)
    dev = torch.device("cuda")
    workers = min(args.workers, 8)

    sp = Path(args.split_manifest)
    if sha256_file(sp) != EXPECTED_SPLIT_SHA256:
        raise RuntimeError("split manifest SHA-256 mismatch")
    split = json.loads(sp.read_text())
    meta = {it["filename"]: it for it in split["items"]}
    scar_mod, _ = hg.load_organizer(args.starter_kit)  # SHA-pinned scar.py and evaluate.py
    eval_py = (Path(args.starter_kit) / "evaluate.py").resolve()
    data_dir = Path(args.data_dir).resolve()  # absolute: evaluate.py resolves manifest sources from its cwd
    weights_dir = Path(args.weights_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # train-fold-only check: every checkpoint's fit/val sequences are disjoint from its test sequences
    for f, mode in FILLERS.items():
        for k in (0, 1, 2):
            mt = torch.load(weights_dir / f"ayar_faithful_{mode}_fold_{k}.pt", map_location="cpu", weights_only=True)["meta"]
            fobj = next(x for x in split["folds"] if int(x["fold"]) == k)
            if set(mt["fit_sequences"]) & set(fobj["test_sequences"]) or set(mt["val_sequences"]) & set(fobj["test_sequences"]):
                raise RuntimeError(f"{f} fold {k}: a test sequence was used in training")
            if sorted(mt["test_sequences"]) != sorted(fobj["test_sequences"]):
                raise RuntimeError(f"{f} fold {k}: checkpoint test sequences differ from the split")
    print(f"[0] train-fold-only check PASS ({3 * len(FILLERS)} checkpoints)", flush=True)
    ff = run_forced_failure_tests(load_model(next(iter(FILLERS.values())), 0, weights_dir, dev), dev)
    print(f"[0] forced-failure checks: {ff}", flush=True)

    eval_logs, lam_table, per_case = {}, {}, []
    Path(args.tmp_dir).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="ayar_eval_", dir=args.tmp_dir) as td:
        tmp = Path(td).resolve()
        bench_dir = tmp / "bench"
        man_all = hg.organizer_cli_benchmark(scar_mod, data_dir, bench_dir, hg.OFFICIAL_RECIPES, seed=2026, variants=1)
        man_rows = list(csv.DictReader(open(man_all, newline="")))
        if len(man_rows) != 5900:
            raise RuntimeError(f"benchmark has {len(man_rows)} rows, expected 5900")
        man_nr0 = hg.derive_norow0_manifest(man_all)
        base_cases = []
        for idx, r in enumerate(man_rows):
            src_name = Path(r["source"]).name
            it = meta[src_name]
            base_cases.append({
                "idx": idx, "stem": Path(r["output"]).stem, "src_name": src_name,
                "src_path": str(data_dir / src_name),
                "mask_npy": str(bench_dir / r["mask"].replace("_mask.png", "_mask.npy")),
                "gidx": int(it["gidx"]), "sequence": it["sequence"], "fold": int(it["fold"]),
                "recipe": r["label"], "coverage": float(r["coverage"]),
                "is_rgb": (r["dtype"] == "uint8") and ("2022-" in src_name),
            })
        # same 5,900 cases as the committed side_102b per-case CSV (biharmonic rows, ungated)
        with gzip.open(args.ref_csv, "rt", newline="") as fh:
            ref = {r["image"]: r for r in csv.DictReader(fh) if r["regime"] == "ungated" and r["filler"] == "biharmonic"}
        if set(ref) != {c["stem"] for c in base_cases}:
            raise RuntimeError("benchmark stems differ from the committed side_102b per-case CSV")
        for c in base_cases:
            if abs(float(ref[c["stem"]]["coverage"]) - c["coverage"]) > 1e-9 or int(ref[c["stem"]]["fold"]) != c["fold"]:
                raise RuntimeError(f"case {c['stem']}: coverage/fold differ from the committed CSV")
        print("[1] 5,900 benchmark cases match the committed side_102b CSV (stem, coverage, fold)", flush=True)

        # NaN-poisoning leak test (fold-0 cases): hidden pixels set to NaN must not change the output
        nan_diff = {}
        for f, mode in FILLERS.items():
            mdl = load_model(mode, 0, weights_dir, dev)
            mx = 0.0
            for c in [c for c in base_cases if c["fold"] == 0][:6]:
                gt, dmax = load_gt_and_dtype_max(Path(c["src_path"]))
                mask = np.load(c["mask_npy"]).astype(bool)
                outs = []
                for poison in (False, True):
                    src = gt.copy()
                    if poison:
                        src[mask] = np.nan
                    y_in = np.where(mask, 0.0, src)
                    pr, _ = ayar_reconstruct(mdl, y_in, mask, dmax, dev)
                    pc, _ = clip_physical(pr, mask, dmax)
                    outs.append(np.where(mask, pc, gt))
                mx = max(mx, float(np.max(np.abs(outs[0] - outs[1]))))
            if mx != 0.0:
                raise RuntimeError(f"NaN-poisoning diff {mx} for {f}")
            nan_diff[f] = mx
        print(f"[1] NaN-poisoning max diff: {nan_diff}", flush=True)

        jobs = []
        for reg in [r.strip() for r in args.regimes.split(",") if r.strip()]:
            print(f"[2] regime {reg}: CPU stage on 5,900 cases ({workers} workers)", flush=True)
            reg_tmp = tmp / f"reg_{reg}"
            s1_dir = reg_tmp / "s1"
            s1_dir.mkdir(parents=True, exist_ok=True)
            cpu_jobs = [(c["idx"], c["src_path"], c["mask_npy"], reg, str(s1_dir / f"{c['stem']}.npz")) for c in base_cases]
            t_cpu = time.time()
            with ProcessPoolExecutor(max_workers=workers, initializer=_cpu_init) as ex:
                info = {d["idx"]: d for d in ex.map(_cpu_case, cpu_jobs, chunksize=8)}
            print(f"    CPU stage {time.time() - t_cpu:.0f}s", flush=True)
            cases = [{**c, **info[c["idx"]]} for c in base_cases]
            for f, mode in main_fillers.items():
                jobs.append(score_regime(reg, f, mode, cases, base_cases, s1_dir, reg_tmp, weights_dir, dev, eval_py,
                                         man_all, man_nr0, bench_dir, lam_table, eval_logs))
                print(f"    [{reg}] {f}: inference and calibration done", flush=True)
            shutil.rmtree(s1_dir, ignore_errors=True)
        print(f"[2b] evaluate.py on {2 * len(jobs)} (manifest, filler, regime) runs, 4 at a time", flush=True)
        run_eval_jobs(jobs, eval_py, man_all, man_nr0, bench_dir, eval_logs)
        for j in jobs:
            per_case += collect_rows(j, base_cases, eval_logs)

        if per_case:
            write_csv_gz(out_dir / f"ayar_faithful_per_case_{args.tag}.csv.gz", per_case)
        if not args.skip_paperlike:
            print("[3] paper-like secondary: 590 paper row masks (30-35%, <= 3 consecutive)", flush=True)
            pl_rows = run_paperlike(scar_mod, eval_py, split["items"], data_dir, weights_dir,
                                    tmp, dev, workers, eval_logs)
            write_csv_gz(out_dir / f"ayar_faithful_paperlike_per_case_{args.tag}.csv.gz", pl_rows)
        eval_logs = {k: v.replace(str(tmp), "<remote_tmp>") for k, v in eval_logs.items()}
    (out_dir / f"evaluate_stdout_ayar_faithful_{args.tag}.txt").write_text(
        "\n\n".join(f"=== {k} ===\n{v.strip()}" for k, v in eval_logs.items()) + "\n")
    (out_dir / f"eval_checks_ayar_faithful_{args.tag}.json").write_text(json.dumps(
        {"fillers": list(FILLERS), "forced_failure": ff, "nan_poisoning_max_diff": nan_diff, "oof_lambdas": lam_table,
         "elapsed_s": round(time.time() - t_start, 1)}, indent=2))
    print(f"DONE eval in {time.time() - t_start:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
