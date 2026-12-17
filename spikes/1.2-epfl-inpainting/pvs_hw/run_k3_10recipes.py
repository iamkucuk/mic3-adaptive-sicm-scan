#!/usr/bin/env python3
"""
run_k3_10recipes.py - Equal-footing K=3 static filler evaluation on all 10 official scar.py CLI
recipes (590 images x 10 recipes = 5,900 cases), scored through unmodified starter_kit/evaluate.py
--manifest both with and without row 0.

Fixes Gate-2 Findings 1 & 6:
  - Evaluates ALL 4 static fillers (`linear`, `biharmonic`, `kalman_rts`, `drunet_ft`) under BOTH
    equal-footing preprocessing regimes:
      (1) `ungated` (`gate_outliers=False` on all 4 fillers — zero outlier-row gating)
      (2) `gated`   (`gate_outliers=True`: exact same `detect_outlier_rows_2d` applied to all 4 fillers)
  - Removes silent `[obs_lo, obs_hi]` / `[0, 1]` peak clipping; bounds only to physical sensor dtype
    range `[0, 65535]` (uint16) or `[0, 255]` (uint8) and logs exact clipped-pixel counts.
  - Uses intrinsic per-filler uncertainty proxies (linear: EDT*obs_std; biharmonic: local heteroscedastic
    proxy; kalman_rts & drunet_ft: Kalman-RTS posterior std), each calibrated strictly out-of-fold.
  - Reports `pconv_k3` explicitly as not evaluated (per-fold checkpoints absent).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hw_generator as hg

Z90 = 1.645
SIG_MAX = 0.2
FILLERS = ("linear", "biharmonic", "kalman_rts", "drunet_ft", "pconv_k3")
REGIMES = ("ungated", "gated")


def _cpu_worker_init(kalman_dir: str):
    if kalman_dir not in sys.path:
        sys.path.insert(0, kalman_dir)


def _linear_2d(ch: np.ndarray, mask: np.ndarray) -> np.ndarray:
    H, W = ch.shape
    obs = ~mask
    if not obs.any():
        raise ValueError("_linear_2d: all pixels masked")
    xs = np.arange(H, dtype=np.float64)
    rec = ch.astype(np.float64, copy=True)
    for c in range(W):
        m = mask[:, c]
        if not m.any():
            continue
        o = obs[:, c]
        if o.any():
            rec[m, c] = np.interp(xs[m], xs[o], ch[o, c])
        else:
            rec[m, c] = np.nan
    if np.isnan(rec).any():
        xs_h = np.arange(W, dtype=np.float64)
        for r in range(H):
            m = np.isnan(rec[r])
            if not m.any():
                continue
            o = obs[r]
            if o.any():
                rec[r, m] = np.interp(xs_h[m], xs_h[o], ch[r, o])
    if np.isnan(rec).any():
        rec = np.where(np.isnan(rec), float(np.mean(ch[obs])), rec)
    rec[obs] = ch[obs]
    return rec


def _biharmonic_unc(ch: np.ndarray, mask: np.ndarray, rec_bih: np.ndarray, rec_lin: np.ndarray) -> np.ndarray:
    obs = ~mask
    dist = distance_transform_edt(mask)
    gy, gx = np.gradient(rec_bih)
    grad_mag = gaussian_filter(np.hypot(gy, gx), sigma=1.1)
    dis = np.abs(rec_bih - rec_lin)
    floor = 0.005 * (float(np.std(ch[obs])) or 1.0)
    u = np.sqrt((1.0 * dis) ** 2 + (0.55 * grad_mag * np.sqrt(np.maximum(dist, 0.25))) ** 2 + floor ** 2)
    u[obs] = 0.0
    return u


def _clip_physical(arr: np.ndarray, mask: np.ndarray, dtype_max: float) -> tuple[np.ndarray, int]:
    pre = arr[mask]
    n_clip = int(((pre < 0.0) | (pre > dtype_max)).sum())
    out = arr.copy()
    out[mask] = np.clip(pre, 0.0, dtype_max)
    return out, n_clip


def _cpu_case_worker(args):
    """Run linear, biharmonic, and kalman_rts under BOTH ungated and gated regimes."""
    idx, stem, src_path, mask_npy, rec_dirs, unc_raw_dirs, fold, recipe, is_rgb = args
    from skimage.restoration import inpaint_biharmonic
    import kalman_rts as kr
    import tifffile
    from PIL import Image

    p = Path(src_path)
    raw = tifffile.imread(p) if p.suffix.lower() in (".tif", ".tiff") else np.asarray(Image.open(p))
    dtype_max = 255.0 if raw.dtype == np.uint8 else 65535.0
    gt = raw[..., 0].astype(np.float64) if raw.ndim == 3 else raw.astype(np.float64)
    mask = np.load(mask_npy).astype(bool)
    y_in = np.where(mask, 0.0, gt)
    obs = ~mask

    def _save_rec(arr, path):
        if is_rgb:
            np.save(path, np.stack([arr] * 3, axis=-1))
        else:
            np.save(path, arr)

    # Precompute outlier rows once (shared identically across all 4 fillers in `gated` regime)
    gated_rows = kr.detect_outlier_rows_2d(y_in, mask) if mask.any() else np.zeros(gt.shape[0], bool)
    eff_mask_gated = mask
    if gated_rows.any() and (~(mask | gated_rows[:, None])).any():
        eff_mask_gated = mask | gated_rows[:, None]

    out_case = {
        "idx": idx, "stem": stem, "fold": fold, "recipe": recipe, "is_rgb": is_rgb,
        "src_path": src_path, "mask_npy": mask_npy, "dtype_max": dtype_max,
        "n_gated_rows": int(gated_rows.sum()),
        "regimes": {},
    }

    for regime in REGIMES:
        eff_m = eff_mask_gated if regime == "gated" else mask
        use_gate = (regime == "gated")
        if not mask.any():
            lin = bih = kal = gt.copy()
            u_lin = u_bih = u_kal = np.zeros_like(gt)
            c_lin = c_bih = c_kal = 0
        else:
            lin_raw = _linear_2d(y_in, eff_m)
            lin_raw[obs] = gt[obs]
            lin, c_lin = _clip_physical(lin_raw, mask, dtype_max)
            obs_std = float(np.std(y_in[~eff_m])) or 1.0
            u_lin = distance_transform_edt(mask) * obs_std
            u_lin[obs] = 0.0

            bih_raw = inpaint_biharmonic(y_in, eff_m).astype(np.float64)
            bih_raw[obs] = gt[obs]
            bih, c_bih = _clip_physical(bih_raw, mask, dtype_max)
            u_bih = _biharmonic_unc(y_in, mask, bih, lin)

            kal_raw, u_kal = kr.kalman_rts_reconstruct_2d(y_in, mask, gate_outliers=use_gate, clip_bounds=None)
            kal_raw[obs] = gt[obs]
            kal, c_kal = _clip_physical(kal_raw, mask, dtype_max)

        o = y_in[~eff_m]
        lo = float(o.min()) if o.size else 0.0
        rng = float(o.max() - lo) or 1.0
        x = ((kal - lo) / rng).astype(np.float32)
        s = np.clip(u_kal / rng, 0.0, SIG_MAX).astype(np.float32)

        _save_rec(lin, Path(rec_dirs[f"{regime}_linear"]) / f"{stem}.npy")
        _save_rec(bih, Path(rec_dirs[f"{regime}_biharmonic"]) / f"{stem}.npy")
        _save_rec(kal, Path(rec_dirs[f"{regime}_kalman_rts"]) / f"{stem}.npy")
        np.save(Path(unc_raw_dirs[f"{regime}_linear"]) / f"{stem}.npy", u_lin.astype(np.float32))
        np.save(Path(unc_raw_dirs[f"{regime}_biharmonic"]) / f"{stem}.npy", u_bih.astype(np.float32))
        np.save(Path(unc_raw_dirs[f"{regime}_kalman_rts"]) / f"{stem}.npy", u_kal.astype(np.float32))

        def _ratios(rec, u_map):
            if not mask.any():
                return np.array([], np.float32)
            denom = np.maximum(u_map[mask], 1e-6 * rng)
            r = np.abs(gt[mask] - rec[mask]) / denom
            step = max(1, r.size // 400)
            return r[::step].astype(np.float32)

        out_case["regimes"][regime] = {
            "x": x, "s": s, "lo": lo, "rng": rng,
            "r_linear": _ratios(lin, u_lin),
            "r_biharmonic": _ratios(bih, u_bih),
            "r_kalman_rts": _ratios(kal, u_kal),
            "clip_linear": c_lin, "clip_biharmonic": c_bih, "clip_kalman_rts": c_kal,
        }
    return out_case


def run_drunet_on_gpu(cases: list[dict], ckpt_root: Path, rec_dirs: dict, unc_raw_dirs: dict):
    """Run DRUNet fold checkpoints strictly out-of-fold on GPU for BOTH ungated and gated Stage-1 inputs."""
    import torch
    torch.set_num_threads(1)
    import torch.nn.functional as F
    from deepinv.models import DRUNet
    import tifffile
    from PIL import Image

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"    DRUNet inference device: {dev} ({torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'CPU'})", flush=True)

    def pad8(t):
        H, W = t.shape[-2:]
        ph, pw = (-H) % 8, (-W) % 8
        return F.pad(t, (0, pw, 0, ph), mode="reflect") if (ph or pw) else t

    r_dru = {reg: {} for reg in REGIMES}
    clip_dru = {reg: {} for reg in REGIMES}
    for k in (0, 1, 2):
        ck_path = ckpt_root / f"fold_{k}" / f"drunet_fold_{k}_fp16.pt"
        if not ck_path.exists():
            raise FileNotFoundError(f"Missing DRUNet fold checkpoint: {ck_path}")
        sd = torch.load(ck_path, map_location="cpu", weights_only=True)
        model = DRUNet(in_channels=1, out_channels=1, pretrained=None)
        model.load_state_dict({kk: vv.float() for kk, vv in sd.items()}, strict=True)
        model.to(dev).eval()

        fold_cases = [c for c in cases if c["fold"] == k]
        with torch.no_grad():
            for c in fold_cases:
                p = Path(c["src_path"])
                raw = tifffile.imread(p) if p.suffix.lower() in (".tif", ".tiff") else np.asarray(Image.open(p))
                gt = raw[..., 0].astype(np.float64) if raw.ndim == 3 else raw.astype(np.float64)
                mask = np.load(c["mask_npy"]).astype(bool)
                for reg in REGIMES:
                    rc = c["regimes"][reg]
                    x, s = rc["x"], rc["s"]
                    H, W = x.shape
                    inp = pad8(torch.from_numpy(np.stack([x, s])[None]).to(dev))
                    d = model.forward_unet(inp)[0, 0, :H, :W].float().cpu().numpy().astype(np.float64)
                    # Unclipped to [0, 1] observed range; bounded only to physical sensor dtype [0, dtype_max]
                    pred_raw = rc["lo"] + rc["rng"] * d
                    pred_clipped, n_clip = _clip_physical(pred_raw, mask, c["dtype_max"])
                    clip_dru[reg][c["idx"]] = n_clip
                    rec = np.where(mask, pred_clipped, gt)
                    out_p = Path(rec_dirs[f"{reg}_drunet_ft"]) / f"{c['stem']}.npy"
                    if c["is_rgb"]:
                        np.save(out_p, np.stack([rec] * 3, axis=-1))
                    else:
                        np.save(out_p, rec)
                    u_kal = np.load(Path(unc_raw_dirs[f"{reg}_kalman_rts"]) / f"{c['stem']}.npy").astype(np.float64)
                    if mask.any():
                        denom = np.maximum(u_kal[mask], 1e-6 * rc["rng"])
                        r = np.abs(gt[mask] - rec[mask]) / denom
                        step = max(1, r.size // 400)
                        r_dru[reg][c["idx"]] = r[::step].astype(np.float32)
                    else:
                        r_dru[reg][c["idx"]] = np.array([], np.float32)
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    return r_dru, clip_dru


def run_pconv_on_gpu(cases: list[dict], ckpt_root: Path, kalman_dir: str,
                     rec_dirs: dict[str, Path], unc_raw_dirs: dict[str, Path]):
    """Run Kalman-RTS-conditioned PConvUNetUnc (`pconv_k3`, team variant inspired by Ayar et al. 2025)
    per-fold checkpoints out-of-fold on GPU under BOTH equal-footing regimes (`ungated` and `gated`),
    with clip_to_obs=False and tta=False for exact parity with drunet_ft (bounded only to physical
    sensor dtype), using its own learned uncertainty head."""
    import torch
    torch.set_num_threads(1)
    import tifffile
    from PIL import Image
    if kalman_dir not in sys.path:
        sys.path.insert(0, kalman_dir)
    from pconv_model import PConvUNetUnc, pconv_reconstruct_2d
    from kalman_rts import detect_outlier_rows_2d

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"    PConv-K3 inference device: {dev} ({torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'CPU'})", flush=True)

    r_pc = {reg: {} for reg in REGIMES}
    clip_pc = {reg: {} for reg in REGIMES}
    for k in (0, 1, 2):
        ck_path = ckpt_root / f"pconv_k3_fold_{k}_fp16.pt"
        if not ck_path.exists():
            raise FileNotFoundError(f"Missing PConv-K3 fold checkpoint: {ck_path}")
        blob = torch.load(ck_path, map_location="cpu", weights_only=True)
        sd = blob["state_dict"] if "state_dict" in blob else blob
        model = PConvUNetUnc(base_ch=32, dropout=0.10)
        model.load_state_dict({kk: vv.float() for kk, vv in sd.items()}, strict=True)
        model.to(dev).eval()

        fold_cases = [c for c in cases if c["fold"] == k]
        with torch.no_grad():
            for c in fold_cases:
                p = Path(c["src_path"])
                raw = tifffile.imread(p) if p.suffix.lower() in (".tif", ".tiff") else np.asarray(Image.open(p))
                gt = raw[..., 0].astype(np.float64) if raw.ndim == 3 else raw.astype(np.float64)
                mask = np.load(c["mask_npy"]).astype(bool)
                dmg = np.where(mask, 0.0, gt)
                for reg in REGIMES:
                    rc = c["regimes"][reg]
                    if reg == "gated":
                        gated_rows = detect_outlier_rows_2d(dmg, mask)
                        cand_m = mask | gated_rows[:, None]
                        eff_mask = cand_m if (~cand_m).any() else mask
                        eff_ch = np.where(eff_mask, 0.0, dmg)
                    else:
                        eff_mask = mask
                        eff_ch = dmg
                    # Reuse already-computed Kalman-RTS mean & std for exact regime parity
                    rts_rec = np.load(rec_dirs[f"{reg}_kalman_rts"] / f"{c['stem']}.npy").astype(np.float64)
                    if rts_rec.ndim == 3:
                        rts_rec = rts_rec[..., 0]
                    rts_std = np.load(unc_raw_dirs[f"{reg}_kalman_rts"] / f"{c['stem']}.npy").astype(np.float64)
                    pred_raw, pc_std = pconv_reconstruct_2d(
                        model, eff_ch, eff_mask, device=dev, sigma_cal_factor=1.0, tta=False,
                        rts_out=(rts_rec, rts_std), clip_to_obs=False,
                    )
                    pred_clipped, n_clip = _clip_physical(pred_raw, mask, c["dtype_max"])
                    clip_pc[reg][c["idx"]] = n_clip
                    rec = np.where(mask, pred_clipped, gt)
                    out_p = Path(rec_dirs[f"{reg}_pconv_k3"]) / f"{c['stem']}.npy"
                    if c["is_rgb"]:
                        np.save(out_p, np.repeat(rec[..., None], 3, axis=-1).astype(np.float32))
                    else:
                        np.save(out_p, rec.astype(np.float32))
                    pc_std_out = np.where(mask, np.maximum(pc_std, 1e-6 * rc["rng"]), 0.0)
                    np.save(Path(unc_raw_dirs[f"{reg}_pconv_k3"]) / f"{c['stem']}.npy", pc_std_out.astype(np.float32))
                    if mask.any():
                        r = np.abs(gt[mask] - rec[mask]) / pc_std_out[mask]
                        step = max(1, r.size // 400)
                        r_pc[reg][c["idx"]] = r[::step].astype(np.float32)
                    else:
                        r_pc[reg][c["idx"]] = np.array([], np.float32)
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    return r_pc, clip_pc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--starter-kit", required=True)
    ap.add_argument("--split-manifest", required=True)
    ap.add_argument("--kalman-dir", required=True)
    ap.add_argument("--drunet-ckpt-root", required=True)
    ap.add_argument("--pconv-ckpt-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--workers", type=int, default=20)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sk = Path(args.starter_kit)
    scar_mod, _ = hg.load_organizer(sk)
    eval_py = sk / "evaluate.py"

    split_man = json.loads(Path(args.split_manifest).read_text())
    meta_by_file = {it["filename"]: it for it in split_man["items"]}
    assert len(meta_by_file) == 590

    with tempfile.TemporaryDirectory(prefix="pvs_hw_k3_eq_") as td:
        tmp = Path(td)
        bench_dir = tmp / "bench"
        print(f"[1] Running official scar.py CLI (--mode each --recipe <all 10> --seed {args.seed})...", flush=True)
        man_all = hg.organizer_cli_benchmark(
            scar_mod, Path(args.data_dir), bench_dir, hg.OFFICIAL_RECIPES, seed=args.seed, variants=1
        )
        man_rows = list(csv.DictReader(open(man_all, newline="")))
        assert len(man_rows) == 5900
        man_nr0 = hg.derive_norow0_manifest(man_all)

        rec_dirs = {f"{reg}_{m}": tmp / f"recon_{reg}_{m}" for reg in REGIMES for m in FILLERS}
        unc_raw_dirs = {f"{reg}_{m}": tmp / f"unc_raw_{reg}_{m}" for reg in REGIMES for m in ("linear", "biharmonic", "kalman_rts", "pconv_k3")}
        unc_cal_dirs = {f"{reg}_{m}": tmp / f"unc_cal_{reg}_{m}" for reg in REGIMES for m in FILLERS}
        for d in list(rec_dirs.values()) + list(unc_raw_dirs.values()) + list(unc_cal_dirs.values()):
            d.mkdir(parents=True, exist_ok=True)

        jobs = []
        for idx, r in enumerate(man_rows):
            src_name = Path(r["source"]).name
            it = meta_by_file[src_name]
            src_path = Path(args.data_dir) / src_name
            stem = Path(r["output"]).stem
            mask_npy = str(bench_dir / r["mask"].replace("_mask.png", "_mask.npy"))
            is_rgb = (r["dtype"] == "uint8") and ("2022-" in src_name)
            jobs.append((idx, stem, str(src_path), mask_npy,
                         {k: str(v) for k, v in rec_dirs.items()},
                         {k: str(v) for k, v in unc_raw_dirs.items()},
                         int(it["fold"]), r["label"], is_rgb))

        print(f"[2] Running linear + biharmonic + kalman_rts (ungated & gated) on 5,900 cases ({args.workers} workers)...", flush=True)
        t_cpu = time.time()
        cases = []
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_cpu_worker_init,
                                 initargs=(args.kalman_dir,)) as ex:
            for c in ex.map(_cpu_case_worker, jobs, chunksize=8):
                cases.append(c)
        cases.sort(key=lambda c: c["idx"])
        print(f"    CPU fillers done in {time.time() - t_cpu:.1f}s", flush=True)

        print("[3a] Running DRUNet fold checkpoints out-of-fold on GPU (ungated & gated)...", flush=True)
        t_gpu = time.time()
        r_dru, clip_dru = run_drunet_on_gpu(cases, Path(args.drunet_ckpt_root), rec_dirs, unc_raw_dirs)
        print(f"    DRUNet GPU inference done in {time.time() - t_gpu:.1f}s", flush=True)

        print("[3b] Running Ayar et al. (2025) PConv-UNet-Unc (pconv_k3) fold checkpoints out-of-fold on GPU...", flush=True)
        t_pc = time.time()
        r_pc, clip_pc = run_pconv_on_gpu(cases, Path(args.pconv_ckpt_root), args.kalman_dir, rec_dirs, unc_raw_dirs)
        print(f"    PConv-K3 GPU inference done in {time.time() - t_pc:.1f}s", flush=True)

        print("[4] Fitting OOF conformal lambdas and writing intrinsic uncertainty maps...", flush=True)
        lam_table = {}
        for reg in REGIMES:
            lam_table[reg] = {}
            for m in FILLERS:
                lam_table[reg][m] = {}
                for rc in hg.OFFICIAL_RECIPES:
                    lam_table[reg][m][rc] = {}
                    for k in (0, 1, 2):
                        pools = []
                        for c in cases:
                            if c["recipe"] == rc and c["fold"] != k:
                                if m == "drunet_ft":
                                    arr = r_dru[reg][c["idx"]]
                                elif m == "pconv_k3":
                                    arr = r_pc[reg][c["idx"]]
                                else:
                                    arr = c["regimes"][reg][f"r_{m}"]
                                if arr.size:
                                    pools.append(arr)
                        if not pools:
                            raise RuntimeError(f"Empty OOF calibration pool for {reg}/{m}/{rc}/fold{k}")
                        lam_table[reg][m][rc][str(k)] = float(np.quantile(np.concatenate(pools), 0.90))
                for c in cases:
                    u_src = "kalman_rts" if m == "drunet_ft" else m
                    u_raw = np.load(unc_raw_dirs[f"{reg}_{u_src}"] / f"{c['stem']}.npy").astype(np.float64)
                    lam = lam_table[reg][m][c["recipe"]][str(c["fold"])]
                    np.save(unc_cal_dirs[f"{reg}_{m}"] / f"{c['stem']}.npy", (lam * u_raw / Z90).astype(np.float32))

        print("[5] Scoring all 5 fillers x 2 regimes via unmodified evaluate.py --manifest...", flush=True)
        per_case_rows = []
        eval_logs = {}
        pconv_train_meta_p = Path(args.pconv_ckpt_root) / "pconv_k3_train_summary.json"
        pconv_train_meta = json.loads(pconv_train_meta_p.read_text()) if pconv_train_meta_p.exists() else {}
        summary = {
            "version": "v2_equal_footing_unclipped_with_pconv_k3",
            "scar_sha256": hg.SCAR_SHA256,
            "evaluate_sha256": hg.EVAL_SHA256,
            "seed": args.seed,
            "n_images": 590,
            "n_recipes": len(hg.OFFICIAL_RECIPES),
            "n_cases_per_filler": len(man_rows),
            "pconv_k3": {
                "status": "evaluated out-of-fold on all 5,900 cases (ungated & gated)",
                "paper_reference": "Ayar et al. (2025) Small Methods DOI 10.1002/smtd.202501080 (~43 dB on 815-image dataset; 39.30 dB real partial scan vs full scan)",
                "train_summary": pconv_train_meta,
            },
            "oof_lambdas": lam_table,
            "regimes": {},
        }
        for reg in REGIMES:
            summary["regimes"][reg] = {}
            for m in FILLERS:
                key = f"{reg}_{m}"
                csv_all = tmp / f"eval_{key}_all.csv"
                csv_nr0 = tmp / f"eval_{key}_norow0.csv"
                out_all = hg.run_evaluate(eval_py, man_all, rec_dirs[key], unc_cal_dirs[key], csv_all, cwd=bench_dir)
                out_nr0 = hg.run_evaluate(eval_py, man_nr0, rec_dirs[key], unc_cal_dirs[key], csv_nr0, cwd=bench_dir)
                eval_logs[f"{key}_all"] = out_all
                eval_logs[f"{key}_norow0"] = out_nr0

                ra_map = {r["image"]: r for r in csv.DictReader(open(csv_all, newline=""))}
                rn_map = {r["image"]: r for r in csv.DictReader(open(csv_nr0, newline=""))}
                m_rows = []
                for idx, r in enumerate(man_rows):
                    stem = Path(r["output"]).stem
                    src_name = Path(r["source"]).name
                    it = meta_by_file[src_name]
                    ra, rn = ra_map[stem], rn_map[stem]
                    if m == "drunet_ft":
                        n_clip = clip_dru[reg][idx]
                    elif m == "pconv_k3":
                        n_clip = clip_pc[reg][idx]
                    else:
                        n_clip = cases[idx]["regimes"][reg][f"clip_{m}"]
                    row_out = {
                        "regime": reg, "filler": m, "image": stem, "filename": src_name,
                        "gidx": int(it["gidx"]), "sequence": it["sequence"], "fold": int(it["fold"]),
                        "recipe": r["label"], "coverage": float(r["coverage"]),
                        "n_clipped_px": int(n_clip),
                    }
                    for col in ("missing_fraction", "MSE", "PSNR", "SSIM", "MAE", "NRMSE", "max_error",
                                "full_PSNR", "gradient_Pearson", "distribution_distance", "spectrum_error",
                                "uncertainty_vs_error_Pearson", "coverage_90"):
                        va, vn = ra.get(col, ""), rn.get(col, "")
                        row_out[col] = float(va) if va not in ("", "inf") else (float("inf") if va == "inf" else float("nan"))
                        row_out[f"nr0_{col}"] = float(vn) if vn not in ("", "inf") else (float("inf") if vn == "inf" else float("nan"))
                    m_rows.append(row_out)
                per_case_rows.extend(m_rows)

                def _agg(rs):
                    def _mean(k):
                        vals = [x[k] for x in rs if np.isfinite(x[k])]
                        return float(np.mean(vals)) if vals else float("nan")
                    return {
                        "n": len(rs),
                        "coverage_mean": _mean("coverage"),
                        "PSNR": _mean("PSNR"), "nr0_PSNR": _mean("nr0_PSNR"),
                        "SSIM": _mean("SSIM"), "nr0_SSIM": _mean("nr0_SSIM"),
                        "MAE": _mean("MAE"), "NRMSE": _mean("NRMSE"), "max_error": _mean("max_error"),
                        "gradient_Pearson": _mean("gradient_Pearson"),
                        "spectrum_error": _mean("spectrum_error"),
                        "uncertainty_vs_error_Pearson": _mean("uncertainty_vs_error_Pearson"),
                        "coverage_90": _mean("coverage_90"), "nr0_coverage_90": _mean("nr0_coverage_90"),
                        "clipped_px_total": int(sum(x["n_clipped_px"] for x in rs)),
                    }

                by_rec = {rc: _agg([x for x in m_rows if x["recipe"] == rc]) for rc in hg.OFFICIAL_RECIPES}
                by_cov = {
                    "low_0_20": _agg([x for x in m_rows if x["coverage"] < 0.20]),
                    "mid_20_55": _agg([x for x in m_rows if 0.20 <= x["coverage"] < 0.55]),
                    "high_55_100": _agg([x for x in m_rows if x["coverage"] >= 0.55]),
                }
                summary["regimes"][reg][m] = {"pooled": _agg(m_rows), "per_recipe": by_rec, "per_coverage_band": by_cov}
                pobj = summary["regimes"][reg][m]["pooled"]
                print(f"    [{reg:7s}] {m:10s}: PSNR={pobj['PSNR']:.3f} (nr0={pobj['nr0_PSNR']:.3f}) "
                      f"cov90={pobj['coverage_90']:.3f} u_r={pobj['uncertainty_vs_error_Pearson']:.3f} "
                      f"clipped_px={pobj['clipped_px_total']}", flush=True)

    summary["elapsed_s"] = round(time.time() - t0, 2)
    with gzip.open(out_dir / "k3_10recipes_per_case.csv.gz", "wt", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per_case_rows[0].keys()))
        w.writeheader()
        w.writerows(per_case_rows)
    (out_dir / "k3_10recipes_summary.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "evaluate_stdout_k3.txt").write_text(
        "\n\n".join(f"=== {k} ===\n{v.strip()}" for k, v in eval_logs.items()) + "\n"
    )
    print(f"Done equal-footing K=3 10-recipe in {time.time() - t0:.1f}s -> {out_dir / 'k3_10recipes_summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
