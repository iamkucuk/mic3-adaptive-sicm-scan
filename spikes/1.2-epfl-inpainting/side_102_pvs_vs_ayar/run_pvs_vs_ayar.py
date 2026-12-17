#!/usr/bin/env python3
"""
run_pvs_vs_ayar.py - Side study 1.2: Hardware-faithful Line-Skip PVS vs Ayar et al. (2025) Partial-CNN.

Runs the pre-registered single-factor factorial comparison (PREREG.md) at the exact line-skipping
budgets used by pvs_hw (B=0.50 and B=0.25) on:
  - Primary set: 4 timestamped live-cell SICM sequences (391 frames, 200x300 uint16),
    strictly out-of-fold for frozen Ayar weights (row a: paper, row b: 10recipe) and LOSO for PVS.
  - Secondary reference A: organizer-default fixed-line-count masks (undersampled_2x / undersampled_4x)
    on the same 391 frames (explicitly logged as exceeding pvs_hw's skip-overhead time model, with nr0).
  - Secondary reference B: 3 untimestamped stale-prior sequences (153 frames, incl. 256x256).

Every frame of every arm is round-tripped through unmodified starter_kit/scar.py (to_organizer_case)
and scored via unmodified starter_kit/evaluate.py --manifest (0 skipped rows asserted).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
for _p in (
    str(PARENT / "pvs_hw"),
    str(PARENT / "side_102b" / "ayar_faithful"),
    str(PARENT / "side_102b"),
    str(PARENT),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import hw_generator as hg  # noqa: E402
import pvs  # noqa: E402
import run_pvs_loso as rpl  # noqa: E402
from eval_ayar_faithful import (  # noqa: E402
    EXPECTED_SPLIT_SHA256,
    ayar_reconstruct,
    load_model,
    sha256_file,
)
from models_102b import biharmonic_2d, clip_physical, state_dict_sha256  # noqa: E402


PRIMARY_SEQS = list(rpl.SCORED_SEQS)
STALE_SEQS = list(rpl.STALE_SEQS)
BUDGETS = [("B50", 0.50, "undersampled_2x"), ("B25", 0.25, "undersampled_4x")]
EVAL_METRIC_COLS = (
    "missing_fraction",
    "MSE",
    "PSNR",
    "SSIM",
    "Pearson",
    "MAE",
    "NRMSE",
    "max_error",
    "full_MSE",
    "full_PSNR",
    "full_SSIM",
    "full_Pearson",
    "gradient_Pearson",
    "distribution_distance",
    "spectrum_error",
)


def _cpu_init() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    torch.set_num_threads(1)


def _bih_worker(args):
    key, gt, mask, dmax = args
    y_in = np.where(mask, 0.0, gt)
    t0 = time.perf_counter()
    raw = biharmonic_2d(y_in, mask)
    dt_ms = (time.perf_counter() - t0) * 1e3
    pred_c, n_clip = clip_physical(raw, mask, dmax)
    rec = np.where(mask, pred_c, gt)
    return key, rec, int(n_clip), float(dt_ms)


def write_csv_gz(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise RuntimeError(f"Refusing to write empty CSV: {path}")
    with open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
        tw = io.TextIOWrapper(gz, newline="", encoding="utf-8")
        w = csv.DictWriter(tw, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
        tw.flush()
        tw.detach()


def dtype_max_of(raw_arr: np.ndarray) -> float:
    if raw_arr.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image, got shape {raw_arr.shape}")
    if raw_arr.dtype == np.uint16:
        return 65535.0
    if raw_arr.dtype == np.uint8:
        return 255.0
    raise ValueError(f"Unsupported image dtype: {raw_arr.dtype}")


def run_forced_failure_checks(model_paper, dev) -> dict:
    """Rule 1: all-masked, NaN, zero-variance, and over-budget raster schedule must raise."""
    y = np.linspace(0.0, 1000.0, 32 * 32).reshape(32, 32)
    m_all = np.ones((32, 32), bool)
    m_part = np.zeros((32, 32), bool)
    m_part[8:16] = True
    y_nan = y.copy()
    y_nan[0, 0] = np.nan
    y_zero = np.full((32, 32), 42.0)

    out = {}
    for tag, arr, msk in (
        ("ayar_all_masked", y, m_all),
        ("ayar_nan_observed", y_nan, m_part),
        ("ayar_zero_variance", y_zero, m_part),
    ):
        try:
            ayar_reconstruct(model_paper, arr, msk, 65535.0, dev)
        except ValueError as exc:
            out[tag] = f"raised ValueError: {exc}"
            continue
        raise AssertionError(f"Forced-failure check FAILED: {tag} did not raise ValueError")

    for tag, arr, msk in (
        ("biharmonic_all_masked", y, m_all),
        ("biharmonic_nan_observed", y_nan, m_part),
        ("biharmonic_zero_variance", y_zero, m_part),
    ):
        try:
            biharmonic_2d(arr, msk)
        except ValueError as exc:
            out[tag] = f"raised ValueError: {exc}"
            continue
        raise AssertionError(f"Forced-failure check FAILED: {tag} did not raise ValueError")

    # Over-budget raster schedule check (ScanViolation)
    class _OverBudgetPol:
        def begin_frame(self, shape, profile, ages_before, budget, history):
            self.H = shape[0]

        def next_line(self, y_idx, values, valid, role):
            return (y_idx + 1, "fill") if y_idx + 1 < self.H else None

    prof = rpl.make_profile("raster", 0.50)
    try:
        hg.simulate_raster(y, _OverBudgetPol(), prof, np.zeros(32, int), time_budget=10.0)
    except hg.ScanViolation as exc:
        out["raster_over_budget"] = f"raised ScanViolation: {exc}"
    else:
        raise AssertionError("Forced-failure check FAILED: over-budget raster did not raise ScanViolation")

    return out


def score_arm_cli(
    scar_mod,
    eval_py: Path,
    case_dir: Path,
    seq_data: dict,
    arm_frames: dict[str, list[dict]],
    dataset_tag: str,
    budget_tag: str,
    budget_frac: float,
    arm_id: str,
    compute_nr0: bool = False,
) -> tuple[list[dict], str, str | None]:
    """Write organizer cases, run unmodified evaluate.py --manifest with relative paths, return rows + stdout."""
    rec_dir = case_dir / "recon"
    rec_dir.mkdir(parents=True, exist_ok=True)
    man_rows = []
    meta_by_stem = {}

    for seq_name, items in arm_frames.items():
        sd = seq_data[seq_name]
        for t, item in enumerate(items):
            src_p = sd["paths"][t]
            raw = sd["raw"][t]
            stem = f"{seq_name}_f{t:03d}__{arm_id}"
            row = hg.to_organizer_case(
                scar_mod,
                item["mask"],
                raw,
                str(src_p.resolve()),
                case_dir,
                stem,
                label=f"{dataset_tag}_{budget_tag}_{arm_id}",
                seed=2026 + t,
                telemetry={
                    "dataset": dataset_tag,
                    "budget_tag": budget_tag,
                    "budget_frac": budget_frac,
                    "arm": arm_id,
                    "sequence": seq_name,
                    "frame_index": t,
                    "fold": item["fold"],
                    "lines_traversed": item["lines_traversed"],
                    "time_total": round(float(item["time_total"]), 6),
                    "time_budget": round(float(item["time_budget"]), 6),
                },
                clean_path=src_p,
            )
            man_rows.append(row)
            np.save(rec_dir / f"{stem}.npy", item["recon"])
            meta_by_stem[stem] = {
                "dataset": dataset_tag,
                "budget_tag": budget_tag,
                "budget_frac": budget_frac,
                "arm": arm_id,
                "row_choice": item["row_choice"],
                "filler": item["filler"],
                "sequence": seq_name,
                "frame_index": t,
                "filename": src_p.name,
                "fold": int(item["fold"]),
                "lines_traversed": int(item["lines_traversed"]),
                "time_total": float(item["time_total"]),
                "time_budget": float(item["time_budget"]),
                "over_budget": int(item["time_total"] > item["time_budget"] + 1e-9),
                "n_audit_rows": int(item["n_audit_rows"]),
                "n_clipped_px": int(item["n_clipped_px"]),
                "hole_mask0_px": int(item["hole_mask0_px"]),
                "fill_ms": float(item["fill_ms"]),
                "plan_ms": float(item["plan_ms"]),
            }

    extra_cols = [
        "dataset", "budget_tag", "budget_frac", "arm", "sequence",
        "frame_index", "fold", "lines_traversed", "time_total", "time_budget",
    ]
    hg.write_manifest(case_dir / "manifest.csv", man_rows, extra_cols=extra_cols)
    # Relative paths keep verbatim evaluate.py stdout free of host filesystem paths
    out_all = hg.run_evaluate(eval_py, "manifest.csv", "recon", None, "eval_all.csv", cwd=case_dir)
    rows_all = {r["image"]: r for r in csv.DictReader(open(case_dir / "eval_all.csv", newline=""))}

    out_nr0 = None
    rows_nr0 = None
    if compute_nr0:
        hg.derive_norow0_manifest(case_dir / "manifest.csv", out_name="manifest_norow0.csv")
        out_nr0 = hg.run_evaluate(eval_py, "manifest_norow0.csv", "recon", None, "eval_norow0.csv", cwd=case_dir)
        rows_nr0 = {r["image"]: r for r in csv.DictReader(open(case_dir / "eval_norow0.csv", newline=""))}

    combined = []
    for stem, meta in meta_by_stem.items():
        ra = rows_all[stem]
        rec_row = dict(meta)
        for col in EVAL_METRIC_COLS:
            val = ra.get(col, "")
            rec_row[col] = float("inf") if val == "inf" else (float("nan") if val == "" else float(val))
        if rows_nr0 is not None:
            rn = rows_nr0[stem]
            for col in ("missing_fraction", "PSNR", "SSIM", "full_PSNR", "full_SSIM", "MAE"):
                val = rn.get(col, "")
                rec_row[f"nr0_{col}"] = float("inf") if val == "inf" else (float("nan") if val == "" else float(val))
        combined.append(rec_row)

    shutil.rmtree(case_dir)
    return combined, out_all, out_nr0


def _pvs_bridge_allobs_sequence(pvs_outs, dmax_list):
    """Apply pvs.bridge using ALL physically measured rows (~rec.mask, including audit rows)."""
    rho_state = 1.5
    out = []
    for t, o in enumerate(pvs_outs):
        rec = o.record
        usable = ~rec.mask
        t0 = time.perf_counter()
        rho, rho_ok = pvs.estimate_rho(rec.values, usable, default=rho_state)
        if rho_ok:
            rho_state = rho
        S, _, _ = pvs.bridge(rec.values, usable, rho)
        dt_ms = (time.perf_counter() - t0) * 1e3
        pred_c, n_clip = clip_physical(S, rec.mask, dmax_list[t])
        recon = np.where(rec.mask, pred_c, rec.values)
        out.append((recon, n_clip, dt_ms))
    return out


def _ayar_fill_sequence(model, frames, masks, dmax_list, dev):
    out = []
    for t, (gt, mask, dmax) in enumerate(zip(frames, masks, dmax_list)):
        y_in = np.where(mask, 0.0, gt)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        pred_raw, mfin = ayar_reconstruct(model, y_in, mask, dmax, dev)
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1e3
        pred_c, n_clip = clip_physical(pred_raw, mask, dmax)
        recon = np.where(mask, pred_c, gt)
        h0 = int((mask & ~mfin).sum())
        out.append((recon, n_clip, h0, dt_ms))
    return out


def _closedloop_pvs_ayar_sequence(model, frames, dmax_list, prof, T, cfg, dev):
    """Closed-loop RasterPVS where frame t-1's Ayar reconstruction is fed back as pol.prior."""
    H, W = frames[0].shape
    pol = pvs.RasterPVS(pvs.PVSConfig(**{**cfg.__dict__}), seed=2026)
    ages = np.zeros(H, int)
    out = []
    for t, (truth, dmax) in enumerate(zip(frames, dmax_list)):
        rec = hg.simulate_raster(truth, pol, prof, ages, T)
        ages = rec.ages_after
        plan_ms = float(pol.log.get("plan_s", 0.0)) * 1e3
        y_in = np.where(rec.mask, 0.0, truth)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        pred_raw, mfin = ayar_reconstruct(model, y_in, rec.mask, dmax, dev)
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1e3
        pred_c, n_clip = clip_physical(pred_raw, rec.mask, dmax)
        recon = np.where(rec.mask, pred_c, truth)
        h0 = int((rec.mask & ~mfin).sum())
        pol.end_frame(recon)
        out.append((rec, recon, n_clip, h0, dt_ms, plan_ms))
    return out


def verify_pvs_anchor(primary_rows: list[dict], loso_csv: Path) -> dict:
    """Assert pvs_shipped and uniform__bridge match committed pvs_hw/results/loso_per_frame.csv.gz."""
    ref = {}
    with gzip.open(loso_csv, "rt", newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["kind"] != "raster" or r["method"] not in ("pvs", "uniform"):
                continue
            btag = "B50" if float(r["budget_frac"]) > 0.4 else "B25"
            arm = "pvs_shipped" if r["method"] == "pvs" else "uniform__bridge"
            key = (btag, arm, r["sequence"], int(r["frame_index"]))
            ref[key] = r

    max_dpsnr = 0.0
    max_dfpsnr = 0.0
    max_dssim = 0.0
    n_checked = 0
    for r in primary_rows:
        if r["arm"] not in ("pvs_shipped", "uniform__bridge"):
            continue
        key = (r["budget_tag"], r["arm"], r["sequence"], int(r["frame_index"]))
        if key not in ref:
            raise AssertionError(f"Anchor missing key {key}")
        rr = ref[key]
        if int(rr["lines_traversed"]) != int(r["lines_traversed"]):
            raise AssertionError(f"Anchor lines mismatch at {key}: got {r['lines_traversed']} vs {rr['lines_traversed']}")
        max_dpsnr = max(max_dpsnr, abs(float(r["PSNR"]) - float(rr["PSNR"])))
        max_dfpsnr = max(max_dfpsnr, abs(float(r["full_PSNR"]) - float(rr["full_PSNR"])))
        max_dssim = max(max_dssim, abs(float(r["SSIM"]) - float(rr["SSIM"])))
        n_checked += 1

    if n_checked != 391 * 2 * 2:
        raise AssertionError(f"Anchor checked {n_checked} rows, expected {391 * 2 * 2}")
    if max_dpsnr > 1e-5 or max_dfpsnr > 1e-5 or max_dssim > 1e-6:
        raise AssertionError(
            f"Anchor tolerance exceeded: max_dpsnr={max_dpsnr:.3e}, max_dfpsnr={max_dfpsnr:.3e}, max_dssim={max_dssim:.3e}"
        )
    return {
        "n_checked": n_checked,
        "max_abs_dPSNR": max_dpsnr,
        "max_abs_dfull_PSNR": max_dfpsnr,
        "max_abs_dSSIM": max_dssim,
        "pass": True,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--starter-kit", required=True)
    ap.add_argument("--split-manifest", required=True)
    ap.add_argument("--loso-summary", required=True)
    ap.add_argument("--loso-csv", required=True)
    ap.add_argument("--weights-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tmp-dir", required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    t_start = time.time()
    _cpu_init()
    workers = min(int(args.workers), 8)
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for Ayar inference")
    dev = torch.device("cuda")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(args.tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir).resolve()
    weights_dir = Path(args.weights_dir)
    eval_py = (Path(args.starter_kit) / "evaluate.py").resolve()

    scar_mod, _ = hg.load_organizer(args.starter_kit)
    sp_path = Path(args.split_manifest)
    if sha256_file(sp_path) != EXPECTED_SPLIT_SHA256:
        raise RuntimeError("split manifest SHA-256 mismatch")
    split = json.loads(sp_path.read_text(encoding="utf-8"))
    seq_fold = {k: int(v) for k, v in split["sequence_fold"].items()}
    loso_sum = json.loads(Path(args.loso_summary).read_text(encoding="utf-8"))
    loso_sel = loso_sum["loso_selection"]

    # Step 0: Verify zero sequence leakage on all 6 frozen Ayar checkpoints & record hashes
    ckpt_info = {}
    for mode in ("paper", "10recipe"):
        for k in (0, 1, 2):
            p = weights_dir / f"ayar_faithful_{mode}_fold_{k}.pt"
            blob = torch.load(p, map_location="cpu", weights_only=True)
            mt = blob["meta"]
            fobj = next(x for x in split["folds"] if int(x["fold"]) == k)
            if set(mt["fit_sequences"]) & set(fobj["test_sequences"]) or set(mt["val_sequences"]) & set(fobj["test_sequences"]):
                raise RuntimeError(f"Leakage in {mode} fold {k}: test sequence in fit/val")
            if sorted(mt["test_sequences"]) != sorted(fobj["test_sequences"]):
                raise RuntimeError(f"Test sequence mismatch in {mode} fold {k}")
            ckpt_info[f"{mode}_fold_{k}"] = {
                "file_sha256": sha256_file(p),
                "state_dict_sha256": state_dict_sha256(blob["state_dict"]),
                "steps": int(mt.get("steps", -1)),
                "wall_s": float(mt.get("wall_s", float("nan"))),
                "test_sequences": sorted(mt["test_sequences"]),
            }
    print("[0] Zero-leakage check PASS on all 6 frozen Ayar checkpoints", flush=True)

    # Load frozen models onto GPU (6 tiny models * ~15 MB = ~90 MB total << 8 GB limit)
    models = {
        mode: {k: load_model(mode, k, weights_dir, dev) for k in (0, 1, 2)}
        for mode in ("paper", "10recipe")
    }
    ff = run_forced_failure_checks(models["paper"][0], dev)
    (out_dir / "forced_failure.json").write_text(json.dumps(ff, indent=2), encoding="utf-8")
    print(f"[0] Forced-failure checks PASS ({len(ff)} checks)", flush=True)

    # Warm up cuDNN kernels on synthetic 200x300 and 256x256 inputs before timing
    for shape in ((200, 300), (256, 256)):
        y_w = np.linspace(0.0, 65535.0, shape[0] * shape[1]).reshape(shape)
        m_w = np.zeros(shape, bool)
        m_w[1::2] = True
        for _ in range(3):
            ayar_reconstruct(models["paper"][0], np.where(m_w, 0.0, y_w), m_w, 65535.0, dev)
        torch.cuda.synchronize()

    # Load primary (4 timestamped seqs = 391 frames) and secondary stale (3 seqs = 153 frames)
    prim_data = rpl.load_sequences(data_dir, scar_mod, PRIMARY_SEQS)
    stale_data = rpl.load_sequences(data_dir, scar_mod, STALE_SEQS)
    print(
        f"[1] Loaded primary={sum(len(d['frames']) for d in prim_data.values())} frames, "
        f"stale={sum(len(d['frames']) for d in stale_data.values())} frames",
        flush=True,
    )

    eval_stdouts = {}
    primary_rows = []
    org_default_rows = []
    stale_rows = []

    def _run_suite(dataset_tag: str, seqs: list[str], seq_data: dict, include_closedloop: bool, include_org: bool):
        suite_rows = []
        org_rows = []
        for btag, B, org_recipe in BUDGETS:
            tag = f"raster_{btag}"
            print(f"\n=== [{dataset_tag}] {tag} (B={B}) ===", flush=True)
            # Storage: arms[arm_id][seq_name] = list of per-frame dicts
            arms: dict[str, dict[str, list[dict]]] = {}

            def _put(arm_id, s, item):
                arms.setdefault(arm_id, {}).setdefault(s, []).append(item)

            bih_jobs = []  # (arm_id, seq_name, t, gt, mask, dmax)
            bih_meta = {}

            for s in seqs:
                sd = seq_data[s]
                frames = sd["frames"]
                dmax_list = [dtype_max_of(raw) for raw in sd["raw"]]
                H, W = frames[0].shape
                fold = seq_fold[s]
                prof = rpl.make_profile("raster", B)
                T = B * hg.dense_time(prof, (H, W))

                if dataset_tag == "primary":
                    sel_s = loso_sel[tag]["per_heldout_seq"][s]
                    cfg = pvs.PVSConfig(kappa=sel_s["kappa"], tau=sel_s["tau"])
                    lam_prior = sel_s["lam_prior"]
                    lam_uni = sel_s["lam_groups_uniform"]
                else:
                    c4 = loso_sel[tag]["all4_for_stale_stress"]
                    cfg = pvs.PVSConfig(kappa=c4["kappa"], tau=c4["tau"])
                    lam_prior = 1.5
                    lam_uni = 1.5

                # 1. PVS shipped
                pvs_outs = list(pvs.run_sequence(frames, "raster", "pvs", prof, T, cfg=cfg, seed=2026, lam_offline=lam_prior))
                pvs_masks = [o.record.mask for o in pvs_outs]
                for t, o in enumerate(pvs_outs):
                    rec = o.record
                    oo_clip = int(((o.recon[rec.mask] < 0.0) | (o.recon[rec.mask] > dmax_list[t])).sum())
                    _put("pvs_shipped", s, {
                        "mask": rec.mask, "recon": o.recon, "fold": fold,
                        "row_choice": "pvs_shipped", "filler": "pvs_shipped",
                        "lines_traversed": rec.lines_traversed, "time_total": rec.time_total,
                        "time_budget": rec.time_budget, "n_audit_rows": int(rec.audit[:, 0].sum()),
                        "n_clipped_px": oo_clip, "hole_mask0_px": 0,
                        "fill_ms": float(o.diag.get("fill_s", 0.0)) * 1e3,
                        "plan_ms": float(o.diag.get("plan_s", 0.0)) * 1e3,
                    })

                # 2. PVS spatial (primary only, isolates temporal fusion vs pvs_shipped)
                if dataset_tag == "primary":
                    sp_outs = list(pvs.run_sequence(frames, "raster", "pvs_spatial", prof, T, cfg=cfg, seed=2026, lam_offline=lam_prior))
                    for t, o in enumerate(sp_outs):
                        rec = o.record
                        oo_clip = int(((o.recon[rec.mask] < 0.0) | (o.recon[rec.mask] > dmax_list[t])).sum())
                        _put("pvs_spatial", s, {
                            "mask": rec.mask, "recon": o.recon, "fold": fold,
                            "row_choice": "pvs_spatial", "filler": "pvs_spatial_bridge",
                            "lines_traversed": rec.lines_traversed, "time_total": rec.time_total,
                            "time_budget": rec.time_budget, "n_audit_rows": int(rec.audit[:, 0].sum()),
                            "n_clipped_px": oo_clip, "hole_mask0_px": 0,
                            "fill_ms": float(o.diag.get("fill_s", 0.0)) * 1e3,
                            "plan_ms": float(o.diag.get("plan_s", 0.0)) * 1e3,
                        })

                # 3. PVS rows + spatial bridge seeing ALL observed rows (~rec.mask, incl. audit rows)
                br_all = _pvs_bridge_allobs_sequence(pvs_outs, dmax_list)
                for t, (o, (rec_img, n_clip, dt_ms)) in enumerate(zip(pvs_outs, br_all)):
                    rec = o.record
                    _put("pvs_rows__bridge_allobs", s, {
                        "mask": rec.mask, "recon": rec_img, "fold": fold,
                        "row_choice": "pvs_shipped", "filler": "pvs_bridge_allobs",
                        "lines_traversed": rec.lines_traversed, "time_total": rec.time_total,
                        "time_budget": rec.time_budget, "n_audit_rows": int(rec.audit[:, 0].sum()),
                        "n_clipped_px": n_clip, "hole_mask0_px": 0,
                        "fill_ms": dt_ms, "plan_ms": float(o.diag.get("plan_s", 0.0)) * 1e3,
                    })

                # 4. PVS rows + Ayar (paper row a & 10recipe row b)
                for mode, arm_id in (("paper", "pvs_rows__ayar_paper"), ("10recipe", "pvs_rows__ayar_10recipe")):
                    ay_out = _ayar_fill_sequence(models[mode][fold], frames, pvs_masks, dmax_list, dev)
                    for t, (o, (rec_img, n_clip, h0, dt_ms)) in enumerate(zip(pvs_outs, ay_out)):
                        rec = o.record
                        _put(arm_id, s, {
                            "mask": rec.mask, "recon": rec_img, "fold": fold,
                            "row_choice": "pvs_shipped", "filler": f"ayar2025_pcnn_{mode}",
                            "lines_traversed": rec.lines_traversed, "time_total": rec.time_total,
                            "time_budget": rec.time_budget, "n_audit_rows": int(rec.audit[:, 0].sum()),
                            "n_clipped_px": n_clip, "hole_mask0_px": h0,
                            "fill_ms": dt_ms, "plan_ms": float(o.diag.get("plan_s", 0.0)) * 1e3,
                        })

                # 5. PVS rows + Biharmonic (queued for parallel CPU pool)
                for t, o in enumerate(pvs_outs):
                    rec = o.record
                    k_job = ("pvs_rows__biharmonic", s, t)
                    bih_jobs.append((k_job, frames[t], rec.mask, dmax_list[t]))
                    bih_meta[k_job] = {
                        "mask": rec.mask, "fold": fold,
                        "row_choice": "pvs_shipped", "filler": "biharmonic",
                        "lines_traversed": rec.lines_traversed, "time_total": rec.time_total,
                        "time_budget": rec.time_budget, "n_audit_rows": int(rec.audit[:, 0].sum()),
                        "plan_ms": float(o.diag.get("plan_s", 0.0)) * 1e3,
                    }

                # 6. Closed-loop PVS + Ayar row a (primary only)
                if include_closedloop:
                    cl_out = _closedloop_pvs_ayar_sequence(models["paper"][fold], frames, dmax_list, prof, T, cfg, dev)
                    for t, (rec, rec_img, n_clip, h0, dt_ms, plan_ms) in enumerate(cl_out):
                        _put("pvs_closedloop__ayar_paper", s, {
                            "mask": rec.mask, "recon": rec_img, "fold": fold,
                            "row_choice": "pvs_closedloop_ayar_paper", "filler": "ayar2025_pcnn_paper",
                            "lines_traversed": rec.lines_traversed, "time_total": rec.time_total,
                            "time_budget": rec.time_budget, "n_audit_rows": int(rec.audit[:, 0].sum()),
                            "n_clipped_px": n_clip, "hole_mask0_px": h0,
                            "fill_ms": dt_ms, "plan_ms": plan_ms,
                        })

                # 7. Equal-time Uniform rows + bridge / Ayar (a, b) / biharmonic
                uni_outs = list(pvs.run_sequence(frames, "raster", "uniform", prof, T, lam_offline=lam_uni))
                uni_masks = [o.record.mask for o in uni_outs]
                for t, o in enumerate(uni_outs):
                    rec = o.record
                    oo_clip = int(((o.recon[rec.mask] < 0.0) | (o.recon[rec.mask] > dmax_list[t])).sum())
                    _put("uniform__bridge", s, {
                        "mask": rec.mask, "recon": o.recon, "fold": fold,
                        "row_choice": "uniform_equal_time", "filler": "pvs_bridge",
                        "lines_traversed": rec.lines_traversed, "time_total": rec.time_total,
                        "time_budget": rec.time_budget, "n_audit_rows": 0,
                        "n_clipped_px": oo_clip, "hole_mask0_px": 0,
                        "fill_ms": float(o.diag.get("fill_s", 0.0)) * 1e3,
                        "plan_ms": 0.0,
                    })

                for mode, arm_id in (("paper", "uniform__ayar_paper"), ("10recipe", "uniform__ayar_10recipe")):
                    ay_out = _ayar_fill_sequence(models[mode][fold], frames, uni_masks, dmax_list, dev)
                    for t, (o, (rec_img, n_clip, h0, dt_ms)) in enumerate(zip(uni_outs, ay_out)):
                        rec = o.record
                        _put(arm_id, s, {
                            "mask": rec.mask, "recon": rec_img, "fold": fold,
                            "row_choice": "uniform_equal_time", "filler": f"ayar2025_pcnn_{mode}",
                            "lines_traversed": rec.lines_traversed, "time_total": rec.time_total,
                            "time_budget": rec.time_budget, "n_audit_rows": 0,
                            "n_clipped_px": n_clip, "hole_mask0_px": h0,
                            "fill_ms": dt_ms, "plan_ms": 0.0,
                        })

                for t, o in enumerate(uni_outs):
                    rec = o.record
                    k_job = ("uniform__biharmonic", s, t)
                    bih_jobs.append((k_job, frames[t], rec.mask, dmax_list[t]))
                    bih_meta[k_job] = {
                        "mask": rec.mask, "fold": fold,
                        "row_choice": "uniform_equal_time", "filler": "biharmonic",
                        "lines_traversed": rec.lines_traversed, "time_total": rec.time_total,
                        "time_budget": rec.time_budget, "n_audit_rows": 0, "plan_ms": 0.0,
                    }

                # 8. Organizer-default fixed-line-count reference (undersampled_2x / undersampled_4x)
                if include_org:
                    org_mask = scar_mod.make_mask((H, W), scar_mod.RECIPES[org_recipe], seed=2026).astype(bool)
                    org_kept = np.flatnonzero(~org_mask[:, 0])
                    org_lines = int(org_kept.size)
                    org_time = float(hg.raster_time(org_kept, prof.time))
                    org_masks = [org_mask] * len(frames)

                    for mode, arm_id in (("paper", "org_default__ayar_paper"), ("10recipe", "org_default__ayar_10recipe")):
                        ay_out = _ayar_fill_sequence(models[mode][fold], frames, org_masks, dmax_list, dev)
                        for t, (rec_img, n_clip, h0, dt_ms) in enumerate(ay_out):
                            _put(arm_id, s, {
                                "mask": org_mask, "recon": rec_img, "fold": fold,
                                "row_choice": f"organizer_{org_recipe}", "filler": f"ayar2025_pcnn_{mode}",
                                "lines_traversed": org_lines, "time_total": org_time,
                                "time_budget": T, "n_audit_rows": 0,
                                "n_clipped_px": n_clip, "hole_mask0_px": h0,
                                "fill_ms": dt_ms, "plan_ms": 0.0,
                            })

                    for t in range(len(frames)):
                        k_job = ("org_default__biharmonic", s, t)
                        bih_jobs.append((k_job, frames[t], org_mask, dmax_list[t]))
                        bih_meta[k_job] = {
                            "mask": org_mask, "fold": fold,
                            "row_choice": f"organizer_{org_recipe}", "filler": "biharmonic",
                            "lines_traversed": org_lines, "time_total": org_time,
                            "time_budget": T, "n_audit_rows": 0, "plan_ms": 0.0,
                        }

            # Execute biharmonic jobs in parallel (<= 8 CPU workers)
            t_bih = time.time()
            bih_results = {}
            with ProcessPoolExecutor(max_workers=workers, initializer=_cpu_init) as ex:
                for k_job, rec_img, n_clip, dt_ms in ex.map(_bih_worker, bih_jobs, chunksize=4):
                    bih_results[k_job] = (rec_img, n_clip, dt_ms)
            for k_job, meta in bih_meta.items():
                arm_id, s, t = k_job
                rec_img, n_clip, dt_ms = bih_results[k_job]
                entry = dict(meta)
                entry.update({"recon": rec_img, "n_clipped_px": n_clip, "hole_mask0_px": 0, "fill_ms": dt_ms})
                _put(arm_id, s, entry)
            print(f"    biharmonic ({len(bih_jobs)} frames) done in {time.time() - t_bih:.1f}s", flush=True)

            # Score every arm through unmodified evaluate.py --manifest (up to 4 parallel eval subprocesses)
            arm_order = list(arms.keys())
            with ThreadPoolExecutor(max_workers=min(4, workers)) as ex:
                futs = {}
                for arm_id in arm_order:
                    is_org = arm_id.startswith("org_default__")
                    cdir = tmp_dir / f"{dataset_tag}_{btag}_{arm_id}"
                    futs[arm_id] = ex.submit(
                        score_arm_cli,
                        scar_mod, eval_py, cdir, seq_data, arms[arm_id],
                        dataset_tag, btag, B, arm_id, compute_nr0=is_org,
                    )
                for arm_id in arm_order:
                    rows, out_all, out_nr0 = futs[arm_id].result()
                    eval_stdouts[f"{dataset_tag}_{btag}_{arm_id}_all"] = out_all
                    if out_nr0 is not None:
                        eval_stdouts[f"{dataset_tag}_{btag}_{arm_id}_norow0"] = out_nr0
                    if arm_id.startswith("org_default__"):
                        org_rows.extend(rows)
                    else:
                        suite_rows.extend(rows)
                    by_s = {}
                    for r in rows:
                        by_s.setdefault(r["sequence"], []).append(r)
                    m_psnr = float(np.mean([np.mean([x["PSNR"] for x in v]) for v in by_s.values()]))
                    m_fpsnr = float(np.mean([np.mean([x["full_PSNR"] for x in v]) for v in by_s.values()]))
                    m_ssim = float(np.mean([np.mean([x["SSIM"] for x in v]) for v in by_s.values()]))
                    h0_tot = sum(int(x["hole_mask0_px"]) for x in rows)
                    print(
                        f"    {arm_id:28s}: mean_seq PSNR={m_psnr:.3f} full_PSNR={m_fpsnr:.3f} "
                        f"SSIM={m_ssim:.4f} hole0={h0_tot}",
                        flush=True,
                    )
        return suite_rows, org_rows

    primary_rows, org_default_rows = _run_suite("primary", PRIMARY_SEQS, prim_data, include_closedloop=True, include_org=True)
    stale_rows, _ = _run_suite("stale", STALE_SEQS, stale_data, include_closedloop=False, include_org=False)

    # Anchor check against committed pvs_hw/results/loso_per_frame.csv.gz
    anchor = verify_pvs_anchor(primary_rows, Path(args.loso_csv))
    print(
        f"\n[ANCHOR PASS] {anchor['n_checked']} frame-runs matched pvs_hw/results/loso_per_frame.csv.gz "
        f"(max|dPSNR|={anchor['max_abs_dPSNR']:.2e}, max|dfull|={anchor['max_abs_dfull_PSNR']:.2e})",
        flush=True,
    )

    # Write deterministic raw logs
    write_csv_gz(out_dir / "primary_per_frame.csv.gz", primary_rows)
    write_csv_gz(out_dir / "org_default_per_frame.csv.gz", org_default_rows)
    write_csv_gz(out_dir / "stale_per_frame.csv.gz", stale_rows)
    (out_dir / "evaluate_stdout.txt").write_text(
        "\n\n".join(f"=== {k} ===\n{v.strip()}" for k, v in eval_stdouts.items()) + "\n",
        encoding="utf-8",
    )

    meta = {
        "study": "side_102_pvs_vs_ayar",
        "evidence_level": "development",
        "blind_looks": 0,
        "scar_sha256": hg.SCAR_SHA256,
        "evaluate_sha256": hg.EVAL_SHA256,
        "split_manifest_sha256": EXPECTED_SPLIT_SHA256,
        "loso_summary_sha256": sha256_file(Path(args.loso_summary)),
        "loso_csv_sha256": sha256_file(Path(args.loso_csv)),
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_peak_allocated_mb": round(torch.cuda.max_memory_allocated() / 1e6, 2),
        "workers": workers,
        "n_primary_rows": len(primary_rows),
        "n_org_default_rows": len(org_default_rows),
        "n_stale_rows": len(stale_rows),
        "anchor_check": anchor,
        "forced_failure": ff,
        "checkpoints": ckpt_info,
        "elapsed_s": round(time.time() - t_start, 2),
    }
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"DONE in {meta['elapsed_s']}s | peak GPU={meta['gpu_peak_allocated_mb']} MB | "
        f"primary={len(primary_rows)}, org_default={len(org_default_rows)}, stale={len(stale_rows)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
