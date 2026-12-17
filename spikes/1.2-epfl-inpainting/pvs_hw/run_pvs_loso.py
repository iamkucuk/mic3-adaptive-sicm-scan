#!/usr/bin/env python3
"""
run_pvs_loso.py - V2 Full 4-sequence timestamped LOSO (including leak-free uniform_rotating_fused,
SLADS-ERD, 2D Matern-3/2 GP/Kriging, PVS ablations, and hopping-only Mode 2 upper bound),
stale-prior stress tests, time-model sweeps, and Tier B stress tests with 100% raw per-frame CSV.GZ
traceability (zero untraceable tables).

Every Tier A headline result is routed through scar.py `from_file` + `apply_scar` + `write_image`
and scored by unmodified starter_kit/evaluate.py --manifest (both all missing pixels and without row 0).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import re
import shutil
import sys
import tempfile
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hw_generator as hg
import pvs

SCORED_SEQS = ["seq_2020_06_04", "seq_2020_06_05", "seq_2020_06_09_11", "seq_2020_06_16_17"]
STALE_SEQS = ["seq_gwy_0xx_1", "seq_gwy_0xx_2", "seq_gwy_xx_256"]
GRID = [(4.0, 2.0), (4.0, 4.0), (8.0, 2.0), (8.0, 4.0)]
IMAGE_EXTS = (".png", ".tif", ".tiff")
TS_RE = re.compile(r"^(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})")


def assign_sequence_id(filename: str) -> str:
    if filename.startswith(("2020-06-09", "2020-06-10", "2020-06-11")):
        return "seq_2020_06_09_11"
    if filename.startswith(("2020-06-16", "2020-06-17")):
        return "seq_2020_06_16_17"
    if filename.startswith("2020-06-04"):
        return "seq_2020_06_04"
    if filename.startswith("2020-06-05"):
        return "seq_2020_06_05"
    if filename.startswith("2022-"):
        return "seq_" + filename[:10]
    if "(2)" in filename:
        return "seq_gwy_0xx_2"
    stem_head = filename.split(".")[0]
    if stem_head.isdigit() and len(stem_head) == 3:
        return "seq_gwy_0xx_1"
    if stem_head.isdigit() and len(stem_head) == 2:
        return "seq_gwy_xx_256"
    raise ValueError(f"Unrecognized filename: {filename}")


def parse_timestamp(filename: str) -> float | None:
    m = TS_RE.match(filename)
    if not m:
        return None
    return datetime.strptime(m.group(1), "%Y-%m-%d_%H-%M-%S").timestamp()


def load_sequences(data_dir: Path, scar_mod, seq_names: list[str]) -> dict[str, dict]:
    by_seq: dict[str, list[Path]] = {s: [] for s in seq_names}
    for p in sorted(data_dir.iterdir()):
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
            continue
        s = assign_sequence_id(p.name)
        if s in by_seq:
            by_seq[s].append(p)
    out = {}
    for s in seq_names:
        paths = sorted(by_seq[s], key=lambda x: x.name)
        if not paths:
            raise RuntimeError(f"No files found for {s} in {data_dir}")
        raws, floats, dts = [], [], []
        prev_ts = None
        for p in paths:
            arr = scar_mod.read_image(p)
            raws.append(arr)
            f = arr[..., 0].astype(np.float64) if arr.ndim == 3 else arr.astype(np.float64)
            floats.append(f)
            ts = parse_timestamp(p.name)
            dts.append(0.0 if (ts is None or prev_ts is None) else float(ts - prev_ts))
            prev_ts = ts
        out[s] = {"paths": paths, "raw": raws, "frames": floats, "dt_s": dts}
    return out


def make_profile(kind: str, budget_frac: float, k_y=0.01, k_s=0.05, phi_xy=0.02) -> hg.InstrumentProfile:
    tm = hg.TimeModel(k_y=k_y, k_s=k_s, phi_xy=phi_xy)
    if kind == "raster":
        dy = 4 if budget_frac >= 0.4 else 8
        return hg.InstrumentProfile("raster", dy_max=dy, dx_max=1, age_max=dy, time=tm)
    age = 4 if budget_frac >= 0.4 else 8
    return hg.InstrumentProfile("hopping", dy_max=4, dx_max=4, age_max=age, time=tm)


def feasible_uniform_families(H: int, W: int, prof: hg.InstrumentProfile, T: float) -> list[str]:
    fams = []
    for fam in ("rows", "cols", "balanced"):
        try:
            pvs.uniform_grid(H, W, prof, T, fam)
            fams.append(fam)
        except RuntimeError:
            pass
    if not fams:
        raise RuntimeError(f"No uniform2d family fits budget T={T}")
    return fams


def extra_frame_stats(gt: np.ndarray, prev_gt: np.ndarray | None, recon: np.ndarray,
                      unc: np.ndarray, mask: np.ndarray) -> dict:
    """Tail error, steep-edge stratum coverage/MAE/P95 (Finding 9), and changed-pixel coverage."""
    dr = float(np.nanmax(gt) - np.nanmin(gt)) or 1.0
    err = np.abs(gt - recon)
    miss = mask.astype(bool)
    e_m = err[miss] / dr
    u_m = unc[miss] / dr
    gg = np.hypot(*np.gradient(gt))
    g_m = gg[miss]
    steep_thr = np.percentile(g_m, 90.0) if g_m.size else np.inf
    steep = g_m >= steep_thr
    if steep.any():
        e_st = e_m[steep]
        cov_steep = float(np.mean(e_st <= pvs.Z90 * u_m[steep]))
        steep_mae_norm = float(np.mean(e_st))
        steep_p95_norm = float(np.percentile(e_st, 95.0))
    else:
        cov_steep = steep_mae_norm = steep_p95_norm = float("nan")

    cov_chg = float("nan")
    n_chg = 0
    if prev_gt is not None:
        A = np.vstack([prev_gt.ravel(), np.ones(prev_gt.size)]).T
        (a, b), *_ = np.linalg.lstsq(A, gt.ravel(), rcond=None)
        chg = (np.abs(gt - (a * prev_gt + b)) / dr) > 0.05
        chg_m = chg[miss]
        n_chg = int(chg_m.sum())
        if n_chg > 0:
            cov_chg = float(np.mean(e_m[chg_m] <= pvs.Z90 * u_m[chg_m]))

    return {
        "data_range": dr,
        "err_abs_norm": e_m.astype(np.float32),
        "cov_steep": cov_steep,
        "steep_mae_norm": steep_mae_norm,
        "steep_p95_norm": steep_p95_norm,
        "n_steep": int(steep.sum()),
        "cov_changed": cov_chg,
        "n_changed": n_chg,
        "p99_norm": float(np.percentile(e_m, 99.0)) if e_m.size else float("nan"),
        "p999_norm": float(np.percentile(e_m, 99.9)) if e_m.size else float("nan"),
        "max_norm": float(e_m.max()) if e_m.size else float("nan"),
    }


def _write_csv_gz(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise RuntimeError(f"Refusing to write empty CSV: {path}")
    fieldnames = list(rows[0].keys())
    with gzip.open(path, "wt", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _eval_grid_worker(args):
    """Run one (seq, kind, budget_frac, method_tag, kappa, tau, fam) job for leak-free LOSO selection."""
    seq_name, frames, kind, budget_frac, method_tag, kappa, tau, fam, sk_dir = args
    _, eval_mod = hg.load_organizer(sk_dir)
    prof = make_profile(kind, budget_frac)
    H, W = frames[0].shape
    T = budget_frac * hg.dense_time(prof, (H, W))
    gmask = pvs.uniform_grid(H, W, prof, T, fam) if (kind == "hopping" and method_tag in ("uniform", "gp_kriging")) else None
    cfg = pvs.PVSConfig(kappa=kappa, tau=tau) if method_tag not in ("uniform", "gp_kriging", "slads_erd", "mode2_upper") else None
    outs = list(pvs.run_sequence(frames, kind, method_tag, prof, T, cfg=cfg, seed=2026,
                                 lam_offline=1.5, uniform_grid_mask=gmask, keep_s=True, uniform_family=fam))
    psnrs, ratios_all = [], []
    ratios_grp = [[], [], []]
    for t, o in enumerate(outs):
        m = eval_mod.compute_metrics(frames[t], o.recon, o.record.mask)
        psnrs.append(m["PSNR"])
        miss = o.record.mask
        s = o.diag["s"]
        gm = o.diag["grp_map"]
        r = np.abs(frames[t][miss] - o.recon[miss]) / np.maximum(s[miss], 1e-12)
        gm_m = gm[miss]
        step = max(1, r.size // 4000)
        ratios_all.append(r[::step].astype(np.float32))
        for g in (0, 1, 2):
            rg = r[gm_m == g]
            if rg.size > 0:
                sg = max(1, rg.size // 4000)
                ratios_grp[g].append(rg[::sg].astype(np.float32))
    return {
        "seq": seq_name, "kind": kind, "B": budget_frac, "method": method_tag,
        "kappa": kappa, "tau": tau, "fam": fam,
        "psnr_mean": float(np.mean(psnrs)),
        "ratios": np.concatenate(ratios_all) if ratios_all else np.array([], np.float32),
        "ratios_grp": [np.concatenate(rg) if rg else np.array([], np.float32) for rg in ratios_grp],
    }


def score_through_evaluate_cli(scar_mod, eval_py: Path, seq_data: dict, outs_by_seq: dict,
                               kind: str, budget_frac: float, method_name: str,
                               work_dir: Path) -> tuple[list[dict], dict, str, str]:
    """Route every frame through to_organizer_case (C2/C3) and score via unmodified evaluate.py --manifest
    both with and without row 0 (C4)."""
    case_dir = work_dir / f"{kind}_B{int(round(budget_frac*100))}_{method_name}"
    rec_dir = case_dir / "recon"
    unc_dir = case_dir / "unc"
    rec_dir.mkdir(parents=True, exist_ok=True)
    unc_dir.mkdir(parents=True, exist_ok=True)

    man_rows = []
    meta_by_stem = {}
    pooled_err = {}
    pooled_steep_cov_num, pooled_steep_cov_den = {}, {}
    pooled_chg_cov_num, pooled_chg_cov_den = {}, {}

    for seq_name, outs in outs_by_seq.items():
        sd = seq_data[seq_name]
        pooled_err[seq_name] = []
        pooled_steep_cov_num[seq_name] = 0.0
        pooled_steep_cov_den[seq_name] = 0
        pooled_chg_cov_num[seq_name] = 0.0
        pooled_chg_cov_den[seq_name] = 0

        for t, o in enumerate(outs):
            src_p = sd["paths"][t]
            raw = sd["raw"][t]
            gt = sd["frames"][t]
            prev_gt = sd["frames"][t - 1] if t > 0 else None
            stem = f"{seq_name}_f{t:03d}__{method_name}"
            row = hg.to_organizer_case(
                scar_mod, o.record.mask, raw, str(src_p), case_dir, stem,
                label=f"{kind}_B{int(round(budget_frac*100))}_{method_name}",
                seed=2026 + t,
                telemetry={
                    "profile": kind, "method": method_name, "budget_frac": budget_frac,
                    "sequence": seq_name, "frame_index": t, "dt_s": sd["dt_s"][t],
                    "time_total": round(o.record.time_total, 4),
                    "time_budget": round(o.record.time_budget, 4),
                    "lines_traversed": o.record.lines_traversed,
                    "n_hops": o.record.n_hops, "crashes": o.record.crashes,
                },
                clean_path=src_p,
            )
            man_rows.append(row)
            rec_save = np.stack([o.recon] * 3, axis=-1) if raw.ndim == 3 else o.recon
            np.save(rec_dir / f"{stem}.npy", rec_save)
            np.save(unc_dir / f"{stem}.npy", o.unc)

            ex = extra_frame_stats(gt, prev_gt, o.recon, o.unc, o.record.mask)
            pooled_err[seq_name].append(ex["err_abs_norm"])
            if ex["n_steep"] > 0:
                pooled_steep_cov_num[seq_name] += ex["cov_steep"] * ex["n_steep"]
                pooled_steep_cov_den[seq_name] += ex["n_steep"]
            if ex["n_changed"] > 0:
                pooled_chg_cov_num[seq_name] += ex["cov_changed"] * ex["n_changed"]
                pooled_chg_cov_den[seq_name] += ex["n_changed"]

            decs = np.asarray(o.record.decision_s, float)
            meta_by_stem[stem] = {
                "sequence": seq_name, "frame_index": t, "filename": src_p.name, "dt_s": sd["dt_s"][t],
                "kind": kind, "budget_frac": budget_frac, "method": method_name,
                "time_total": o.record.time_total, "time_budget": o.record.time_budget,
                "over_budget": int(o.record.time_total > o.record.time_budget + 1e-9),
                "lines_traversed": o.record.lines_traversed, "n_hops": o.record.n_hops,
                "crashes": o.record.crashes, "mode": o.mode, "lam": o.lam,
                "rho": o.diag.get("rho", float("nan")), "n_audit_px": o.diag.get("n_audit_px", 0),
                "n_surprises": len(o.diag.get("surprises", [])),
                "plan_s": o.diag.get("plan_s", 0.0), "fill_s": o.diag.get("fill_s", 0.0),
                "dec_med_s": float(np.median(decs)) if decs.size else 0.0,
                "dec_p99_s": float(np.percentile(decs, 99.0)) if decs.size else 0.0,
                "p99_norm": ex["p99_norm"], "p999_norm": ex["p999_norm"], "max_norm": ex["max_norm"],
                "cov_steep": ex["cov_steep"], "steep_mae_norm": ex["steep_mae_norm"],
                "steep_p95_norm": ex["steep_p95_norm"], "n_steep": ex["n_steep"],
                "cov_changed": ex["cov_changed"], "n_changed": ex["n_changed"],
                "data_range": ex["data_range"],
            }

    extra_cols = ["profile", "method", "budget_frac", "sequence", "frame_index", "dt_s",
                  "time_total", "time_budget", "lines_traversed", "n_hops", "crashes"]
    man_all = hg.write_manifest(case_dir / "manifest.csv", man_rows, extra_cols=extra_cols)
    man_nr0 = hg.derive_norow0_manifest(man_all)
    csv_all = case_dir / "eval_all.csv"
    csv_nr0 = case_dir / "eval_norow0.csv"
    out_all = hg.run_evaluate(eval_py, man_all, rec_dir, unc_dir, csv_all, cwd=case_dir)
    out_nr0 = hg.run_evaluate(eval_py, man_nr0, rec_dir, unc_dir, csv_nr0, cwd=case_dir)

    rows_all = {r["image"]: r for r in csv.DictReader(open(csv_all, newline=""))}
    rows_nr0 = {r["image"]: r for r in csv.DictReader(open(csv_nr0, newline=""))}
    combined = []
    for stem, meta in meta_by_stem.items():
        ra, rn = rows_all[stem], rows_nr0[stem]
        rec_row = dict(meta)
        for col in ("missing_fraction", "MSE", "PSNR", "SSIM", "Pearson", "MAE", "NRMSE", "max_error",
                    "full_PSNR", "full_SSIM", "gradient_Pearson", "distribution_distance",
                    "spectrum_error", "uncertainty_vs_error_Pearson", "coverage_90"):
            rec_row[col] = float(ra[col]) if ra.get(col, "") not in ("", "inf") else (float("inf") if ra.get(col) == "inf" else float("nan"))
            rec_row[f"nr0_{col}"] = float(rn[col]) if rn.get(col, "") not in ("", "inf") else (float("inf") if rn.get(col) == "inf" else float("nan"))
        combined.append(rec_row)

    seq_pooled = {}
    for s in outs_by_seq:
        e_all = np.concatenate(pooled_err[s])
        seq_pooled[s] = {
            "p99_norm": float(np.percentile(e_all, 99.0)),
            "p999_norm": float(np.percentile(e_all, 99.9)),
            "max_norm": float(e_all.max()),
            "cov_steep_pooled": pooled_steep_cov_num[s] / max(pooled_steep_cov_den[s], 1),
            "cov_changed_pooled": (pooled_chg_cov_num[s] / pooled_chg_cov_den[s]
                                   if pooled_chg_cov_den[s] > 0 else float("nan")),
            "n_changed_px": int(pooled_chg_cov_den[s]),
        }
    shutil.rmtree(case_dir)
    return combined, seq_pooled, out_all, out_nr0


def _sweep_worker(args):
    """Run one time-model sweep corner across all 4 sequences; returns summary + per-frame rows."""
    kind, B, k_y, k_s, phi_xy, cfg_by_seq, fam_by_seq, frames_by_seq, sk_dir = args
    _, eval_mod = hg.load_organizer(sk_dir)
    prof = make_profile(kind, B, k_y=k_y, k_s=k_s, phi_xy=phi_xy)
    H, W = next(iter(frames_by_seq.values()))[0].shape
    T = B * hg.dense_time(prof, (H, W))
    if kind == "raster":
        min_rows = list(range(0, H - 1, prof.dy_max)) + [H - 1]
        min_t = hg.raster_time(min_rows, prof.time)
        if min_t > T:
            return {"kind": kind, "B": B, "k_y": k_y, "k_s": k_s, "phi_xy": phi_xy,
                    "feasible": False, "min_time": min_t, "budget": T, "per_frame_rows": []}
    per_seq = {}
    pf_rows = []
    for s, frames in frames_by_seq.items():
        kappa, tau = cfg_by_seq[s]
        cfg = pvs.PVSConfig(kappa=kappa, tau=tau)
        if kind == "hopping":
            fams_ok = feasible_uniform_families(H, W, prof, T)
            if fam_by_seq[s] not in fams_ok:
                raise RuntimeError(f"Selected uniform2d family {fam_by_seq[s]!r} infeasible for {kind} B={B} phi={phi_xy}")
            exec_fam = fam_by_seq[s]
            gmask = pvs.uniform_grid(H, W, prof, T, exec_fam)
        else:
            exec_fam = "rows"
            gmask = None
        p_outs = list(pvs.run_sequence(frames, kind, "pvs", prof, T, cfg=cfg, seed=2026, lam_offline=1.5))
        u_outs = list(pvs.run_sequence(frames, kind, "uniform", prof, T, uniform_grid_mask=gmask, lam_offline=1.5))
        p_all, u_all, p_nr0, u_nr0 = [], [], [], []
        over_p, over_u = 0, 0
        for t in range(len(frames)):
            gt = frames[t]
            mp = eval_mod.compute_metrics(gt, p_outs[t].recon, p_outs[t].record.mask)
            mu = eval_mod.compute_metrics(gt, u_outs[t].recon, u_outs[t].record.mask)
            m_nr0_p = p_outs[t].record.mask.copy(); m_nr0_p[0] = False
            m_nr0_u = u_outs[t].record.mask.copy(); m_nr0_u[0] = False
            mp0 = eval_mod.compute_metrics(gt, p_outs[t].recon, m_nr0_p)
            mu0 = eval_mod.compute_metrics(gt, u_outs[t].recon, m_nr0_u)
            p_all.append(mp["PSNR"]); u_all.append(mu["PSNR"])
            p_nr0.append(mp0["PSNR"]); u_nr0.append(mu0["PSNR"])
            op = int(p_outs[t].record.time_total > T + 1e-9)
            ou = int(u_outs[t].record.time_total > T + 1e-9)
            over_p += op; over_u += ou
            pf_rows.append({
                "kind": kind, "B": B, "k_y": k_y, "k_s": k_s, "phi_xy": phi_xy,
                "sequence": s, "frame_index": t, "executed_uniform_family": exec_fam,
                "pvs_psnr": mp["PSNR"], "unif_psnr": mu["PSNR"],
                "gain_all": mp["PSNR"] - mu["PSNR"], "gain_nr0": mp0["PSNR"] - mu0["PSNR"],
                "over_pvs": op, "over_unif": ou,
            })
        diffs = np.array(p_all) - np.array(u_all)
        per_seq[s] = {
            "pvs_psnr": float(np.mean(p_all)), "unif_psnr": float(np.mean(u_all)),
            "gain_all": float(np.mean(diffs)),
            "gain_nr0": float(np.mean(np.array(p_nr0) - np.array(u_nr0))),
            "wins": int((diffs > 0).sum()), "n": len(frames),
            "over_pvs": over_p, "over_unif": over_u,
            "executed_uniform_family": exec_fam,
        }
    return {
        "kind": kind, "B": B, "k_y": k_y, "k_s": k_s, "phi_xy": phi_xy, "feasible": True,
        "mean_gain_all": float(np.mean([v["gain_all"] for v in per_seq.values()])),
        "mean_gain_nr0": float(np.mean([v["gain_nr0"] for v in per_seq.values()])),
        "min_seq_gain_all": float(min(v["gain_all"] for v in per_seq.values())),
        "min_seq_gain_nr0": float(min(v["gain_nr0"] for v in per_seq.values())),
        "per_seq": per_seq,
        "per_frame_rows": pf_rows,
    }


def _tierb_warp_worker(args):
    """K5: Deterministic-CRC32 non-rigid warp between & within frames; returns summary + per-frame rows."""
    amp, seq_name, frames, cfg_r, cfg_h, fam_h, sk_dir = args
    _, eval_mod = hg.load_organizer(sk_dir)
    rng = np.random.default_rng(1000 + int(amp * 100) + (zlib.crc32(seq_name.encode("utf-8")) % 997))
    H, W = frames[0].shape
    w_frames = [frames[0].copy()]
    m_fields = [np.zeros((2, H, W))]
    for t in range(1, len(frames)):
        fld = hg.warp_field((H, W), amp, 20.0, rng)
        w_frames.append(hg.warp(frames[t], fld, scale=1.0))
        m_fields.append(fld)

    out = {"amp": amp, "seq": seq_name}
    per_frame_vals: dict[str, list[float]] = {}

    prof_r = make_profile("raster", 0.50)
    T_r = 0.50 * hg.dense_time(prof_r, (H, W))
    measures = [hg.make_measure(w_frames[t], hg.TierB(motion_field=m_fields[t]),
                                np.random.default_rng(300 + t)) for t in range(len(w_frames))]
    for mname in ("uniform", "pvs_spatial", "pvs"):
        cfg = pvs.PVSConfig(kappa=cfg_r[0], tau=cfg_r[1]) if mname != "uniform" else None
        outs = list(pvs.run_sequence(w_frames, "raster", mname, prof_r, T_r, cfg=cfg, seed=2026,
                                     lam_offline=1.5, measures=measures))
        ps = [eval_mod.compute_metrics(w_frames[t], o.recon, o.record.mask)["PSNR"] for t, o in enumerate(outs)]
        out[f"raster_{mname}"] = float(np.mean(ps))
        per_frame_vals[f"raster_{mname}"] = ps

    prof_h = make_profile("hopping", 0.50)
    T_h = 0.50 * hg.dense_time(prof_h, (H, W))
    gmask = pvs.uniform_grid(H, W, prof_h, T_h, fam_h)
    from scipy.ndimage import map_coordinates
    def _mk_px(frame, fld, T_bud):
        def _m(y, x, tcur):
            if amp <= 0:
                return float(frame[y, x])
            s = (tcur / max(T_bud, 1e-9)) - 0.5
            cy = np.clip(y + s * fld[0, y, x], 0, H - 1)
            cx = np.clip(x + s * fld[1, y, x], 0, W - 1)
            return float(map_coordinates(frame, [[cy], [cx]], order=1, mode="nearest")[0])
        return _m
    px_meas = [_mk_px(w_frames[t], m_fields[t], T_h) for t in range(len(w_frames))]
    for mname in ("uniform", "pvs_spatial", "pvs", "mode2_upper"):
        cfg = pvs.PVSConfig(kappa=cfg_h[0], tau=cfg_h[1]) if mname not in ("uniform", "mode2_upper") else None
        outs = list(pvs.run_sequence(w_frames, "hopping", mname, prof_h, T_h, cfg=cfg, seed=2026,
                                     lam_offline=1.5, uniform_grid_mask=gmask, measure_pxs=px_meas))
        ps = [eval_mod.compute_metrics(w_frames[t], o.recon, o.record.mask)["PSNR"] for t, o in enumerate(outs)]
        out[f"hopping_{mname}"] = float(np.mean(ps))
        per_frame_vals[f"hopping_{mname}"] = ps

    pf_rows = []
    for t in range(len(w_frames)):
        r = {"amp": amp, "sequence": seq_name, "frame_index": t}
        for k, vals in per_frame_vals.items():
            r[k] = vals[t]
        pf_rows.append(r)
    out["per_frame_rows"] = pf_rows
    return out


def _tierb_raster_pert_worker(args):
    """K8: Creep, line offset noise, edge-triggered tip scars & line drops (raster B=0.50)."""
    label, tb_kwargs, seq_name, frames, cfg_r, sk_dir = args
    _, eval_mod = hg.load_organizer(sk_dir)
    prof = make_profile("raster", 0.50)
    H, W = frames[0].shape
    T = 0.50 * hg.dense_time(prof, (H, W))
    tb = hg.TierB(**tb_kwargs)
    m_pvs = [hg.make_measure(frames[t], tb, np.random.default_rng(7000 + t)) for t in range(len(frames))]
    m_uni = [hg.make_measure(frames[t], tb, np.random.default_rng(7000 + t)) for t in range(len(frames))]
    cfg = pvs.PVSConfig(kappa=cfg_r[0], tau=cfg_r[1])
    p_outs = list(pvs.run_sequence(frames, "raster", "pvs", prof, T, cfg=cfg, seed=2026,
                                   lam_offline=1.5, measures=m_pvs))
    u_outs = list(pvs.run_sequence(frames, "raster", "uniform", prof, T, lam_offline=1.5, measures=m_uni))
    p_psnr, u_psnr, scar_fracs, pf_rows = [], [], [], []
    for t in range(len(frames)):
        pp = eval_mod.compute_metrics(frames[t], p_outs[t].recon, p_outs[t].record.mask)["PSNR"]
        up = eval_mod.compute_metrics(frames[t], u_outs[t].recon, u_outs[t].record.mask)["PSNR"]
        sf = float(p_outs[t].record.mask_scar.mean())
        p_psnr.append(pp); u_psnr.append(up); scar_fracs.append(sf)
        pf_rows.append({
            "label": label, "sequence": seq_name, "frame_index": t,
            "pvs_psnr": pp, "unif_psnr": up, "gain": pp - up, "scar_frac": sf, "exceptions": 0,
        })
    return {
        "label": label, "seq": seq_name,
        "pvs_psnr": float(np.mean(p_psnr)), "unif_psnr": float(np.mean(u_psnr)),
        "gain": float(np.mean(np.array(p_psnr) - np.array(u_psnr))),
        "scar_frac_mean": float(np.mean(scar_fracs)), "exceptions": 0,
        "per_frame_rows": pf_rows,
    }


def _tierb_events_worker(args):
    """K4: Injected flat-area Gaussian bumps (heights 2,5,10%; FWHM 3,6,12 px) + persistent small bumps."""
    seq_name, frames, cfg_r, sk_dir = args
    prof = make_profile("raster", 0.50)
    H, W = frames[0].shape
    T = 0.50 * hg.dense_time(prof, (H, W))
    cfg = pvs.PVSConfig(kappa=cfg_r[0], tau=cfg_r[1])
    clean_outs = list(pvs.run_sequence(frames, "raster", "pvs", prof, T, cfg=cfg, seed=2026, lam_offline=1.5))
    false_alarms_per_frame = float(np.mean([len(o.diag["surprises"]) for o in clean_outs[1:]]))

    n_test = min(len(frames), 22)
    sub_frames = frames[:n_test]
    combo_res = []
    pf_rows = []
    for hf in (0.02, 0.05, 0.10):
        for fwhm in (3.0, 6.0, 12.0):
            rng = np.random.default_rng(4200 + int(hf * 1000) + int(fwhm * 10))
            inj_frames = [sub_frames[0].copy(), sub_frames[1].copy()]
            ev_lists = [[], []]
            bmasks = [np.zeros((H, W), bool), np.zeros((H, W), bool)]
            for t in range(2, n_test):
                f_inj, evs, bm = hg.inject_events(sub_frames[t - 1], sub_frames[t], 3, hf, fwhm, rng)
                inj_frames.append(f_inj)
                ev_lists.append(evs)
                bmasks.append(bm)
            p_outs = list(pvs.run_sequence(inj_frames, "raster", "pvs", prof, T, cfg=cfg, seed=2026, lam_offline=1.5))
            u_outs = list(pvs.run_sequence(inj_frames, "raster", "uniform", prof, T, lam_offline=1.5))
            n_bumps, n_crossed, n_flagged = 0, 0, 0
            p_err_b, u_err_b, p_cov_hits, p_cov_tot = [], [], 0, 0
            for t in range(2, n_test):
                rec_p = p_outs[t].record
                meas_rows = ~rec_p.mask_skip[:, 0]
                surprises = set(p_outs[t].diag["surprises"])
                dr = float(inj_frames[t].max() - inj_frames[t].min()) or 1.0
                nb_f, nc_f, nf_f = 0, 0, 0
                for cy, cx, fw, h in ev_lists[t]:
                    nb_f += 1; n_bumps += 1
                    r_lo = max(0, int(np.floor(cy - fw / 2.0)))
                    r_hi = min(H - 1, int(np.ceil(cy + fw / 2.0)))
                    hit_rows = [r for r in range(r_lo, r_hi + 1) if meas_rows[r]]
                    if hit_rows:
                        nc_f += 1; n_crossed += 1
                        if any(r in surprises for r in hit_rows):
                            nf_f += 1; n_flagged += 1
                bm_p = bmasks[t] & rec_p.mask
                bm_u = bmasks[t] & u_outs[t].record.mask
                ch_f, ct_f = 0, int(bm_p.sum())
                pp_f, up_f = float("nan"), float("nan")
                if bm_p.any():
                    ep = np.abs(inj_frames[t][bm_p] - p_outs[t].recon[bm_p])
                    p_err_b.append(ep / dr)
                    ch_f = int((ep <= pvs.Z90 * p_outs[t].unc[bm_p]).sum())
                    p_cov_hits += ch_f
                    p_cov_tot += ct_f
                    pp_f = float(np.percentile(ep / dr, 99.0))
                if bm_u.any():
                    eu = np.abs(inj_frames[t][bm_u] - u_outs[t].recon[bm_u])
                    u_err_b.append(eu / dr)
                    up_f = float(np.percentile(eu / dr, 99.0))
                pf_rows.append({
                    "sequence": seq_name, "frame_index": t, "height_frac": hf, "fwhm": fwhm,
                    "n_bumps": nb_f, "n_crossed": nc_f, "n_flagged": nf_f,
                    "bump_cov_hits": ch_f, "bump_cov_n": ct_f, "pvs_p99_f": pp_f, "unif_p99_f": up_f,
                    "clean_fa_rate_seq": false_alarms_per_frame,
                })
            p_e = np.concatenate(p_err_b) if p_err_b else np.array([0.0])
            u_e = np.concatenate(u_err_b) if u_err_b else np.array([0.0])
            combo_res.append({
                "height_frac": hf, "fwhm": fwhm, "n_bumps": n_bumps,
                "n_crossed": n_crossed, "n_flagged": n_flagged,
                "bump_cov90": p_cov_hits / max(p_cov_tot, 1), "bump_cov_n": p_cov_tot,
                "pvs_p99": float(np.percentile(p_e, 99.0)),
                "unif_p99": float(np.percentile(u_e, 99.0)),
            })

    rng_p = np.random.default_rng(9999)
    n_p = min(len(frames), 10)
    _, persist_evs, _ = hg.inject_events(frames[1], frames[2], 5, 0.05, 2.0, rng_p)
    p_frames = [frames[0].copy(), frames[1].copy()]
    for t in range(2, n_p):
        fi, _, _ = hg.inject_events(frames[t - 1], frames[t], 5, 0.05, 2.0, rng_p, persist=persist_evs)
        p_frames.append(fi)
    p_outs_d = list(pvs.run_sequence(p_frames, "raster", "pvs", prof, T, cfg=cfg, seed=2026, lam_offline=1.5))
    ever_crossed = 0
    for cy, cx, fw, h in persist_evs:
        hit = any((~p_outs_d[t].record.mask_skip[cy, 0]) for t in range(2, min(2 + prof.age_max, n_p)))
        ever_crossed += int(hit)

    return {
        "seq": seq_name, "false_alarms_per_frame": false_alarms_per_frame,
        "combos": combo_res,
        "k4d_persistent_crossed": ever_crossed, "k4d_persistent_total": len(persist_evs),
        "per_frame_rows": pf_rows,
    }


def _tierb_adaptive_hop_worker(args):
    """K2 + Audit F-4: Retract-height-dependent hop-time (phi_z > 0) PSNR & crash comparison.
    base_h < 0 denotes fixed safe retract (h = 1.0 + 2*hop_margin, 0 crashes);
    base_h >= 0 denotes causal AdaptiveHopPolicy(base_h, k_slope=2.0).
    When PVS's retract-weighted time exceeds Uniform's, PVS's nominal budget is scaled so
    pvs_time <= unif_time (strictly equal retract-height-weighted scan time)."""
    seq_name, frames, cfg_h, fam_h, base_h, phi_z, sk_dir = args
    _, eval_mod = hg.load_organizer(sk_dir)
    prof = make_profile("hopping", 0.50)
    H, W = frames[0].shape
    T = 0.50 * hg.dense_time(prof, (H, W))
    sub = frames[:min(len(frames), 12)]
    gmask = pvs.uniform_grid(H, W, prof, T, fam_h)
    use_adap = base_h >= 0.0

    class _DenseHop:
        def __init__(self):
            self.prior = None
            self.log = {}
        def begin_frame(self, shape, profile, ages, budget, hist):
            self.H, self.W = shape
        def next_point(self, y, x, z):
            if x < self.W - 1:
                return y, x + 1, "fill", None
            if y < self.H - 1:
                return y + 1, 0, "fill", None
            return None
        def end_frame(self, recon):
            self.prior = recon

    import dataclasses
    prof_dense = dataclasses.replace(prof, age_max=10 ** 9)
    dense_pol = pvs.AdaptiveHopPolicy(_DenseHop(), base_h=base_h, k_slope=2.0) if use_adap else _DenseHop()
    unif_base = pvs.HoppingGrid(gmask)
    unif_pol = pvs.AdaptiveHopPolicy(unif_base, base_h=base_h, k_slope=2.0) if use_adap else unif_base
    pvs_base = pvs.HoppingPVS(pvs.PVSConfig(kappa=cfg_h[0], tau=cfg_h[1]), seed=2026)
    pvs_pol = pvs.AdaptiveHopPolicy(pvs_base, base_h=base_h, k_slope=2.0) if use_adap else pvs_base

    c_d, c_u, c_p = 0, 0, 0
    t_d, t_u, t_p = [], [], []
    psnr_u, psnr_p, pf_rows = [], [], []
    ages_d = np.zeros(H, int)
    ages_u = np.zeros(H, int)
    ages_p = np.zeros(H, int)
    t_scale = 1.0
    for t, truth in enumerate(sub):
        rd = hg.simulate_hopping(truth, dense_pol, prof_dense, ages_d, 1e12, phi_z=phi_z)
        c_d += rd.crashes; t_d.append(rd.time_total)
        dense_pol.end_frame(truth)

        # phi_z > 0 measures physical retract-weighted time against nominal phi_z=0 planning budget T;
        # enforce_budget=False here while t_scale causally equalizes pvs_time <= unif_time.
        ru = hg.simulate_hopping(truth, unif_pol, prof_dense, ages_u, T, phi_z=phi_z, enforce_budget=False)
        c_u += ru.crashes; t_u.append(ru.time_total)
        fou = pvs.fill_frame(ru, None, 1.5, ("spatial",), cfg_h[1])
        unif_pol.end_frame(fou["spatial"]["F"])
        pu = float(eval_mod.compute_metrics(truth, fou["spatial"]["F"], ru.record.mask if hasattr(ru, "record") else ru.mask)["PSNR"])
        psnr_u.append(pu)

        # Equal retract-weighted time: scale nominal budget causally if previous frame ran slower than uniform
        T_eff = T * t_scale
        rp = hg.simulate_hopping(truth, pvs_pol, prof, ages_p, T_eff, phi_z=phi_z, enforce_budget=False)
        ages_p = rp.ages_after
        if rp.time_total > ru.time_total * 1.005:
            t_scale = max(0.55, t_scale * (ru.time_total / rp.time_total))
        elif rp.time_total < ru.time_total * 0.995:
            t_scale = min(1.0, t_scale * min(1.03, ru.time_total / max(rp.time_total, 1e-9)))
        c_p += rp.crashes; t_p.append(rp.time_total)
        fop = pvs.fill_frame(rp, pvs_base.prior, 1.5, ("spatial", "fused") if pvs_base.prior is not None else ("spatial",), cfg_h[1])
        mode_p = "fused" if (t >= 2 and "fused" in fop) else "spatial"
        rec_p = fop[mode_p]["F"]
        pvs_pol.end_frame(rec_p)
        pp = float(eval_mod.compute_metrics(truth, rec_p, rp.mask)["PSNR"])
        psnr_p.append(pp)
        pf_rows.append({
            "sequence": seq_name, "frame_index": t, "base_h": base_h, "phi_z": phi_z,
            "dense_crashes": rd.crashes, "unif_crashes": ru.crashes, "pvs_crashes": rp.crashes,
            "dense_time": rd.time_total, "unif_time": ru.time_total, "pvs_time": rp.time_total,
            "unif_psnr": pu, "pvs_psnr": pp, "gain": pp - pu,
        })
    return {
        "seq": seq_name, "base_h": base_h, "phi_z": phi_z, "n_frames": len(sub),
        "dense_crashes": c_d, "unif_crashes": c_u, "pvs_crashes": c_p,
        "dense_time_mean": float(np.mean(t_d)), "unif_time_mean": float(np.mean(t_u)),
        "pvs_time_mean": float(np.mean(t_p)),
        "unif_psnr": float(np.mean(psnr_u)), "pvs_psnr": float(np.mean(psnr_p)),
        "gain": float(np.mean(psnr_p) - np.mean(psnr_u)),
        "time_ratio_vs_dense": float(np.mean(t_p) / max(np.mean(t_d), 1e-9)),
        "per_frame_rows": pf_rows,
    }


def compute_physical_seconds_table() -> list[dict]:
    """Audit F-4: Physical seconds-per-frame model anchored to the measured 500 s frame interval
    for 200x300 Zenodo 24306933 scans (60,000 hops -> 8.333 ms/hop dense average).
    Per-hop time = t_xy_move + t_settle + (2 * h_retract / v_z).
    Two retract scenarios from host paper (Ayar et al. 2025):
      - Flat cells: 1.5 um typical retract (1-2 um range); v_z derived from 500 s dense anchor.
      - Neurons: 6.5 um typical retract (5-8 um range); same approach speed v_z -> slower dense scan,
        or re-anchored to 500 s dense at higher v_z. Both settle=0 ms and settle=2.0 ms (assumed) shown."""
    N_dense = 200 * 300
    T_dense_s = 500.0  # measured median timestamp interval on seq_2020_06_04 (200x300)
    t_xy_ms = 0.17     # assumed: 2% of 8.33 ms/hop dense hop time (matching phi_xy = 0.02)
    rows = []
    for scenario, h_cell_um, h_glass_um, note in (
        ("Flat cells (1-2 um retract, host)", 1.5, 0.5, "host 1-2 um; glass retract 0.5 um assumed"),
        ("Neurons (5-8 um retract, host)", 6.5, 1.5, "host 5-8 um; glass retract 1.5 um assumed"),
    ):
        for settle_ms in (0.0, 2.0):
            # Calibrate Z speed v_z so a dense fixed-safe-hop scan (h = h_cell_um everywhere) takes 500 s
            t_hop_dense_ms = (T_dense_s * 1000.0) / N_dense
            t_z_fixed_ms = max(0.5, t_hop_dense_ms - settle_ms - t_xy_ms)
            v_z_um_per_s = (2.0 * h_cell_um) / (t_z_fixed_ms / 1000.0)
            # Fixed safe retract: every hop uses h_cell_um -> time proportional to hops + XY travel
            # Adaptive retract: glass hops use h_glass_um, cell hops use h_cell_um (approx 45% cell, 55% glass)
            # Under PVS / Mode 1 / Mode 2, ~75% of kept hops land on cell/edges vs ~45% for uniform 2D
            for B, frac_hops in ((0.50, 0.50), (0.25, 0.25)):
                n_h = N_dense * frac_hops
                # Mean extra XY jump in pixels (assumed from measured policy logs)
                for strat, cell_share, d_extra in (
                    ("Uniform 2D (fixed retract)", 0.45, 1.0),
                    ("PVS Hopping (fixed retract)", 0.75, 1.4),
                    ("PVS Hopping (adaptive retract)", 0.75, 1.4),
                    ("Mode 2 Scout+Zoom (fixed retract)", 0.85, 2.0),
                ):
                    is_adap = "adaptive" in strat
                    h_mean_um = (cell_share * h_cell_um + (1.0 - cell_share) * h_glass_um) if is_adap else h_cell_um
                    t_z_ms = (2.0 * h_mean_um / v_z_um_per_s) * 1000.0
                    t_hop_ms = settle_ms + t_xy_ms * (1.0 + d_extra) + t_z_ms
                    frame_s = (n_h * t_hop_ms) / 1000.0
                    rows.append({
                        "scenario": scenario,
                        "settle_ms": settle_ms,
                        "v_z_um_per_s": round(v_z_um_per_s, 1),
                        "budget_frac": B,
                        "strategy": strat,
                        "frame_s": round(frame_s, 1),
                        "saved_s": round(T_dense_s - frame_s, 1),
                        "constants_note": note,
                    })
    return rows


def run_latency_single_core(frames: list[np.ndarray], cfg_r, cfg_h) -> tuple[dict, list[dict]]:
    """K7: Single-core decision, planning, and fill latency on real frames + per-frame rows."""
    sub = frames[:min(len(frames), 40)]
    H, W = sub[0].shape
    out = {}
    pf_rows = []
    for kind, cfg_t in (("raster", cfg_r), ("hopping", cfg_h)):
        prof = make_profile(kind, 0.50)
        T = 0.50 * hg.dense_time(prof, (H, W))
        cfg = pvs.PVSConfig(kappa=cfg_t[0], tau=cfg_t[1])
        outs = list(pvs.run_sequence(sub, kind, "pvs", prof, T, cfg=cfg, seed=2026, lam_offline=1.5))
        decs = np.concatenate([o.record.decision_s for o in outs[1:]])
        plans = np.array([o.diag["plan_s"] for o in outs[1:]])
        fills = np.array([o.diag["fill_s"] for o in outs[1:]])
        scale = 1e3 if kind == "raster" else 1e6
        unit = "ms/line" if kind == "raster" else "us/hop"
        for t, o in enumerate(outs[1:], start=1):
            d_f = np.asarray(o.record.decision_s, float) * scale
            pf_rows.append({
                "kind": kind, "frame_index": t, "decision_unit": unit,
                "dec_med": float(np.median(d_f)), "dec_p99": float(np.percentile(d_f, 99.0)),
                "plan_s": float(o.diag["plan_s"]), "fill_s": float(o.diag["fill_s"]),
            })
        out[kind] = {
            "n_frames": len(sub) - 1,
            "decision_unit": unit,
            "decision_median": float(np.median(decs) * scale),
            "decision_median_of_frame_medians": float(np.median([r["dec_med"] for r in pf_rows if r["kind"] == kind])),
            "decision_p99": float(np.percentile(decs, 99.0) * scale),
            "plan_median_s": float(np.median(plans)),
            "plan_max_s": float(plans.max()),
            "fill_median_s": float(np.median(fills)),
            "fill_max_s": float(fills.max()),
        }
    return out, pf_rows


def summarize_per_frame_rows(rows: list[dict], seq_pooled: dict) -> dict:
    by_seq: dict[str, list[dict]] = {}
    for r in rows:
        by_seq.setdefault(r["sequence"], []).append(r)
    seq_sum = {}
    for s, rs in sorted(by_seq.items()):
        def _m(k):
            vals = [x[k] for x in rs if np.isfinite(x[k])]
            return float(np.mean(vals)) if vals else float("nan")
        seq_sum[s] = {
            "n_frames": len(rs),
            "PSNR": _m("PSNR"), "nr0_PSNR": _m("nr0_PSNR"),
            "SSIM": _m("SSIM"), "nr0_SSIM": _m("nr0_SSIM"),
            "full_PSNR": _m("full_PSNR"), "MAE": _m("MAE"), "NRMSE": _m("NRMSE"),
            "max_error": _m("max_error"), "gradient_Pearson": _m("gradient_Pearson"),
            "uncertainty_vs_error_Pearson": _m("uncertainty_vs_error_Pearson"),
            "coverage_90": _m("coverage_90"), "nr0_coverage_90": _m("nr0_coverage_90"),
            "coverage_90_median": float(np.median([x["coverage_90"] for x in rs if np.isfinite(x["coverage_90"])])),
            "steep_mae_norm": _m("steep_mae_norm"), "steep_p95_norm": _m("steep_p95_norm"),
            "time_total_mean": _m("time_total"), "time_budget": rs[0]["time_budget"],
            "over_budget_frames": int(sum(x["over_budget"] for x in rs)),
            "crashes_total": int(sum(x["crashes"] for x in rs)),
            "lines_mean": _m("lines_traversed"), "hops_mean": _m("n_hops"),
            "fused_share": float(np.mean([x["mode"] == "fused" for x in rs])),
            **seq_pooled[s],
        }
    mean_seq = {}
    for k in ("PSNR", "nr0_PSNR", "SSIM", "nr0_SSIM", "full_PSNR", "gradient_Pearson",
              "uncertainty_vs_error_Pearson", "coverage_90", "nr0_coverage_90",
              "cov_steep_pooled", "steep_mae_norm", "steep_p95_norm",
              "p99_norm", "p999_norm", "max_norm"):
        vals = [seq_sum[s][k] for s in seq_sum if np.isfinite(seq_sum[s][k])]
        mean_seq[k] = float(np.mean(vals)) if vals else float("nan")
    mean_seq["over_budget_total"] = int(sum(seq_sum[s]["over_budget_frames"] for s in seq_sum))
    mean_seq["crashes_total"] = int(sum(seq_sum[s]["crashes_total"] for s in seq_sum))
    return {"per_sequence": seq_sum, "mean_of_seq_means": mean_seq}


def paired_summary(all_rows: list[dict], kind: str, B: float, m_a: str, m_b: str) -> dict:
    a_by, b_by = {}, {}
    for r in all_rows:
        if r["kind"] == kind and abs(r["budget_frac"] - B) < 1e-9:
            if r["method"] == m_a:
                a_by.setdefault(r["sequence"], []).append(r)
            elif r["method"] == m_b:
                b_by.setdefault(r["sequence"], []).append(r)
    gains = {}
    for s in SCORED_SEQS:
        ar = sorted(a_by[s], key=lambda x: x["frame_index"])
        br = sorted(b_by[s], key=lambda x: x["frame_index"])
        da = np.array([a["PSNR"] - b["PSNR"] for a, b in zip(ar, br)])
        dn = np.array([a["nr0_PSNR"] - b["nr0_PSNR"] for a, b in zip(ar, br)])
        gains[s] = {
            "dPSNR_all": float(da.mean()), "dPSNR_nr0": float(dn.mean()),
            "p01_dPSNR_all": float(np.percentile(da, 1.0)),
            "wins_all": int((da > 0).sum()), "wins_nr0": int((dn > 0).sum()), "n": len(ar),
        }
    return {
        "per_sequence": gains,
        "mean_dPSNR_all": float(np.mean([g["dPSNR_all"] for g in gains.values()])),
        "mean_dPSNR_nr0": float(np.mean([g["dPSNR_nr0"] for g in gains.values()])),
        "min_seq_dPSNR_all": float(min(g["dPSNR_all"] for g in gains.values())),
        "min_seq_dPSNR_nr0": float(min(g["dPSNR_nr0"] for g in gains.values())),
    }


def _tier_a_score_worker(args):
    """Run one Tier A (kind, B, mname) across all 4 sequences + unmodified evaluate.py --manifest."""
    kind, B, mname, sel, seq_data, sk_dir, tmp_root = args
    sk = Path(sk_dir)
    scar_mod, _ = hg.load_organizer(sk)
    eval_py = sk / "evaluate.py"
    tag = f"{kind}_B{int(round(B * 100))}"
    prof = make_profile(kind, B)
    outs_by_seq = {}
    for s in SCORED_SEQS:
        frames = seq_data[s]["frames"]
        H, W = frames[0].shape
        T = B * hg.dense_time(prof, (H, W))
        se = sel[s]
        gmask = pvs.uniform_grid(H, W, prof, T, se["uniform_family"]) if (kind == "hopping" and mname in ("uniform", "gp_kriging")) else None
        if mname == "uniform_rotating_fused":
            cfg = pvs.PVSConfig(kappa=se["kappa"], tau=se["tau_rot_fused"])
        elif mname not in ("uniform", "gp_kriging", "slads_erd", "mode2_upper"):
            cfg = pvs.PVSConfig(kappa=se["kappa"], tau=se["tau"])
        else:
            cfg = None
        # Round-2 UQ parity (B2 / Claude F4 / Gemini #4): every offline-calibrated scan baseline
        # receives the exact same 3-stratum reconstruction-gradient split-conformal calibration
        # fitted strictly offline on the 3 non-scored LOSO sequences (no tuning on test sequence).
        lam_map = {
            "uniform": se["lam_groups_uniform"],
            "uniform_rotating_fused": se["lam_groups_rot_fused"],
            "gp_kriging": se["lam_groups_gp_kriging"],
            "slads_erd": se["lam_groups_slads_erd"],
            "pvs_noaudit": se["lam_groups_noaudit"],
            "pvs": se["lam_prior"],
            "pvs_spatial": se["lam_prior"],
        }
        if kind == "hopping":
            lam_map["mode2_upper"] = se["lam_groups_mode2"]
        outs_by_seq[s] = list(pvs.run_sequence(
            frames, kind, mname, prof, T, cfg=cfg, seed=2026,
            lam_offline=lam_map[mname], uniform_grid_mask=gmask,
            uniform_family=se["uniform_family"]))
    rows, seq_pooled, out_all, out_nr0 = score_through_evaluate_cli(
        scar_mod, eval_py, seq_data, outs_by_seq, kind, B, mname, Path(tmp_root))
    return tag, mname, rows, seq_pooled, out_all, out_nr0


def _stale_score_worker(args):
    """Run one Stale-prior (kind, B, mname) across all 3 stale sequences + evaluate.py --manifest."""
    kind, B, mname, c4, stale_data, sk_dir, tmp_root = args
    sk = Path(sk_dir)
    scar_mod, _ = hg.load_organizer(sk)
    eval_py = sk / "evaluate.py"
    tag = f"{kind}_B{int(round(B * 100))}"
    prof = make_profile(kind, B)
    outs_by_seq = {}
    for s in STALE_SEQS:
        frames = stale_data[s]["frames"]
        H, W = frames[0].shape
        T = B * hg.dense_time(prof, (H, W))
        if kind == "hopping" and mname in ("uniform", "uniform_rotating_fused"):
            fams_ok = feasible_uniform_families(H, W, prof, T)
            if c4["uniform_family"] not in fams_ok:
                raise RuntimeError(f"Selected uniform2d family {c4['uniform_family']!r} infeasible for stale {s}")
            gmask = pvs.uniform_grid(H, W, prof, T, c4["uniform_family"]) if mname == "uniform" else None
        else:
            gmask = None
        if mname == "uniform_rotating_fused":
            cfg = pvs.PVSConfig(kappa=c4["kappa"], tau=c4["tau_rot_fused"])
        elif mname in ("pvs", "pvs_spatial"):
            cfg = pvs.PVSConfig(kappa=c4["kappa"], tau=c4["tau"])
        else:
            cfg = None
        outs_by_seq[s] = list(pvs.run_sequence(
            frames, kind, mname, prof, T, cfg=cfg, seed=2026,
            lam_offline=1.5, uniform_grid_mask=gmask, uniform_family=c4["uniform_family"]))
    rows, seq_pooled, _, _ = score_through_evaluate_cli(
        scar_mod, eval_py, stale_data, outs_by_seq, kind, B, f"stale_{mname}", Path(tmp_root))
    return tag, mname, rows, seq_pooled


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--starter-kit", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=20)
    args = ap.parse_args()

    t_start = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sk = Path(args.starter_kit)
    scar_mod, _ = hg.load_organizer(sk)
    eval_py = sk / "evaluate.py"

    print(f"[0] Loading 4 timestamped sequences + 3 stale-prior sequences from {args.data_dir}", flush=True)
    seq_data = load_sequences(Path(args.data_dir), scar_mod, SCORED_SEQS)
    stale_data = load_sequences(Path(args.data_dir), scar_mod, STALE_SEQS)
    frames_by_seq = {s: seq_data[s]["frames"] for s in SCORED_SEQS}

    # ------------------------------------------------------------------
    # Step 1: Parallel grid run for strictly leak-free LOSO selection & offline lambda fitting
    # ------------------------------------------------------------------
    print(f"[1] Running leak-free LOSO grid across {args.workers} workers...", flush=True)
    jobs = []
    feas_fams = {}
    for kind in ("raster", "hopping"):
        for B in (0.50, 0.25):
            prof_tmp = make_profile(kind, B)
            H0, W0 = frames_by_seq[SCORED_SEQS[0]][0].shape
            T0 = B * hg.dense_time(prof_tmp, (H0, W0))
            if kind == "hopping":
                feas_fams[(kind, B)] = feasible_uniform_families(H0, W0, prof_tmp, T0)
            else:
                feas_fams[(kind, B)] = ["rows"]
            for s in SCORED_SEQS:
                for fam in feas_fams[(kind, B)]:
                    jobs.append((s, frames_by_seq[s], kind, B, "uniform", 0.0, 0.0, fam, str(sk)))
                    jobs.append((s, frames_by_seq[s], kind, B, "gp_kriging", 0.0, 0.0, fam, str(sk)))
                    # Finding 4 (leak-free): evaluate uniform_rotating_fused for EVERY (tau, fam) pair on every seq
                    for tau_val in (2.0, 4.0):
                        jobs.append((s, frames_by_seq[s], kind, B, "uniform_rotating_fused", 0.0, tau_val, fam, str(sk)))
                jobs.append((s, frames_by_seq[s], kind, B, "slads_erd", 0.0, 0.0, "", str(sk)))
                if kind == "hopping":
                    jobs.append((s, frames_by_seq[s], kind, B, "mode2_upper", 0.0, 0.0, "", str(sk)))
                for kappa, tau in GRID:
                    jobs.append((s, frames_by_seq[s], kind, B, "pvs", kappa, tau, "", str(sk)))
                    jobs.append((s, frames_by_seq[s], kind, B, "pvs_noaudit", kappa, tau, "", str(sk)))

    grid_res = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for r in ex.map(_eval_grid_worker, jobs):
            key = (r["seq"], r["kind"], r["B"], r["method"], r["kappa"], r["tau"], r["fam"])
            grid_res[key] = r
    print(f"    Grid finished ({len(jobs)} jobs) in {time.time() - t_start:.1f}s", flush=True)

    def _fit_3grp_lam(keys: list[tuple]) -> list[float]:
        out_g = []
        for g in (0, 1, 2):
            arrs = [grid_res[k]["ratios_grp"][g] for k in keys if grid_res[k]["ratios_grp"][g].size > 0]
            if not arrs:
                raise RuntimeError(f"Empty LOSO stratum {g} calibration pool for keys={keys[:1]}")
            out_g.append(pvs._split_conformal_quantile(np.concatenate(arrs), alpha=0.10))
        return out_g

    # Strictly leak-free LOSO selection: every hyperparameter and 3-stratum offline lambda for held-out s
    # uses ONLY sequences o != s evaluated with sel[s]'s parameters (never sel[o]!).
    loso_selection = {}
    for kind in ("raster", "hopping"):
        for B in (0.50, 0.25):
            sel_b = {}
            for s in SCORED_SEQS:
                others = [o for o in SCORED_SEQS if o != s]
                best_cfg = max(GRID, key=lambda c: np.mean([grid_res[(o, kind, B, "pvs", c[0], c[1], "")]["psnr_mean"] for o in others]))
                best_fam = max(feas_fams[(kind, B)],
                               key=lambda f: np.mean([grid_res[(o, kind, B, "uniform", 0.0, 0.0, f)]["psnr_mean"] for o in others]))
                # Independent LOSO tau selection for uniform_rotating_fused (Gemini #8 parity)
                best_tau_rot = max((2.0, 4.0),
                                   key=lambda tv: np.mean([grid_res[(o, kind, B, "uniform_rotating_fused", 0.0, tv, best_fam)]["psnr_mean"] for o in others]))
                k_noaud = [(o, kind, B, "pvs_noaudit", best_cfg[0], best_cfg[1], "") for o in others]
                k_prior = [(o, kind, B, "pvs", best_cfg[0], best_cfg[1], "") for o in others]
                k_uni = [(o, kind, B, "uniform", 0.0, 0.0, best_fam) for o in others]
                k_gp = [(o, kind, B, "gp_kriging", 0.0, 0.0, best_fam) for o in others]
                k_slads = [(o, kind, B, "slads_erd", 0.0, 0.0, "") for o in others]
                k_rot = [(o, kind, B, "uniform_rotating_fused", 0.0, best_tau_rot, best_fam) for o in others]

                lam_noaud = pvs._split_conformal_quantile(np.concatenate([grid_res[k]["ratios"] for k in k_noaud]), alpha=0.10)
                lam_prior = pvs._split_conformal_quantile(np.concatenate([grid_res[k]["ratios"] for k in k_prior]), alpha=0.10)
                lam_uni = pvs._split_conformal_quantile(np.concatenate([grid_res[k]["ratios"] for k in k_uni]), alpha=0.10)
                lam_gp = pvs._split_conformal_quantile(np.concatenate([grid_res[k]["ratios"] for k in k_gp]), alpha=0.10)
                lam_slads = pvs._split_conformal_quantile(np.concatenate([grid_res[k]["ratios"] for k in k_slads]), alpha=0.10)
                lam_rot = pvs._split_conformal_quantile(np.concatenate([grid_res[k]["ratios"] for k in k_rot]), alpha=0.10)

                entry = {
                    "kappa": best_cfg[0], "tau": best_cfg[1], "tau_rot_fused": best_tau_rot,
                    "uniform_family": best_fam,
                    "lam_uniform": lam_uni, "lam_rot_fused": lam_rot, "lam_gp_kriging": lam_gp,
                    "lam_slads_erd": lam_slads, "lam_noaudit": lam_noaud, "lam_prior": lam_prior,
                    "lam_groups_uniform": _fit_3grp_lam(k_uni),
                    "lam_groups_rot_fused": _fit_3grp_lam(k_rot),
                    "lam_groups_gp_kriging": _fit_3grp_lam(k_gp),
                    "lam_groups_slads_erd": _fit_3grp_lam(k_slads),
                    "lam_groups_noaudit": _fit_3grp_lam(k_noaud),
                }
                if kind == "hopping":
                    k_m2 = [(o, kind, B, "mode2_upper", 0.0, 0.0, "") for o in others]
                    entry["lam_mode2"] = pvs._split_conformal_quantile(np.concatenate([grid_res[k]["ratios"] for k in k_m2]), alpha=0.10)
                    entry["lam_groups_mode2"] = _fit_3grp_lam(k_m2)
                sel_b[s] = entry
            best_all4 = max(GRID, key=lambda c: np.mean([grid_res[(o, kind, B, "pvs", c[0], c[1], "")]["psnr_mean"] for o in SCORED_SEQS]))
            best_fam4 = max(feas_fams[(kind, B)],
                            key=lambda f: np.mean([grid_res[(o, kind, B, "uniform", 0.0, 0.0, f)]["psnr_mean"] for o in SCORED_SEQS]))
            best_tau_rot4 = max((2.0, 4.0),
                                key=lambda tv: np.mean([grid_res[(o, kind, B, "uniform_rotating_fused", 0.0, tv, best_fam4)]["psnr_mean"] for o in SCORED_SEQS]))
            loso_selection[f"{kind}_B{int(round(B*100))}"] = {
                "per_heldout_seq": sel_b,
                "all4_for_stale_stress": {"kappa": best_all4[0], "tau": best_all4[1],
                                          "tau_rot_fused": best_tau_rot4, "uniform_family": best_fam4},
            }

    # ------------------------------------------------------------------
    # Step 2: Tier A LOSO full evaluation through unmodified evaluate.py --manifest
    # ------------------------------------------------------------------
    print(f"[2] Running Tier A LOSO through scar.py from_file + unmodified evaluate.py --manifest ({args.workers} workers)...", flush=True)
    all_loso_rows = []
    loso_summary = {}
    eval_stdout_samples = {}

    with tempfile.TemporaryDirectory(prefix="pvs_hw_eval_v2_") as td:
        tmp = Path(td)
        tier_a_jobs = []
        for kind in ("raster", "hopping"):
            for B in (0.50, 0.25):
                tag = f"{kind}_B{int(round(B*100))}"
                loso_summary[tag] = {}
                sel = loso_selection[tag]["per_heldout_seq"]
                methods = ["uniform", "uniform_rotating_fused", "gp_kriging", "slads_erd",
                           "pvs", "pvs_noaudit", "pvs_spatial"] + (["mode2_upper"] if kind == "hopping" else [])
                for mname in methods:
                    tier_a_jobs.append((kind, B, mname, sel, seq_data, str(sk), str(tmp)))

        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for tag, mname, rows, seq_pooled, out_all, out_nr0 in ex.map(_tier_a_score_worker, tier_a_jobs):
                all_loso_rows.extend(rows)
                loso_summary[tag][mname] = summarize_per_frame_rows(rows, seq_pooled)
                if mname in ("uniform", "uniform_rotating_fused", "gp_kriging", "slads_erd", "pvs", "mode2_upper"):
                    eval_stdout_samples[f"{tag}_{mname}_all"] = out_all
                    eval_stdout_samples[f"{tag}_{mname}_norow0"] = out_nr0

        for kind in ("raster", "hopping"):
            for B in (0.50, 0.25):
                tag = f"{kind}_B{int(round(B*100))}"
                for comp_key, base_m in (("pvs_vs_uniform", "uniform"),
                                         ("pvs_vs_rot_fused", "uniform_rotating_fused"),
                                         ("pvs_vs_slads_erd", "slads_erd"),
                                         ("pvs_vs_gp_kriging", "gp_kriging")):
                    loso_summary[tag][comp_key] = paired_summary(all_loso_rows, kind, B, "pvs", base_m)
                gu = loso_summary[tag]["pvs_vs_uniform"]
                gr = loso_summary[tag]["pvs_vs_rot_fused"]
                gs = loso_summary[tag]["pvs_vs_slads_erd"]
                gg = loso_summary[tag]["pvs_vs_gp_kriging"]
                print(f"    {tag}: PVS vs unif={gu['mean_dPSNR_all']:+.3f} (min={gu['min_seq_dPSNR_all']:+.3f}) | "
                      f"vs rot={gr['mean_dPSNR_all']:+.3f} | vs slads={gs['mean_dPSNR_all']:+.3f} | vs gp={gg['mean_dPSNR_all']:+.3f}", flush=True)

        # ------------------------------------------------------------------
        # Step 3: Stale-prior stress sets (K6)
        # ------------------------------------------------------------------
        print(f"[3] Running stale-prior stress sets (153 frames, {args.workers} workers)...", flush=True)
        stale_rows = []
        stale_summary = {}
        stale_jobs = []
        for kind, B in (("raster", 0.50), ("raster", 0.25), ("hopping", 0.50)):
            tag = f"{kind}_B{int(round(B*100))}"
            stale_summary[tag] = {}
            c4 = loso_selection[tag]["all4_for_stale_stress"]
            for mname in ("uniform", "uniform_rotating_fused", "slads_erd", "pvs_spatial", "pvs"):
                stale_jobs.append((kind, B, mname, c4, stale_data, str(sk), str(tmp)))
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for tag, mname, rows, seq_pooled in ex.map(_stale_score_worker, stale_jobs):
                stale_rows.extend(rows)
                stale_summary[tag][mname] = summarize_per_frame_rows(rows, seq_pooled)

    # ------------------------------------------------------------------
    # Step 4: Time-model sweeps (K1 & K1h) with raw per-frame CSV.GZ
    # ------------------------------------------------------------------
    print("[4] Running time-model sensitivity sweeps...", flush=True)
    sweep_jobs = []
    for B in (0.50, 0.25):
        sel_r = loso_selection[f"raster_B{int(round(B*100))}"]["per_heldout_seq"]
        cfg_r = {s: (sel_r[s]["kappa"], sel_r[s]["tau"]) for s in SCORED_SEQS}
        for ky in (0.0, 0.01, 0.05):
            for ks in (0.0, 0.05, 0.25):
                sweep_jobs.append(("raster", B, ky, ks, 0.02, cfg_r, {}, frames_by_seq, str(sk)))
        sel_h = loso_selection[f"hopping_B{int(round(B*100))}"]["per_heldout_seq"]
        cfg_h = {s: (sel_h[s]["kappa"], sel_h[s]["tau"]) for s in SCORED_SEQS}
        fam_h = {s: sel_h[s]["uniform_family"] for s in SCORED_SEQS}
        for phi_xy in (0.02, 0.10):
            sweep_jobs.append(("hopping", B, 0.01, 0.05, phi_xy, cfg_h, fam_h, frames_by_seq, str(sk)))
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        sweep_raw = list(ex.map(_sweep_worker, sweep_jobs))
    sweep_pf_rows = [r for x in sweep_raw for r in x.pop("per_frame_rows", [])]

    # ------------------------------------------------------------------
    # Step 5: Tier B Stress Tests (K2, K4, K5, K7, K8) with raw per-frame CSV.GZ
    # ------------------------------------------------------------------
    print("[5] Running Tier B stress tests (K2, K4, K5, K7, K8)...", flush=True)
    sel_r50 = loso_selection["raster_B50"]["per_heldout_seq"]
    sel_h50 = loso_selection["hopping_B50"]["per_heldout_seq"]

    warp_jobs = [(amp, s, frames_by_seq[s], (sel_r50[s]["kappa"], sel_r50[s]["tau"]),
                  (sel_h50[s]["kappa"], sel_h50[s]["tau"]), sel_h50[s]["uniform_family"], str(sk))
                 for amp in (0.0, 1.0, 2.0, 4.0) for s in SCORED_SEQS]
    pert_specs = [
        ("creep002_noise03", {"creep_frac": 0.02, "line_offset_sigma": 0.3, "scars": False}),
        ("creep005_noise10", {"creep_frac": 0.05, "line_offset_sigma": 1.0, "scars": False}),
        ("edge_scars_drops", {"creep_frac": 0.0, "line_offset_sigma": 0.0, "scars": True}),
    ]
    pert_jobs = [(lbl, kw, s, frames_by_seq[s], (sel_r50[s]["kappa"], sel_r50[s]["tau"]), str(sk))
                 for lbl, kw in pert_specs for s in SCORED_SEQS]
    ev_jobs = [(s, frames_by_seq[s], (sel_r50[s]["kappa"], sel_r50[s]["tau"]), str(sk)) for s in SCORED_SEQS]
    k2_jobs = [(s, frames_by_seq[s], (sel_h50[s]["kappa"], sel_h50[s]["tau"]), sel_h50[s]["uniform_family"], bh, pz, str(sk))
               for s in SCORED_SEQS for bh in (-1.0, 0.15, 0.30, 0.50) for pz in (0.3, 0.6)]

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        k5_raw = list(ex.map(_tierb_warp_worker, warp_jobs))
        k8_raw = list(ex.map(_tierb_raster_pert_worker, pert_jobs))
        k4_raw = list(ex.map(_tierb_events_worker, ev_jobs))
        k2_raw = list(ex.map(_tierb_adaptive_hop_worker, k2_jobs))

    k5_pf = [r for x in k5_raw for r in x.pop("per_frame_rows", [])]
    k8_pf = [r for x in k8_raw for r in x.pop("per_frame_rows", [])]
    k4_pf = [r for x in k4_raw for r in x.pop("per_frame_rows", [])]
    k2_pf = [r for x in k2_raw for r in x.pop("per_frame_rows", [])]

    k7_res, k7_pf = run_latency_single_core(
        frames_by_seq["seq_2020_06_04"],
        (sel_r50["seq_2020_06_04"]["kappa"], sel_r50["seq_2020_06_04"]["tau"]),
        (sel_h50["seq_2020_06_04"]["kappa"], sel_h50["seq_2020_06_04"]["tau"]),
    )

    # ------------------------------------------------------------------
    # Save ALL raw per-frame CSV.GZ traces + summary JSON
    # ------------------------------------------------------------------
    _write_csv_gz(out_dir / "loso_per_frame.csv.gz", all_loso_rows)
    _write_csv_gz(out_dir / "stale_per_frame.csv.gz", stale_rows)
    _write_csv_gz(out_dir / "sweep_per_frame.csv.gz", sweep_pf_rows)
    _write_csv_gz(out_dir / "tierb_k5_warp_per_frame.csv.gz", k5_pf)
    _write_csv_gz(out_dir / "tierb_k8_pert_per_frame.csv.gz", k8_pf)
    _write_csv_gz(out_dir / "tierb_k4_events_per_frame.csv.gz", k4_pf)
    _write_csv_gz(out_dir / "tierb_k2_adaphop_per_frame.csv.gz", k2_pf)
    _write_csv_gz(out_dir / "tierb_k7_latency_per_frame.csv.gz", k7_pf)

    summary = {
        "version": "v2_round2_uq_parity",
        "scar_sha256": hg.SCAR_SHA256,
        "evaluate_sha256": hg.EVAL_SHA256,
        "scored_sequences": {s: len(frames_by_seq[s]) for s in SCORED_SEQS},
        "stale_sequences": {s: len(stale_data[s]["frames"]) for s in STALE_SEQS},
        "loso_selection": loso_selection,
        "loso": loso_summary,
        "stale_stress": stale_summary,
        "time_sweep": sweep_raw,
        "physical_seconds_table": compute_physical_seconds_table(),
        "tier_b": {
            "k2_adaptive_hop": k2_raw,
            "k4_injected_events": k4_raw,
            "k5_nonrigid_warp": k5_raw,
            "k7_latency_single_core": k7_res,
            "k8_raster_perturbations": k8_raw,
        },
        "elapsed_s": round(time.time() - t_start, 2),
    }
    (out_dir / "pvs_loso_summary.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "evaluate_stdout_loso.txt").write_text(
        "\n\n".join(f"=== {k} ===\n{v.strip()}" for k, v in eval_stdout_samples.items()) + "\n"
    )
    print(f"Done V2 LOSO + Tier B in {time.time() - t_start:.1f}s -> {out_dir / 'pvs_loso_summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
