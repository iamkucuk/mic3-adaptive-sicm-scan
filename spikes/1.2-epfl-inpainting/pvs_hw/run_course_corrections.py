#!/usr/bin/env python3
"""
run_course_corrections.py - Incremental workstation run resolving all in-flight trajectory audit items:
  1. Adds `uniform_rotating_fused` control (round-robin rotating uniform scan respecting age_max
     + identical PVS locally gated temporal fusion, LOSO-calibrated uncertainty, scored through
     unmodified starter_kit/evaluate.py --manifest both all-missing and norow0) across all 4
     timestamped sequences (391 frames) x 2 profiles x 2 budgets.
  2. Re-runs K5 non-rigid warp with deterministic zlib.crc32 seeding (replacing salted hash()).
  3. Re-runs K2 adaptive-hop crash check with causal range estimation (removing hardcoded 65535 floor).
  4. Merges updated blocks cleanly into pvs_loso_summary.json and loso_per_frame.csv.gz.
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hw_generator as hg
import pvs
import run_pvs_loso as rpl


def _rot_lam_worker(args):
    seq_name, frames, kind, B, tau, fam, sk_dir = args
    prof = rpl.make_profile(kind, B)
    H, W = frames[0].shape
    T = B * hg.dense_time(prof, (H, W))
    cfg = pvs.PVSConfig(kappa=4.0, tau=tau)
    outs = list(pvs.run_sequence(frames, kind, "uniform_rotating_fused", prof, T, cfg=cfg,
                                 seed=2026, lam_offline=1.5, keep_s=True, uniform_family=fam))
    ratios = []
    for t, o in enumerate(outs):
        miss = o.record.mask
        s = o.diag["s"]
        r = np.abs(frames[t][miss] - o.recon[miss]) / np.maximum(s[miss], 1e-12)
        step = max(1, r.size // 4000)
        ratios.append(r[::step].astype(np.float32))
    return (seq_name, kind, B), np.concatenate(ratios) if ratios else np.array([], np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--starter-kit", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=20)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    sk = Path(args.starter_kit)
    scar_mod, _ = hg.load_organizer(sk)
    eval_py = sk / "evaluate.py"

    summary_path = out_dir / "pvs_loso_summary.json"
    summary = json.loads(summary_path.read_text())
    loso_selection = summary["loso_selection"]

    seq_data = rpl.load_sequences(Path(args.data_dir), scar_mod, rpl.SCORED_SEQS)
    frames_by_seq = {s: seq_data[s]["frames"] for s in rpl.SCORED_SEQS}

    # 1. Fit LOSO offline lambda for uniform_rotating_fused (strictly on the 3 non-scored sequences)
    print("[1/3] Computing LOSO offline lambdas & evaluate.py scores for uniform_rotating_fused...", flush=True)
    lam_jobs = []
    for kind in ("raster", "hopping"):
        for B in (0.50, 0.25):
            tag = f"{kind}_B{int(round(B*100))}"
            sel = loso_selection[tag]["per_heldout_seq"]
            for s in rpl.SCORED_SEQS:
                lam_jobs.append((s, frames_by_seq[s], kind, B, sel[s]["tau"], sel[s]["uniform_family"], str(sk)))
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        ratios_map = dict(ex.map(_rot_lam_worker, lam_jobs))

    rot_rows = []
    rot_stdouts = {}
    with tempfile.TemporaryDirectory(prefix="pvs_hw_rot_") as td:
        tmp = Path(td)
        for kind in ("raster", "hopping"):
            for B in (0.50, 0.25):
                tag = f"{kind}_B{int(round(B*100))}"
                prof = rpl.make_profile(kind, B)
                sel = loso_selection[tag]["per_heldout_seq"]
                outs_by_seq = {}
                for s in rpl.SCORED_SEQS:
                    others = [o for o in rpl.SCORED_SEQS if o != s]
                    lam_rot = float(np.quantile(np.concatenate([ratios_map[(o, kind, B)] for o in others]), 0.90))
                    sel[s]["lam_rot_fused"] = lam_rot
                    frames = frames_by_seq[s]
                    H, W = frames[0].shape
                    T = B * hg.dense_time(prof, (H, W))
                    cfg = pvs.PVSConfig(kappa=sel[s]["kappa"], tau=sel[s]["tau"])
                    outs_by_seq[s] = list(pvs.run_sequence(
                        frames, kind, "uniform_rotating_fused", prof, T, cfg=cfg, seed=2026,
                        lam_offline=lam_rot, uniform_family=sel[s]["uniform_family"]))
                rows, seq_pooled, out_all, out_nr0 = rpl.score_through_evaluate_cli(
                    scar_mod, eval_py, seq_data, outs_by_seq, kind, B, "uniform_rotating_fused", tmp)
                rot_rows.extend(rows)
                summary["loso"][tag]["uniform_rotating_fused"] = rpl.summarize_per_frame_rows(rows, seq_pooled)
                rot_stdouts[f"{tag}_uniform_rotating_fused_all"] = out_all
                rot_stdouts[f"{tag}_uniform_rotating_fused_norow0"] = out_nr0
                mm = summary["loso"][tag]["uniform_rotating_fused"]["mean_of_seq_means"]
                pm = summary["loso"][tag]["pvs"]["mean_of_seq_means"]
                print(f"    {tag}: uniform_rotating_fused={mm['PSNR']:.3f} dB (nr0={mm['nr0_PSNR']:.3f}) | "
                      f"PVS-vs-rot_fused={pm['PSNR']-mm['PSNR']:+.3f} dB (nr0={pm['nr0_PSNR']-mm['nr0_PSNR']:+.3f})", flush=True)

    # Append uniform_rotating_fused rows into loso_per_frame.csv.gz (idempotent: drop any prior rot rows first)
    loso_csv = out_dir / "loso_per_frame.csv.gz"
    with gzip.open(loso_csv, "rt", newline="") as fh:
        existing_rows = [r for r in csv.DictReader(fh) if r["method"] != "uniform_rotating_fused"]
    all_rows = existing_rows + rot_rows
    fieldnames = list(all_rows[0].keys())
    with gzip.open(loso_csv, "wt", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(all_rows)

    # Also compute pvs_vs_rot_fused per sequence in summary
    for kind in ("raster", "hopping"):
        for B in (0.50, 0.25):
            tag = f"{kind}_B{int(round(B*100))}"
            p_by, r_by = {}, {}
            for r in all_rows:
                if r["kind"] == kind and abs(float(r["budget_frac"]) - B) < 1e-9:
                    if r["method"] == "pvs":
                        p_by.setdefault(r["sequence"], []).append(r)
                    elif r["method"] == "uniform_rotating_fused":
                        r_by.setdefault(r["sequence"], []).append(r)
            gains = {}
            for s in rpl.SCORED_SEQS:
                pr = sorted(p_by[s], key=lambda x: int(x["frame_index"]))
                rr = sorted(r_by[s], key=lambda x: int(x["frame_index"]))
                da = np.array([float(a["PSNR"]) - float(b["PSNR"]) for a, b in zip(pr, rr)])
                dn = np.array([float(a["nr0_PSNR"]) - float(b["nr0_PSNR"]) for a, b in zip(pr, rr)])
                gains[s] = {
                    "dPSNR_all": float(da.mean()), "dPSNR_nr0": float(dn.mean()),
                    "wins_all": int((da > 0).sum()), "wins_nr0": int((dn > 0).sum()), "n": len(pr),
                }
            summary["loso"][tag]["pvs_vs_rot_fused"] = {
                "per_sequence": gains,
                "mean_dPSNR_all": float(np.mean([g["dPSNR_all"] for g in gains.values()])),
                "mean_dPSNR_nr0": float(np.mean([g["dPSNR_nr0"] for g in gains.values()])),
            }

    # 2. Re-run K5 non-rigid warp with deterministic zlib.crc32 seeding
    print("[2/3] Re-running K5 non-rigid warp with deterministic CRC32 seeding...", flush=True)
    sel_r50 = loso_selection["raster_B50"]["per_heldout_seq"]
    sel_h50 = loso_selection["hopping_B50"]["per_heldout_seq"]
    warp_jobs = [(amp, s, frames_by_seq[s], (sel_r50[s]["kappa"], sel_r50[s]["tau"]),
                  (sel_h50[s]["kappa"], sel_h50[s]["tau"]), sel_h50[s]["uniform_family"], str(sk))
                 for amp in (0.0, 1.0, 2.0, 4.0) for s in rpl.SCORED_SEQS]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        k5_raw = list(ex.map(rpl._tierb_warp_worker, warp_jobs))
    summary["tier_b"]["k5_nonrigid_warp"] = k5_raw

    # 3. Re-run K2 adaptive hop with causal range estimation (no hardcoded 65535 floor)
    print("[3/3] Re-running K2 adaptive hop without hardcoded 65535 floor...", flush=True)
    k2_jobs = [(s, frames_by_seq[s], (sel_h50[s]["kappa"], sel_h50[s]["tau"]), bh, pz)
               for s in rpl.SCORED_SEQS for bh in (0.05, 0.15, 0.30, 0.50) for pz in (0.3, 0.6, 0.9)]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        k2_raw = list(ex.map(rpl._tierb_adaptive_hop_worker, k2_jobs))
    summary["tier_b"]["k2_adaptive_hop"] = k2_raw
    summary["course_corrections_applied"] = {
        "cc1_prereg_commit_ref": "1f534a2",
        "cc2_post_prereg_deviations_logged": True,
        "cc3_k5_deterministic_crc32": True,
        "cc4_k2_causal_range_no_65535_floor": True,
        "cc5_hopping_verify_window_documented": True,
        "cc6_uniform_rotating_fused_added_and_silent_fallbacks_removed": True,
        "elapsed_s": round(time.time() - t0, 2),
    }

    summary_path.write_text(json.dumps(summary, indent=2))
    stdout_path = out_dir / "evaluate_stdout_loso.txt"
    prev_txt = stdout_path.read_text() if stdout_path.exists() else ""
    marker = "\n\n=== raster_B50_uniform_rotating_fused_all ==="
    if marker in prev_txt:
        prev_txt = prev_txt.split(marker)[0]
    add_txt = "\n\n".join(f"=== {k} ===\n{v.strip()}" for k, v in rot_stdouts.items())
    stdout_path.write_text(prev_txt.rstrip() + "\n\n" + add_txt + "\n")
    print(f"Course corrections done in {time.time() - t0:.1f}s -> {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
