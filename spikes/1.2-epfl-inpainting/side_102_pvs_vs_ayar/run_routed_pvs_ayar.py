#!/usr/bin/env python3
"""
run_routed_pvs_ayar.py - Pre-registered domain-routed filler arm on PVS-chosen rows (PREREG_ROUTED.md).

Arm: `pvs_rows__ayar_paper_routed_bih`
  - Threshold: MAX_RUN = 3 consecutive missing rows (Ayar et al. 2025 SI Table S2;
    committed generator `side_102b/ayar_faithful/train_ayar_faithful.py:70-92` `paper_row_mask(..., max_run=3)`).
  - Fallback for wide runs (L >= 4): `biharmonic_2d` (organizer starter baseline, physical `[0, dtype_max]` clip).
  - Two-stage domain-preserving routing:
      * If no run has L > 3 (100% of B50 frames): run frozen OOF `ayar2025_pcnn_paper` directly.
      * If any run has L > 3: Stage 1 fills wide gaps with `biharmonic_2d` from true observed pixels `~mask`;
        Stage 2 runs frozen OOF `ayar2025_pcnn_paper` on `mask_narrow` only (guaranteed max_consecutive <= 3)
        with `mask_wide` already populated by Stage 1 so no L >= 4 black hole enters the network.

Outputs dedicated raw logs under `out_dir` without touching existing `30d4f26` logs.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
for _p in (
    str(HERE),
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
import run_pvs_vs_ayar as base  # noqa: E402
from eval_ayar_faithful import (  # noqa: E402
    EXPECTED_SPLIT_SHA256,
    ayar_reconstruct,
    load_model,
    sha256_file,
)
from models_102b import biharmonic_2d, clip_physical, state_dict_sha256, validate_2d_inputs  # noqa: E402
from train_ayar_faithful import max_consecutive  # noqa: E402

ARM_ID = "pvs_rows__ayar_paper_routed_bih"
MAX_RUN = 3  # Committed source: train_ayar_faithful.py:70-92 paper_row_mask(..., max_run=3)


def split_row_runs(mask: np.ndarray, max_run: int = MAX_RUN) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Partition a whole-row boolean mask (True = missing) into wide runs (L > max_run) and narrow runs (L <= max_run)."""
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError(f"Expected 2D mask, got shape {mask.shape}")
    H, W = mask.shape
    row_missing = mask[:, 0]
    if not np.array_equal(mask, np.repeat(row_missing[:, None], W, axis=1)):
        raise ValueError("Domain-routed row filler requires a whole-row mask (partial-row missingness rejected)")

    row_wide = np.zeros(H, dtype=bool)
    row_narrow = np.zeros(H, dtype=bool)
    r = 0
    while r < H:
        if not row_missing[r]:
            r += 1
            continue
        r_end = r + 1
        while r_end < H and row_missing[r_end]:
            r_end += 1
        if (r_end - r) > max_run:
            row_wide[r:r_end] = True
        else:
            row_narrow[r:r_end] = True
        r = r_end

    if max_consecutive(row_narrow) > max_run:
        raise AssertionError(f"Invariant violated: max_consecutive(row_narrow) > {max_run}")
    mask_wide = np.repeat(row_wide[:, None], W, axis=1)
    mask_narrow = np.repeat(row_narrow[:, None], W, axis=1)
    if not np.array_equal(mask, mask_wide | mask_narrow) or (mask_wide & mask_narrow).any():
        raise AssertionError("Row-run partition failed disjointness/completeness check")
    return mask_wide, mask_narrow, int(row_wide.sum()), int(row_narrow.sum())


def routed_reconstruct_single(model_paper, gt: np.ndarray, mask: np.ndarray, dmax: float, dev,
                              bih_rec_precomp: np.ndarray | None = None,
                              bih_clip_precomp: int = 0,
                              bih_ms_precomp: float = 0.0) -> dict:
    """Two-stage domain-preserving routed filler (PREREG_ROUTED.md §2.3)."""
    y_in = np.where(mask, 0.0, gt)
    validate_2d_inputs(y_in, mask)  # fail loud on all-masked, NaN, zero-variance
    mask_wide, mask_narrow, wide_rows, narrow_rows = split_row_runs(mask, MAX_RUN)

    if not mask_wide.any():
        # Entirely inside Ayar paper's <= 3 consecutive-row training domain (100% of B50 frames)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        pred_raw, mfin = ayar_reconstruct(model_paper, y_in, mask, dmax, dev)
        torch.cuda.synchronize()
        ay_ms = (time.perf_counter() - t0) * 1e3
        pred_c, n_clip = clip_physical(pred_raw, mask, dmax)
        recon = np.where(mask, pred_c, gt)
        h0 = int((mask & ~mfin).sum())
        return {
            "recon": recon,
            "n_clipped_px": int(n_clip),
            "hole_mask0_px": h0,
            "wide_rows": 0,
            "narrow_rows": narrow_rows,
            "wide_frac": 0.0,
            "narrow_frac": float(mask_narrow.mean()),
            "stage1_bih_ms": 0.0,
            "stage2_ayar_ms": float(ay_ms),
            "fill_ms": float(ay_ms),
        }

    # Stage 1: wide-gap biharmonic fallback from true observed pixels ~mask
    if bih_rec_precomp is None:
        t0 = time.perf_counter()
        bih_raw = biharmonic_2d(y_in, mask)
        bih_ms = (time.perf_counter() - t0) * 1e3
        bih_c, _ = clip_physical(bih_raw, mask, dmax)
        n_clip_wide = int(((bih_raw[mask_wide] < 0.0) | (bih_raw[mask_wide] > dmax)).sum())
        rec_fb = np.where(mask, bih_c, gt)
    else:
        rec_fb = bih_rec_precomp
        n_clip_wide = int(bih_clip_precomp)
        bih_ms = float(bih_ms_precomp)

    if not mask_narrow.any():
        return {
            "recon": rec_fb,
            "n_clipped_px": n_clip_wide,
            "hole_mask0_px": 0,
            "wide_rows": wide_rows,
            "narrow_rows": 0,
            "wide_frac": float(mask_wide.mean()),
            "narrow_frac": 0.0,
            "stage1_bih_ms": bih_ms,
            "stage2_ayar_ms": 0.0,
            "fill_ms": bih_ms,
        }

    # Stage 2: in-domain ayar_paper on mask_narrow only (wide gaps already filled by rec_fb)
    y_stage2 = np.where(mask_narrow, 0.0, rec_fb)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    pred_raw, mfin = ayar_reconstruct(model_paper, y_stage2, mask_narrow, dmax, dev)
    torch.cuda.synchronize()
    ay_ms = (time.perf_counter() - t0) * 1e3
    pred_c, n_clip_narrow = clip_physical(pred_raw, mask_narrow, dmax)
    recon = np.where(mask_narrow, pred_c, rec_fb)
    h0 = int((mask_narrow & ~mfin).sum())
    return {
        "recon": recon,
        "n_clipped_px": int(n_clip_wide + n_clip_narrow),
        "hole_mask0_px": h0,
        "wide_rows": wide_rows,
        "narrow_rows": narrow_rows,
        "wide_frac": float(mask_wide.mean()),
        "narrow_frac": float(mask_narrow.mean()),
        "stage1_bih_ms": bih_ms,
        "stage2_ayar_ms": float(ay_ms),
        "fill_ms": float(bih_ms + ay_ms),
    }


def _bih_wide_worker(args):
    key, gt, mask, mask_wide, dmax = args
    y_in = np.where(mask, 0.0, gt)
    t0 = time.perf_counter()
    raw = biharmonic_2d(y_in, mask)
    dt_ms = (time.perf_counter() - t0) * 1e3
    pred_c, _ = clip_physical(raw, mask, dmax)
    n_clip_wide = int(((raw[mask_wide] < 0.0) | (raw[mask_wide] > dmax)).sum())
    rec_fb = np.where(mask, pred_c, gt)
    return key, rec_fb, n_clip_wide, float(dt_ms)


def run_routed_forced_failure_checks(model_paper, dev) -> dict:
    y = np.linspace(0.0, 1000.0, 32 * 32).reshape(32, 32)
    m_all = np.ones((32, 32), bool)
    m_rows = np.zeros((32, 32), bool)
    m_rows[8:14] = True
    m_nonrow = np.zeros((32, 32), bool)
    m_nonrow[8:12, 5:15] = True
    y_nan = y.copy()
    y_nan[0, 0] = np.nan
    y_zero = np.full((32, 32), 42.0)

    out = {}
    for tag, arr, msk in (
        ("routed_all_masked", y, m_all),
        ("routed_nan_observed", y_nan, m_rows),
        ("routed_zero_variance", y_zero, m_rows),
        ("routed_non_whole_row_mask", y, m_nonrow),
    ):
        try:
            routed_reconstruct_single(model_paper, arr, msk, 65535.0, dev)
        except ValueError as exc:
            out[tag] = f"raised ValueError: {exc}"
            continue
        raise AssertionError(f"Forced-failure check FAILED: {tag} did not raise ValueError")
    return out


def verify_reference_parity(rows: list[dict], ref_csv: Path, dataset_tag: str) -> dict:
    """Assert exact mask parity against pvs_shipped and exact B50 score parity against pvs_rows__ayar_paper."""
    ref_pvs = {}
    ref_ayp = {}
    with gzip.open(ref_csv, "rt", newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            k = (r["budget_tag"], r["sequence"], int(r["frame_index"]))
            if r["arm"] == "pvs_shipped":
                ref_pvs[k] = r
            elif r["arm"] == "pvs_rows__ayar_paper":
                ref_ayp[k] = r

    max_b50_dpsnr = 0.0
    max_b50_dfpsnr = 0.0
    n_mask_ok = 0
    n_b50_ok = 0
    for r in rows:
        k = (r["budget_tag"], r["sequence"], int(r["frame_index"]))
        rp = ref_pvs[k]
        if int(r["lines_traversed"]) != int(rp["lines_traversed"]):
            raise AssertionError(f"Mask lines mismatch vs pvs_shipped at {dataset_tag}/{k}")
        if abs(float(r["missing_fraction"]) - float(rp["missing_fraction"])) > 1e-12:
            raise AssertionError(f"Missing fraction mismatch vs pvs_shipped at {dataset_tag}/{k}")
        n_mask_ok += 1
        if r["budget_tag"] == "B50":
            if int(r["wide_rows"]) != 0:
                raise AssertionError(f"Expected 0 wide rows at B50, got {r['wide_rows']} at {k}")
            ra = ref_ayp[k]
            max_b50_dpsnr = max(max_b50_dpsnr, abs(float(r["PSNR"]) - float(ra["PSNR"])))
            max_b50_dfpsnr = max(max_b50_dfpsnr, abs(float(r["full_PSNR"]) - float(ra["full_PSNR"])))
            n_b50_ok += 1

    if max_b50_dpsnr > 1e-5 or max_b50_dfpsnr > 1e-5:
        raise AssertionError(f"B50 identity mismatch vs pvs_rows__ayar_paper: dp={max_b50_dpsnr:.3e}, df={max_b50_dfpsnr:.3e}")
    return {
        "n_mask_checked": n_mask_ok,
        "n_b50_identity_checked": n_b50_ok,
        "max_abs_b50_dPSNR": max_b50_dpsnr,
        "max_abs_b50_dfull_PSNR": max_b50_dfpsnr,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--starter-kit", required=True)
    ap.add_argument("--split-manifest", required=True)
    ap.add_argument("--loso-summary", required=True)
    ap.add_argument("--ref-primary-csv", required=True)
    ap.add_argument("--ref-stale-csv", required=True)
    ap.add_argument("--ref-meta", required=True)
    ap.add_argument("--weights-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tmp-dir", required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    t_start = time.time()
    base._cpu_init()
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
    loso_sel = json.loads(Path(args.loso_summary).read_text(encoding="utf-8"))["loso_selection"]
    ref_meta = json.loads(Path(args.ref_meta).read_text(encoding="utf-8"))

    # Verify frozen paper checkpoints match split & 30d4f26 run_meta exactly
    ckpt_info = {}
    for k in (0, 1, 2):
        p = weights_dir / f"ayar_faithful_paper_fold_{k}.pt"
        blob = torch.load(p, map_location="cpu", weights_only=True)
        mt = blob["meta"]
        fobj = next(x for x in split["folds"] if int(x["fold"]) == k)
        if set(mt["fit_sequences"]) & set(fobj["test_sequences"]) or set(mt["val_sequences"]) & set(fobj["test_sequences"]):
            raise RuntimeError(f"Leakage in paper fold {k}")
        if sorted(mt["test_sequences"]) != sorted(fobj["test_sequences"]):
            raise RuntimeError(f"Test sequence mismatch in paper fold {k}")
        sd_sha = state_dict_sha256(blob["state_dict"])
        if sd_sha != ref_meta["checkpoints"][f"paper_fold_{k}"]["state_dict_sha256"]:
            raise RuntimeError(f"Checkpoint state_dict SHA mismatch vs 30d4f26 for paper fold {k}")
        ckpt_info[f"paper_fold_{k}"] = {
            "file_sha256": sha256_file(p),
            "state_dict_sha256": sd_sha,
            "test_sequences": sorted(mt["test_sequences"]),
        }
    print("[0] Frozen checkpoint parity & zero-leakage check PASS (3/3 paper folds)", flush=True)

    models_paper = {k: load_model("paper", k, weights_dir, dev) for k in (0, 1, 2)}
    ff = run_routed_forced_failure_checks(models_paper[0], dev)
    (out_dir / "routed_forced_failure.json").write_text(json.dumps(ff, indent=2), encoding="utf-8")
    print(f"[0] Routed forced-failure checks PASS ({len(ff)} checks)", flush=True)

    # Warm up GPU kernels before timing
    for shape in ((200, 300), (256, 256)):
        y_w = np.linspace(0.0, 65535.0, shape[0] * shape[1]).reshape(shape)
        m_w = np.zeros(shape, bool)
        m_w[1::2] = True
        for _ in range(3):
            ayar_reconstruct(models_paper[0], np.where(m_w, 0.0, y_w), m_w, 65535.0, dev)
        torch.cuda.synchronize()

    prim_data = rpl.load_sequences(data_dir, scar_mod, base.PRIMARY_SEQS)
    stale_data = rpl.load_sequences(data_dir, scar_mod, base.STALE_SEQS)
    eval_stdouts = {}

    def _run_routed_suite(dataset_tag: str, seqs: list[str], seq_data: dict) -> list[dict]:
        suite_rows = []
        for btag, B, _ in base.BUDGETS:
            tag = f"raster_{btag}"
            print(f"\n=== [{dataset_tag}] {tag} (B={B}) {ARM_ID} ===", flush=True)
            pvs_by_seq = {}
            bih_jobs = []
            for s in seqs:
                sd = seq_data[s]
                frames = sd["frames"]
                dmax_list = [base.dtype_max_of(raw) for raw in sd["raw"]]
                H, W = frames[0].shape
                prof = rpl.make_profile("raster", B)
                T = B * hg.dense_time(prof, (H, W))
                if dataset_tag == "primary":
                    sel_s = loso_sel[tag]["per_heldout_seq"][s]
                    cfg = pvs.PVSConfig(kappa=sel_s["kappa"], tau=sel_s["tau"])
                    lam_prior = sel_s["lam_prior"]
                else:
                    c4 = loso_sel[tag]["all4_for_stale_stress"]
                    cfg = pvs.PVSConfig(kappa=c4["kappa"], tau=c4["tau"])
                    lam_prior = 1.5
                pvs_outs = list(pvs.run_sequence(frames, "raster", "pvs", prof, T, cfg=cfg, seed=2026, lam_offline=lam_prior))
                pvs_by_seq[s] = (pvs_outs, dmax_list)
                for t, o in enumerate(pvs_outs):
                    mask_wide, _, _, _ = split_row_runs(o.record.mask, MAX_RUN)
                    if mask_wide.any():
                        bih_jobs.append(((s, t), frames[t], o.record.mask, mask_wide, dmax_list[t]))

            bih_res = {}
            if bih_jobs:
                t_b = time.time()
                with ProcessPoolExecutor(max_workers=workers, initializer=base._cpu_init) as ex:
                    for key, rec_fb, n_clip_w, dt_ms in ex.map(_bih_wide_worker, bih_jobs, chunksize=4):
                        bih_res[key] = (rec_fb, n_clip_w, dt_ms)
                print(f"    Stage-1 biharmonic ({len(bih_jobs)} frames with L>{MAX_RUN} runs) done in {time.time() - t_b:.1f}s", flush=True)
            else:
                print(f"    Stage-1 biharmonic skipped (0 frames with L>{MAX_RUN} runs)", flush=True)

            arm_frames = {}
            extra_diag = {}
            for s in seqs:
                frames = seq_data[s]["frames"]
                pvs_outs, dmax_list = pvs_by_seq[s]
                fold = seq_fold[s]
                mdl = models_paper[fold]
                arm_frames[s] = []
                for t, o in enumerate(pvs_outs):
                    rec = o.record
                    pre = bih_res.get((s, t))
                    res = routed_reconstruct_single(
                        mdl, frames[t], rec.mask, dmax_list[t], dev,
                        bih_rec_precomp=pre[0] if pre is not None else None,
                        bih_clip_precomp=pre[1] if pre is not None else 0,
                        bih_ms_precomp=pre[2] if pre is not None else 0.0,
                    )
                    arm_frames[s].append({
                        "mask": rec.mask, "recon": res["recon"], "fold": fold,
                        "row_choice": "pvs_shipped", "filler": f"ayar_paper_routed_bih_maxrun{MAX_RUN}",
                        "lines_traversed": rec.lines_traversed, "time_total": rec.time_total,
                        "time_budget": rec.time_budget, "n_audit_rows": int(rec.audit[:, 0].sum()),
                        "n_clipped_px": res["n_clipped_px"], "hole_mask0_px": res["hole_mask0_px"],
                        "fill_ms": res["fill_ms"], "plan_ms": float(o.diag.get("plan_s", 0.0)) * 1e3,
                    })
                    extra_diag[(s, t)] = {
                        "wide_rows": res["wide_rows"],
                        "narrow_rows": res["narrow_rows"],
                        "wide_frac": res["wide_frac"],
                        "narrow_frac": res["narrow_frac"],
                        "stage1_bih_ms": res["stage1_bih_ms"],
                        "stage2_ayar_ms": res["stage2_ayar_ms"],
                    }

            cdir = tmp_dir / f"routed_{dataset_tag}_{btag}_{ARM_ID}"
            rows, out_all, _ = base.score_arm_cli(
                scar_mod, eval_py, cdir, seq_data, arm_frames,
                dataset_tag, btag, B, ARM_ID, compute_nr0=False,
            )
            for r in rows:
                r.update(extra_diag[(r["sequence"], int(r["frame_index"]))])
            eval_stdouts[f"{dataset_tag}_{btag}_{ARM_ID}_all"] = out_all
            suite_rows.extend(rows)

            by_s = {}
            for r in rows:
                by_s.setdefault(r["sequence"], []).append(r)
            m_psnr = float(np.mean([np.mean([x["PSNR"] for x in v]) for v in by_s.values()]))
            m_fpsnr = float(np.mean([np.mean([x["full_PSNR"] for x in v]) for v in by_s.values()]))
            m_ssim = float(np.mean([np.mean([x["SSIM"] for x in v]) for v in by_s.values()]))
            m_wf = float(np.mean([x["wide_frac"] for x in rows]))
            m_nf = float(np.mean([x["narrow_frac"] for x in rows]))
            print(
                f"    {ARM_ID}: mean_seq PSNR={m_psnr:.3f} full_PSNR={m_fpsnr:.3f} SSIM={m_ssim:.4f} "
                f"wide_frac={m_wf*100:.2f}% narrow_frac={m_nf*100:.2f}% hole0={sum(int(x['hole_mask0_px']) for x in rows)}",
                flush=True,
            )
        return suite_rows

    prim_rows = _run_routed_suite("primary", base.PRIMARY_SEQS, prim_data)
    stale_rows = _run_routed_suite("stale", base.STALE_SEQS, stale_data)

    p_check = verify_reference_parity(prim_rows, Path(args.ref_primary_csv), "primary")
    s_check = verify_reference_parity(stale_rows, Path(args.ref_stale_csv), "stale")
    print(f"\n[PARITY PASS] primary={p_check} | stale={s_check}", flush=True)

    base.write_csv_gz(out_dir / "routed_primary_per_frame.csv.gz", prim_rows)
    base.write_csv_gz(out_dir / "routed_stale_per_frame.csv.gz", stale_rows)
    (out_dir / "routed_evaluate_stdout.txt").write_text(
        "\n\n".join(f"=== {k} ===\n{v.strip()}" for k, v in eval_stdouts.items()) + "\n",
        encoding="utf-8",
    )

    meta = {
        "study": "side_102_pvs_vs_ayar_routed_followup",
        "arm": ARM_ID,
        "max_run_threshold": MAX_RUN,
        "threshold_source": "Ayar et al. 2025 SI Table S2; side_102b/ayar_faithful/train_ayar_faithful.py:70-92 paper_row_mask(max_run=3)",
        "fallback": "biharmonic_2d (skimage.restoration.inpaint_biharmonic, physical [0, dtype_max] clip)",
        "evidence_level": "development",
        "blind_looks": 0,
        "scar_sha256": hg.SCAR_SHA256,
        "evaluate_sha256": hg.EVAL_SHA256,
        "split_manifest_sha256": EXPECTED_SPLIT_SHA256,
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_peak_allocated_mb": round(torch.cuda.max_memory_allocated() / 1e6, 2),
        "workers": workers,
        "n_primary_rows": len(prim_rows),
        "n_stale_rows": len(stale_rows),
        "parity_primary": p_check,
        "parity_stale": s_check,
        "forced_failure": ff,
        "checkpoints": ckpt_info,
        "elapsed_s": round(time.time() - t_start, 2),
    }
    (out_dir / "routed_run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"DONE in {meta['elapsed_s']}s | peak GPU={meta['gpu_peak_allocated_mb']} MB", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
