#!/usr/bin/env python3
"""
run_routed_next6.py - Pre-registered inference-only runner for Side Study 1.2 (`PREREG_NEXT6.md`,
branch `side-102-next6`):
  - Control: `pvs_rows__ayar_paper_a1_flip4_routed_bih` (`promote-102-tta` @ `d2fc213`)
  - Variant: `pvs_rows__ayar_paper_a1a0w_flip4_obsres_routed_bih` (2/3*A1_flip4 + 1/3*A0_flip4
             + damped fast-axis-smoothed observed-row residual bias correction sigma_x=8.0, gamma=0.50
             on Stage-2 narrow gaps `L <= 3`, identical Stage-1 `biharmonic_2d` on `L >= 4`)

Both arms use identical PVS masks, identical scan-time budgets (`B50`, `B25`),
identical `MAX_RUN = 3` / Stage-1 `biharmonic_2d`, 6 frozen committed OOF checkpoints (`../a1/`, `../a0/`),
and unmodified organizer `scar.py` and `evaluate.py`.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d

HERE = Path(__file__).resolve().parent
SIDE_PVS = HERE.parent
PARENT = SIDE_PVS.parent
for _p in (
    str(SIDE_PVS / "routed_next"),
    str(SIDE_PVS),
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
import run_routed_next as rnext  # noqa: E402
import run_routed_pvs_ayar as routed  # noqa: E402
from eval_ayar_faithful import (  # noqa: E402
    EXPECTED_SPLIT_SHA256,
    ayar_reconstruct,
    load_model,
    sha256_file,
)
from models_102b import biharmonic_2d, clip_physical, linear_2d, state_dict_sha256, validate_2d_inputs  # noqa: E402

CONTROL_ARM = "pvs_rows__ayar_paper_a1_flip4_routed_bih"
VARIANT_ARM = "pvs_rows__ayar_paper_a1a0w_flip4_obsres_routed_bih"
MAX_RUN = routed.MAX_RUN
W_A1 = 2.0 / 3.0
W_A0 = 1.0 / 3.0
SIGMA_X = 8.0
GAMMA = 0.50
COV_TOL = 1e-4
REPRO_TOL = 1e-5
EQUIV_TOL = 1e-10

EXPECTED_A0_FILE_SHA256 = {
    0: "853cd1b4fe69ab550fe52b03f77f2099ec896fa92969638ec62365770ad071b8",
    1: "191e16bfea3ed37adb2ddc69f0517123e563e8533c08d9f100fa58f5bc17e1d4",
    2: "42cb29db6803c3dc066bffe664744cde51847d0159a2671ff79cbc66f4abb424",
}
EXPECTED_A0_STATE_DICT_SHA256 = {
    0: "2c992572f9f7518a55f105b847b925c39b2dcf5ae3175f3ac8f66c1306719b35",
    1: "ba67fbf7062f9bee8182de5b402486e52195cece7efa37245f39e6a38d5bf1b5",
    2: "06f76f61b70f3769faefb9a632dad68825452493afa07d8d587348797f286cf4",
}


def verify_a0_checkpoints(weights_dir_a0: Path, split: dict, ref_a1_meta: dict) -> dict:
    info = {}
    for k in (0, 1, 2):
        fobj = next(x for x in split["folds"] if int(x["fold"]) == k)
        expected_test = sorted(fobj["test_sequences"])
        p0 = weights_dir_a0 / f"ayar_faithful_paper_fold_{k}.pt"
        if not p0.is_file():
            raise FileNotFoundError(f"Missing A0 checkpoint: fold {k}")

        fsha = sha256_file(p0)
        if fsha != EXPECTED_A0_FILE_SHA256[k]:
            raise RuntimeError(f"A0 file SHA-256 mismatch fold {k}: got {fsha}, expected {EXPECTED_A0_FILE_SHA256[k]}")

        b0 = torch.load(p0, map_location="cpu", weights_only=True)
        m0 = b0["meta"]
        if set(m0["fit_sequences"]) & set(expected_test) or set(m0["val_sequences"]) & set(expected_test):
            raise RuntimeError(f"Train/val leakage into test fold {k} for A0")
        if sorted(m0["test_sequences"]) != expected_test:
            raise RuntimeError(f"Test sequence mismatch in fold {k} for A0")
        aug_val = m0.get("aug", "none")
        if aug_val != "none":
            raise RuntimeError(f"Expected A0 aug='none', got {aug_val!r} on fold {k}")
        if int(m0["steps_completed"]) != rnext.EXPECTED_STEPS[k]:
            raise RuntimeError(f"A0 steps_completed mismatch fold {k}: got {m0['steps_completed']}, expected {rnext.EXPECTED_STEPS[k]}")
        if m0["init_hash"] != rnext.EXPECTED_INIT_HASH:
            raise RuntimeError(f"A0 init_hash mismatch fold {k}: got {m0['init_hash']}")

        sd0 = state_dict_sha256(b0["state_dict"])
        ref_sd0 = ref_a1_meta["checkpoints"]["A0"][f"paper_fold_{k}"]["state_dict_sha256"]
        if sd0 != EXPECTED_A0_STATE_DICT_SHA256[k] or sd0 != ref_sd0:
            raise RuntimeError(f"A0 state_dict_sha256 mismatch fold {k}: got {sd0}, expected {ref_sd0}")

        info[f"paper_fold_{k}"] = {
            "file_sha256": fsha,
            "state_dict_sha256": sd0,
            "init_hash": m0["init_hash"],
            "aug": aug_val,
            "steps_completed": int(m0["steps_completed"]),
            "test_sequences": expected_test,
        }
    return info


def apply_obsres_correction(
    y_in: np.ndarray,
    true_mask: np.ndarray,
    pred_raw: np.ndarray,
    sigma_x: float = SIGMA_X,
    gamma: float = GAMMA,
) -> np.ndarray:
    """Damped fast-axis-smoothed observed-row residual bias correction strictly from true observed pixels."""
    obs = ~true_mask
    if not obs.any():
        raise ValueError("apply_obsres_correction: no observed pixels")
    if not np.isfinite(y_in[obs]).all():
        raise ValueError("apply_obsres_correction: non-finite observed pixels")
    if not np.isfinite(pred_raw).all():
        raise ValueError("apply_obsres_correction: non-finite pred_raw")
    e_obs = np.where(obs, y_in - pred_raw, 0.0)
    e_sm = np.where(obs, gaussian_filter1d(e_obs, sigma=sigma_x, axis=1, mode="reflect"), 0.0)
    e_interp = linear_2d(e_sm, true_mask)
    return pred_raw + gamma * e_interp


def routed_reconstruct_a1a0w_flip4_obsres(
    model_a1,
    model_a0,
    gt: np.ndarray,
    mask: np.ndarray,
    dmax: float,
    dev,
    bih_rec_precomp: np.ndarray | None = None,
    bih_clip_precomp: int = 0,
    bih_ms_precomp: float = 0.0,
) -> dict:
    """Two-stage routed filler: Stage-1 biharmonic on L>=4, Stage-2 (2/3 A1 + 1/3 A0) 4-flip TTA + obsres on L<=3."""
    y_in = np.where(mask, 0.0, gt)
    validate_2d_inputs(y_in, mask)
    mask_wide, mask_narrow, wide_rows, narrow_rows = routed.split_row_runs(mask, MAX_RUN)

    if not mask_wide.any():
        rnext._sync_if_cuda(dev)
        t0 = time.perf_counter()
        pr1, m1 = rnext.ayar_reconstruct_flip4(model_a1, y_in, mask, dmax, dev)
        pr0, m0 = rnext.ayar_reconstruct_flip4(model_a0, y_in, mask, dmax, dev)
        pred_ens = W_A1 * pr1 + W_A0 * pr0
        pred_corr = apply_obsres_correction(y_in, mask, pred_ens)
        rnext._sync_if_cuda(dev)
        ay_ms = (time.perf_counter() - t0) * 1e3
        pred_c, n_clip = clip_physical(pred_corr, mask, dmax)
        recon = np.where(mask, pred_c, gt)
        h0 = int((mask & ~(m1 & m0)).sum())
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
            "n_clipped_px": int(n_clip_wide),
            "hole_mask0_px": 0,
            "wide_rows": wide_rows,
            "narrow_rows": 0,
            "wide_frac": float(mask_wide.mean()),
            "narrow_frac": 0.0,
            "stage1_bih_ms": bih_ms,
            "stage2_ayar_ms": 0.0,
            "fill_ms": bih_ms,
        }

    y_stage2 = np.where(mask_narrow, 0.0, rec_fb)
    rnext._sync_if_cuda(dev)
    t0 = time.perf_counter()
    pr1, m1 = rnext.ayar_reconstruct_flip4(model_a1, y_stage2, mask_narrow, dmax, dev)
    pr0, m0 = rnext.ayar_reconstruct_flip4(model_a0, y_stage2, mask_narrow, dmax, dev)
    pred_ens = W_A1 * pr1 + W_A0 * pr0
    pred_corr = apply_obsres_correction(y_in, mask, pred_ens)
    rnext._sync_if_cuda(dev)
    ay_ms = (time.perf_counter() - t0) * 1e3
    pred_c, n_clip_narrow = clip_physical(pred_corr, mask_narrow, dmax)
    recon = np.where(mask_narrow, pred_c, rec_fb)
    h0 = int((mask_narrow & ~(m1 & m0)).sum())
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


def run_forced_failure_and_equivariance_checks(model_a1, model_a0, dev) -> dict:
    y = np.linspace(0.0, 1000.0, 32 * 32).reshape(32, 32)
    m_all = np.ones((32, 32), bool)
    m_rows = np.zeros((32, 32), bool)
    m_rows[8:14] = True
    m_nonrow = np.zeros((32, 32), bool)
    m_nonrow[8:12, 5:15] = True
    y_nan = y.copy()
    y_nan[0, 0] = np.nan
    y_zero = np.full((32, 32), 42.0)

    var_ff = {}
    for tag, arr, msk in (
        ("a1a0w_obsres_all_masked", y, m_all),
        ("a1a0w_obsres_nan_observed", y_nan, m_rows),
        ("a1a0w_obsres_zero_variance", y_zero, m_rows),
        ("a1a0w_obsres_non_whole_row_mask", y, m_nonrow),
    ):
        try:
            routed_reconstruct_a1a0w_flip4_obsres(model_a1, model_a0, arr, msk, 65535.0, dev)
        except ValueError as exc:
            var_ff[tag] = f"raised ValueError: {exc}"
            continue
        raise AssertionError(f"Forced-failure check FAILED: {tag} did not raise ValueError")

    H, W = 200, 300
    yy = np.linspace(0.0, 1.0, H)[:, None]
    xx = np.linspace(0.0, 1.0, W)[None, :]
    gt = (12000.0 + 18000.0 * np.sin(5.0 * yy + 3.0 * xx) ** 2 + 9000.0 * xx * (1.0 - yy)).astype(np.float64)
    dmax = 65535.0
    m_narrow = np.zeros((H, W), dtype=bool)
    m_narrow[10:12, :] = True
    m_narrow[50:53, :] = True
    m_narrow[140:141, :] = True
    m_mixed = m_narrow.copy()
    m_mixed[90:96, :] = True

    gt_poison = gt.copy()
    gt_poison[m_mixed] = np.nan
    rc_clean = rnext.routed_reconstruct_flip4(model_a1, gt, m_mixed, dmax, dev)["recon"]
    rc_poison = rnext.routed_reconstruct_flip4(model_a1, gt_poison, m_mixed, dmax, dev)["recon"]
    dc = float(np.max(np.abs(rc_clean - rc_poison)))

    rv_clean = routed_reconstruct_a1a0w_flip4_obsres(model_a1, model_a0, gt, m_mixed, dmax, dev)["recon"]
    rv_poison = routed_reconstruct_a1a0w_flip4_obsres(model_a1, model_a0, gt_poison, m_mixed, dmax, dev)["recon"]
    dv = float(np.max(np.abs(rv_clean - rv_poison)))
    if dc != 0.0 or dv != 0.0:
        raise AssertionError(f"NaN-poisoning leak: ctrl={dc}, var={dv}")

    base_out = routed_reconstruct_a1a0w_flip4_obsres(model_a1, model_a0, gt, m_narrow, dmax, dev)["recon"]
    equiv = {}
    for ax in ((0,), (1,), (0, 1)):
        gt_f = np.flip(gt, axis=ax).copy()
        m_f = np.flip(m_narrow, axis=ax).copy()
        out_f = routed_reconstruct_a1a0w_flip4_obsres(model_a1, model_a0, gt_f, m_f, dmax, dev)["recon"]
        out_back = np.flip(out_f, axis=ax).copy()
        diff = float(np.max(np.abs(base_out - out_back)))
        equiv[f"flip_{ax}"] = diff
        if diff > EQUIV_TOL:
            raise AssertionError(f"D2 equivariance FAILED on axis {ax}: {diff} > {EQUIV_TOL}")

    return {
        "control_A1_flip4": rnext.run_flip4_forced_failure_checks(model_a1, dev),
        "variant_A1A0w_flip4_obsres": var_ff,
        "leak_and_equivariance": {
            "nan_poison_control_max_abs_diff": dc,
            "nan_poison_variant_max_abs_diff": dv,
            "d2_equivariance_200x300_max_abs_diff": equiv,
            "equiv_tol": EQUIV_TOL,
            "status": "PASS",
        },
        "status": "PASS",
    }


def verify_control_reproduction(ctrl_rows: list[dict], ref_next_csv: Path, dataset_tag: str) -> dict:
    with gzip.open(ref_next_csv, "rt", newline="", encoding="utf-8") as fh:
        ref_rows = [r for r in csv.DictReader(fh) if r["arm"] == CONTROL_ARM]
    ref_map = {(r["budget_tag"], r["sequence"], int(r["frame_index"])): r for r in ref_rows}
    if len(ctrl_rows) != len(ref_map):
        raise AssertionError(f"Control row count mismatch ({dataset_tag}): {len(ctrl_rows)} vs {len(ref_map)}")
    max_dp = max_df = max_ds = max_dm = 0.0
    for r in ctrl_rows:
        k = (r["budget_tag"], r["sequence"], int(r["frame_index"]))
        rr = ref_map[k]
        if int(r["lines_traversed"]) != int(rr["lines_traversed"]):
            raise AssertionError(f"lines_traversed mismatch at {dataset_tag}/{k}")
        if int(r["wide_rows"]) != int(rr["wide_rows"]) or int(r["narrow_rows"]) != int(rr["narrow_rows"]):
            raise AssertionError(f"wide/narrow mismatch at {dataset_tag}/{k}")
        max_dm = max(max_dm, abs(float(r["missing_fraction"]) - float(rr["missing_fraction"])))
        max_dp = max(max_dp, abs(float(r["PSNR"]) - float(rr["PSNR"])))
        max_df = max(max_df, abs(float(r["full_PSNR"]) - float(rr["full_PSNR"])))
        max_ds = max(max_ds, abs(float(r["SSIM"]) - float(rr["SSIM"])))
    if max_dm > 1e-12 or max_dp > REPRO_TOL or max_df > REPRO_TOL:
        raise AssertionError(f"Control repro FAILED ({dataset_tag}): dm={max_dm:.3e}, dp={max_dp:.3e}, df={max_df:.3e}")
    return {
        "n_frames_checked": len(ctrl_rows),
        "max_abs_dPSNR": max_dp,
        "max_abs_dfull_PSNR": max_df,
        "max_abs_dSSIM": max_ds,
        "max_abs_dmiss_frac": max_dm,
        "tol": REPRO_TOL,
        "status": "PASS",
    }


def verify_arm_mask_parity(rows: list[dict], dataset_tag: str) -> dict:
    ctrl = {(r["budget_tag"], r["sequence"], int(r["frame_index"])): r for r in rows if r["arm"] == CONTROL_ARM}
    var = {(r["budget_tag"], r["sequence"], int(r["frame_index"])): r for r in rows if r["arm"] == VARIANT_ARM}
    if len(ctrl) != len(var) or set(ctrl) != set(var):
        raise AssertionError(f"Control/variant key mismatch ({dataset_tag})")
    max_cov = 0.0
    for k, rc in ctrl.items():
        rv = var[k]
        for fld in ("lines_traversed", "wide_rows", "narrow_rows", "fold", "over_budget"):
            if int(rc[fld]) != int(rv[fld]):
                raise AssertionError(f"Parity mismatch {dataset_tag}/{k}/{fld}")
        if int(rc["over_budget"]) != 0 or int(rv["over_budget"]) != 0:
            raise AssertionError(f"Over-budget row {dataset_tag}/{k}")
        if abs(float(rc["missing_fraction"]) - float(rv["missing_fraction"])) > 1e-12:
            raise AssertionError(f"missing_fraction mismatch {dataset_tag}/{k}")
        for r in (rc, rv):
            cd = abs(float(r["missing_fraction"]) - float(r["mask_coverage"]))
            if cd > COV_TOL:
                raise AssertionError(f"Coverage diff {cd} > {COV_TOL}")
            max_cov = max(max_cov, cd)
    return {"n_paired_frames": len(ctrl), "max_abs_cov_diff": max_cov, "cov_tol": COV_TOL, "status": "PASS"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--starter-kit", required=True)
    ap.add_argument("--split-manifest", required=True)
    ap.add_argument("--loso-summary", required=True)
    ap.add_argument("--ref-next-primary-csv", required=True)
    ap.add_argument("--ref-next-stale-csv", required=True)
    ap.add_argument("--ref-next-meta", required=True)
    ap.add_argument("--ref-a1-meta", required=True)
    ap.add_argument("--weights-dir-a1", required=True)
    ap.add_argument("--weights-dir-a0", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tmp-dir", required=True)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    t_start = time.time()
    base._cpu_init()
    workers = int(args.workers)
    if workers < 1 or workers > 12:
        raise ValueError(f"--workers must be in [1, 12], got {workers}")

    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    dev = torch.device("cuda")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(args.tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir).resolve()
    eval_py = (Path(args.starter_kit) / "evaluate.py").resolve()

    scar_mod, _ = hg.load_organizer(args.starter_kit)
    sp_path = Path(args.split_manifest)
    if sha256_file(sp_path) != EXPECTED_SPLIT_SHA256:
        raise RuntimeError("split manifest SHA-256 mismatch")
    split = json.loads(sp_path.read_text(encoding="utf-8"))
    seq_fold = {k: int(v) for k, v in split["sequence_fold"].items()}
    loso_sel = json.loads(Path(args.loso_summary).read_text(encoding="utf-8"))["loso_selection"]
    ref_next_meta = json.loads(Path(args.ref_next_meta).read_text(encoding="utf-8"))
    ref_a1_meta = json.loads(Path(args.ref_a1_meta).read_text(encoding="utf-8"))

    w_a1 = Path(args.weights_dir_a1)
    w_a0 = Path(args.weights_dir_a0)
    ckpt_a1 = rnext.verify_a1_checkpoints(w_a1, split, {"checkpoints": {"A1": ref_next_meta["checkpoints"]["A1"]}})
    ckpt_a0 = verify_a0_checkpoints(w_a0, split, ref_a1_meta)
    print("[0] Verified frozen A1 + A0 checkpoints (6 folds) PASS", flush=True)

    models_a1 = {k: load_model("paper", k, w_a1, dev) for k in (0, 1, 2)}
    models_a0 = {k: load_model("paper", k, w_a0, dev) for k in (0, 1, 2)}

    ff = run_forced_failure_and_equivariance_checks(models_a1[0], models_a0[0], dev)
    (out_dir / "routed_next6_forced_failure.json").write_text(json.dumps(ff, indent=2) + "\n", encoding="utf-8")
    print(f"[0] Forced-failure (4+4), NaN-poison (0.0), D2 equivariance ({ff['leak_and_equivariance']['d2_equivariance_200x300_max_abs_diff']}) PASS", flush=True)

    for shape in ((200, 300), (256, 256)):
        y_w = np.linspace(0.0, 65535.0, shape[0] * shape[1]).reshape(shape)
        m_w = np.zeros(shape, bool); m_w[1::2] = True
        for _ in range(3):
            ayar_reconstruct(models_a1[0], np.where(m_w, 0.0, y_w), m_w, 65535.0, dev)
            ayar_reconstruct(models_a0[0], np.where(m_w, 0.0, y_w), m_w, 65535.0, dev)
        torch.cuda.synchronize()

    prim_data = rpl.load_sequences(data_dir, scar_mod, base.PRIMARY_SEQS)
    stale_data = rpl.load_sequences(data_dir, scar_mod, base.STALE_SEQS)
    eval_stdouts: dict[str, str] = {}

    def _run_suite(dataset_tag: str, seqs: list[str], seq_data: dict) -> list[dict]:
        suite_rows: list[dict] = []
        for btag, B, _ in base.BUDGETS:
            tag = f"raster_{btag}"
            print(f"\n=== [{dataset_tag}] {tag} (B={B}) ===", flush=True)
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
                    mask_wide, _, _, _ = routed.split_row_runs(o.record.mask, MAX_RUN)
                    if mask_wide.any():
                        bih_jobs.append(((s, t), frames[t], o.record.mask, mask_wide, dmax_list[t]))

            bih_res = {}
            if bih_jobs:
                t_b = time.time()
                with ProcessPoolExecutor(max_workers=workers, initializer=base._cpu_init) as ex:
                    for key, rec_fb, n_clip_w, dt_ms in ex.map(routed._bih_wide_worker, bih_jobs, chunksize=4):
                        bih_res[key] = (rec_fb, n_clip_w, dt_ms)
                print(f"    Stage-1 biharmonic ({len(bih_jobs)} frames with L>{MAX_RUN}) done in {time.time() - t_b:.1f}s", flush=True)
            else:
                print(f"    Stage-1 biharmonic skipped (0 frames with L>{MAX_RUN})", flush=True)

            arm_frames = {CONTROL_ARM: {}, VARIANT_ARM: {}}
            extra_diag = {CONTROL_ARM: {}, VARIANT_ARM: {}}
            for s in seqs:
                frames = seq_data[s]["frames"]
                pvs_outs, dmax_list = pvs_by_seq[s]
                fold = seq_fold[s]
                mdl_a1 = models_a1[fold]
                mdl_a0 = models_a0[fold]
                arm_frames[CONTROL_ARM][s] = []
                arm_frames[VARIANT_ARM][s] = []

                for t, o in enumerate(pvs_outs):
                    rec = o.record
                    pre = bih_res.get((s, t))
                    bih_r = pre[0] if pre is not None else None
                    bih_c = pre[1] if pre is not None else 0
                    bih_m = pre[2] if pre is not None else 0.0

                    res_ctrl = rnext.routed_reconstruct_flip4(
                        mdl_a1, frames[t], rec.mask, dmax_list[t], dev,
                        bih_rec_precomp=bih_r, bih_clip_precomp=bih_c, bih_ms_precomp=bih_m,
                    )
                    res_var = routed_reconstruct_a1a0w_flip4_obsres(
                        mdl_a1, mdl_a0, frames[t], rec.mask, dmax_list[t], dev,
                        bih_rec_precomp=bih_r, bih_clip_precomp=bih_c, bih_ms_precomp=bih_m,
                    )

                    mask_cov = float(rec.mask.mean())
                    for arm_id, res, flabel in (
                        (CONTROL_ARM, res_ctrl, f"ayar_paper_a1_flip4_routed_bih_maxrun{MAX_RUN}"),
                        (VARIANT_ARM, res_var, f"ayar_paper_a1a0w_flip4_obsres_routed_bih_maxrun{MAX_RUN}"),
                    ):
                        arm_frames[arm_id][s].append({
                            "mask": rec.mask,
                            "recon": res["recon"],
                            "fold": fold,
                            "row_choice": "pvs_shipped",
                            "filler": flabel,
                            "lines_traversed": rec.lines_traversed,
                            "time_total": rec.time_total,
                            "time_budget": rec.time_budget,
                            "n_audit_rows": int(rec.audit[:, 0].sum()),
                            "n_clipped_px": res["n_clipped_px"],
                            "hole_mask0_px": res["hole_mask0_px"],
                            "fill_ms": res["fill_ms"],
                            "plan_ms": float(o.diag.get("plan_s", 0.0)) * 1e3,
                        })
                        extra_diag[arm_id][(s, t)] = {
                            "mask_coverage": mask_cov,
                            "wide_rows": res["wide_rows"],
                            "narrow_rows": res["narrow_rows"],
                            "wide_frac": res["wide_frac"],
                            "narrow_frac": res["narrow_frac"],
                            "stage1_bih_ms": res["stage1_bih_ms"],
                            "stage2_ayar_ms": res["stage2_ayar_ms"],
                        }

            for arm_id in (CONTROL_ARM, VARIANT_ARM):
                cdir = tmp_dir / f"routed_next6_{dataset_tag}_{btag}_{arm_id}"
                rows, out_all, _ = base.score_arm_cli(
                    scar_mod, eval_py, cdir, seq_data, arm_frames[arm_id],
                    dataset_tag, btag, B, arm_id, compute_nr0=False,
                )
                max_cov_arm = 0.0
                for r in rows:
                    diag = extra_diag[arm_id][(r["sequence"], int(r["frame_index"]))]
                    r.update(diag)
                    cd = abs(float(r["missing_fraction"]) - float(r["mask_coverage"]))
                    if cd > COV_TOL:
                        raise AssertionError(f"Coverage diff {cd} > {COV_TOL}")
                    max_cov_arm = max(max_cov_arm, cd)
                eval_stdouts[f"{dataset_tag}_{btag}_{arm_id}_all"] = out_all
                suite_rows.extend(rows)

                by_s = {}
                for r in rows:
                    by_s.setdefault(r["sequence"], []).append(r)
                m_psnr = float(np.mean([np.mean([x["PSNR"] for x in v]) for v in by_s.values()]))
                m_fpsnr = float(np.mean([np.mean([x["full_PSNR"] for x in v]) for v in by_s.values()]))
                m_ssim = float(np.mean([np.mean([x["SSIM"] for x in v]) for v in by_s.values()]))
                med_ms = float(np.median([x["fill_ms"] for x in rows]))
                print(
                    f"    {arm_id}: mean_seq PSNR={m_psnr:.3f} full_PSNR={m_fpsnr:.3f} "
                    f"SSIM={m_ssim:.4f} fill_med_ms={med_ms:.2f} max_cov_diff={max_cov_arm:.2e} "
                    f"hole0={sum(int(x['hole_mask0_px']) for x in rows)}",
                    flush=True,
                )
        return suite_rows

    prim_rows = _run_suite("primary", base.PRIMARY_SEQS, prim_data)
    stale_rows = _run_suite("stale", base.STALE_SEQS, stale_data)

    ctrl_prim = [r for r in prim_rows if r["arm"] == CONTROL_ARM]
    ctrl_stale = [r for r in stale_rows if r["arm"] == CONTROL_ARM]
    repro_prim = verify_control_reproduction(ctrl_prim, Path(args.ref_next_primary_csv), "primary")
    repro_stale = verify_control_reproduction(ctrl_stale, Path(args.ref_next_stale_csv), "stale")
    print(f"\n[CONTROL REPRO PASS] primary={repro_prim}", flush=True)
    print(f"[CONTROL REPRO PASS] stale={repro_stale}", flush=True)

    parity_prim = verify_arm_mask_parity(prim_rows, "primary")
    parity_stale = verify_arm_mask_parity(stale_rows, "stale")
    print(f"[MASK & COV PARITY PASS] primary={parity_prim}", flush=True)
    print(f"[MASK & COV PARITY PASS] stale={parity_stale}", flush=True)

    base.write_csv_gz(out_dir / "routed_next6_primary_per_frame.csv.gz", prim_rows)
    base.write_csv_gz(out_dir / "routed_next6_stale_per_frame.csv.gz", stale_rows)
    (out_dir / "routed_next6_evaluate_stdout.txt").write_text(
        "\n\n".join(f"=== {k} ===\n{v.strip()}" for k, v in eval_stdouts.items()) + "\n",
        encoding="utf-8",
    )

    meta = {
        "study": "side_102_next6_routed_a1a0w_flip4_obsres",
        "control_arm": CONTROL_ARM,
        "variant_arm": VARIANT_ARM,
        "combined_rule": f"(2/3 * A1_flip4 + 1/3 * A0_flip4) + {GAMMA} * linear_2d(gaussian_filter1d(obs*(y_in - pred_ens), sigma={SIGMA_X}, axis=1, mode='reflect'), true_mask)",
        "max_run_threshold": MAX_RUN,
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
        "control_reproduction_primary": repro_prim,
        "control_reproduction_stale": repro_stale,
        "arm_mask_and_cov_parity_primary": parity_prim,
        "arm_mask_and_cov_parity_stale": parity_stale,
        "forced_failure": ff,
        "checkpoints": {"A1": ckpt_a1, "A0": ckpt_a0},
        "elapsed_s": round(time.time() - t_start, 2),
    }
    (out_dir / "routed_next6_run_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"DONE in {meta['elapsed_s']}s | peak GPU={meta['gpu_peak_allocated_mb']} MB", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
