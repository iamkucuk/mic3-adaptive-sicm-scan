#!/usr/bin/env python3
"""
run_routed_a1.py - Pre-registered inference-only side study (PREREG_ROUTED_A1.md):
Track 1.2 routed headline (`pvs_rows__ayar_paper_routed_bih`) vs identical routed pipeline
using fold-matched flip-trained author-network weights from side study A1
(`side-102-aug-flips` @ `cc7c5ac`, arm `pvs_rows__ayar_paper_a1_routed_bih`).

Both control (A0) and variant (A1) execute through the exact same routed reconstruction code path
(`run_routed_pvs_ayar.routed_reconstruct_single`, `MAX_RUN = 3`, Stage-1 `biharmonic_2d` fallback,
Stage-2 Partial-CNN on `L <= 3`, unmodified `scar.py` and `evaluate.py --manifest`).

Fail-loud gates:
  1. K=3 split manifest SHA-256 + zero-leakage & exact fold-matching check across all 6 checkpoints.
  2. Pinned `state_dict_sha256` check for A0 (vs committed `routed_run_meta.json`) and A1 (vs `cc7c5ac`).
  3. Forced-failure checks (`all_masked`, `nan_observed`, `zero_variance`, `non_whole_row_mask`) on both A0 and A1.
  4. Per-row coverage check: `abs(missing_fraction - mask_coverage) <= 1e-4` on every scored row.
  5. Control reproduction gate: rerun control matches committed `routed_primary_per_frame.csv.gz` and
     `routed_stale_per_frame.csv.gz` within `max |diff| <= 1e-5` on `PSNR` and `full_PSNR`.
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
import run_routed_pvs_ayar as routed  # noqa: E402
from eval_ayar_faithful import (  # noqa: E402
    EXPECTED_SPLIT_SHA256,
    ayar_reconstruct,
    load_model,
    sha256_file,
)
from models_102b import state_dict_sha256  # noqa: E402

CONTROL_ARM = "pvs_rows__ayar_paper_routed_bih"
VARIANT_ARM = "pvs_rows__ayar_paper_a1_routed_bih"
MAX_RUN = routed.MAX_RUN
COV_TOL = 1e-4
REPRO_TOL = 1e-5

# Pinned A1 checkpoint state_dict SHA-256 hashes from branch `side-102-aug-flips` @ `cc7c5ac`
# (`spikes/1.2-epfl-inpainting/side_102b/aug_flips/results/eval_checks_aug_flips.json`).
EXPECTED_A1_STATE_DICT_SHA256 = {
    0: "69d67e71a2da1d9ff7664701f2100ba21687989c1a3228f95e0edf187806afd9",
    1: "c126f5c530d7020f0459140ecd4a0771bd3a59514aae364c382cbbe4ad89548b",
    2: "1e477cfd756c3b20a03ef2a33a513812c4ef775a4bb0ec5824cf22bbc32b0941",
}


def verify_checkpoints(
    weights_dir_a0: Path,
    weights_dir_a1: Path,
    split: dict,
    ref_routed_meta: dict,
) -> dict:
    """Verify zero leakage, fold parity, equal step counts, and pinned hashes for all 6 checkpoints."""
    info = {"A0": {}, "A1": {}}
    for k in (0, 1, 2):
        fobj = next(x for x in split["folds"] if int(x["fold"]) == k)
        expected_test = sorted(fobj["test_sequences"])

        p0 = weights_dir_a0 / f"ayar_faithful_paper_fold_{k}.pt"
        p1 = weights_dir_a1 / f"ayar_faithful_paper_fold_{k}.pt"
        if not p0.is_file():
            raise FileNotFoundError(f"Missing A0 checkpoint: fold {k}")
        if not p1.is_file():
            raise FileNotFoundError(f"Missing A1 checkpoint: fold {k}")

        b0 = torch.load(p0, map_location="cpu", weights_only=True)
        b1 = torch.load(p1, map_location="cpu", weights_only=True)
        m0 = b0["meta"]
        m1 = b1["meta"]

        for label, mt in (("A0", m0), ("A1", m1)):
            if set(mt["fit_sequences"]) & set(expected_test) or set(mt["val_sequences"]) & set(expected_test):
                raise RuntimeError(f"Train/val leakage into test fold {k} for {label}")
            if sorted(mt["test_sequences"]) != expected_test:
                raise RuntimeError(f"Test sequence mismatch in fold {k} for {label}")

        # Exact fold-match parity between A0 and A1
        if sorted(m0["fit_sequences"]) != sorted(m1["fit_sequences"]):
            raise RuntimeError(f"fit_sequences mismatch between A0 and A1 on fold {k}")
        if sorted(m0["val_sequences"]) != sorted(m1["val_sequences"]):
            raise RuntimeError(f"val_sequences mismatch between A0 and A1 on fold {k}")
        if int(m0["steps_completed"]) != int(m1["steps_completed"]):
            raise RuntimeError(f"steps_completed mismatch between A0 and A1 on fold {k}")
        if m0["init_hash"] != m1["init_hash"]:
            raise RuntimeError(f"init_hash mismatch between A0 and A1 on fold {k}")
        if m0.get("aug") not in (None, "none"):
            raise RuntimeError(f"Unexpected A0 aug={m0.get('aug')} on fold {k}")
        if m1.get("aug") != "flips":
            raise RuntimeError(f"Expected A1 aug='flips', got {m1.get('aug')!r} on fold {k}")

        sd0 = state_dict_sha256(b0["state_dict"])
        sd1 = state_dict_sha256(b1["state_dict"])
        exp0 = ref_routed_meta["checkpoints"][f"paper_fold_{k}"]["state_dict_sha256"]
        exp1 = EXPECTED_A1_STATE_DICT_SHA256[k]
        if sd0 != exp0:
            raise RuntimeError(f"A0 state_dict_sha256 mismatch fold {k}: got {sd0}, expected {exp0}")
        if sd1 != exp1:
            raise RuntimeError(f"A1 state_dict_sha256 mismatch fold {k}: got {sd1}, expected {exp1}")
        if sd0 == sd1:
            raise RuntimeError(f"A0 and A1 state_dict_sha256 are identical on fold {k}")

        info["A0"][f"paper_fold_{k}"] = {
            "file_sha256": sha256_file(p0),
            "state_dict_sha256": sd0,
            "init_hash": m0["init_hash"],
            "aug": m0.get("aug") or "none",
            "steps_completed": int(m0["steps_completed"]),
            "test_sequences": expected_test,
        }
        info["A1"][f"paper_fold_{k}"] = {
            "file_sha256": sha256_file(p1),
            "state_dict_sha256": sd1,
            "init_hash": m1["init_hash"],
            "aug": m1["aug"],
            "steps_completed": int(m1["steps_completed"]),
            "test_sequences": expected_test,
        }
    return info


def verify_control_reproduction(
    ctrl_rows: list[dict],
    ref_routed_csv: Path,
    dataset_tag: str,
) -> dict:
    """Assert per-frame reproduction of rerun control against committed routed CSV."""
    with gzip.open(ref_routed_csv, "rt", newline="", encoding="utf-8") as fh:
        ref_rows = list(csv.DictReader(fh))
    ref_map = {(r["budget_tag"], r["sequence"], int(r["frame_index"])): r for r in ref_rows}
    if len(ctrl_rows) != len(ref_map):
        raise AssertionError(f"Control row count mismatch ({dataset_tag}): {len(ctrl_rows)} vs {len(ref_map)}")

    max_dp = 0.0
    max_df = 0.0
    max_ds = 0.0
    max_dfs = 0.0
    max_dm = 0.0
    worst_p = None
    worst_f = None

    for r in ctrl_rows:
        if r["arm"] != CONTROL_ARM:
            raise AssertionError(f"Unexpected arm in control reproduction check: {r['arm']}")
        k = (r["budget_tag"], r["sequence"], int(r["frame_index"]))
        if k not in ref_map:
            raise AssertionError(f"Missing reference control key {dataset_tag}/{k}")
        rr = ref_map[k]
        if int(r["lines_traversed"]) != int(rr["lines_traversed"]):
            raise AssertionError(f"lines_traversed mismatch at {dataset_tag}/{k}")
        if int(r["wide_rows"]) != int(rr["wide_rows"]) or int(r["narrow_rows"]) != int(rr["narrow_rows"]):
            raise AssertionError(f"wide/narrow row count mismatch at {dataset_tag}/{k}")
        dm = abs(float(r["missing_fraction"]) - float(rr["missing_fraction"]))
        if dm > max_dm:
            max_dm = dm
        dp = abs(float(r["PSNR"]) - float(rr["PSNR"]))
        if dp >= max_dp:
            max_dp = dp
            worst_p = f"{k[0]}/{k[1]}/f{k[2]:03d}"
        df = abs(float(r["full_PSNR"]) - float(rr["full_PSNR"]))
        if df >= max_df:
            max_df = df
            worst_f = f"{k[0]}/{k[1]}/f{k[2]:03d}"
        max_ds = max(max_ds, abs(float(r["SSIM"]) - float(rr["SSIM"])))
        max_dfs = max(max_dfs, abs(float(r["full_SSIM"]) - float(rr["full_SSIM"])))

    if max_dm > 1e-12:
        raise AssertionError(f"Control reproduction FAILED ({dataset_tag}): max_abs_dmiss_frac={max_dm:.3e}")
    if max_dp > REPRO_TOL or max_df > REPRO_TOL:
        raise AssertionError(
            f"Control reproduction FAILED ({dataset_tag}): "
            f"max_abs_dPSNR={max_dp:.3e} ({worst_p}), max_abs_dfull_PSNR={max_df:.3e} ({worst_f})"
        )
    return {
        "n_frames_checked": len(ctrl_rows),
        "max_abs_dPSNR": max_dp,
        "worst_dPSNR_frame": worst_p,
        "max_abs_dfull_PSNR": max_df,
        "worst_dfull_PSNR_frame": worst_f,
        "max_abs_dSSIM": max_ds,
        "max_abs_dfull_SSIM": max_dfs,
        "max_abs_dmiss_frac": max_dm,
        "tol": REPRO_TOL,
        "status": "PASS",
    }


def verify_arm_mask_parity(rows: list[dict], dataset_tag: str) -> dict:
    """Assert control and variant were scored on identical masks, folds, and budgets."""
    ctrl = {(r["budget_tag"], r["sequence"], int(r["frame_index"])): r for r in rows if r["arm"] == CONTROL_ARM}
    var = {(r["budget_tag"], r["sequence"], int(r["frame_index"])): r for r in rows if r["arm"] == VARIANT_ARM}
    if len(ctrl) != len(var) or set(ctrl.keys()) != set(var.keys()):
        raise AssertionError(f"Control/variant key mismatch ({dataset_tag}): {len(ctrl)} vs {len(var)}")

    max_cov_diff = 0.0
    for k, rc in ctrl.items():
        rv = var[k]
        for fld in ("lines_traversed", "wide_rows", "narrow_rows", "fold", "over_budget"):
            if int(rc[fld]) != int(rv[fld]):
                raise AssertionError(f"Parity mismatch ({dataset_tag}/{k}) on {fld}: {rc[fld]} vs {rv[fld]}")
        if int(rc["over_budget"]) != 0 or int(rv["over_budget"]) != 0:
            raise AssertionError(f"Over-budget row detected ({dataset_tag}/{k})")
        if abs(float(rc["missing_fraction"]) - float(rv["missing_fraction"])) > 1e-12:
            raise AssertionError(f"missing_fraction mismatch control vs variant at {dataset_tag}/{k}")
        if abs(float(rc["mask_coverage"]) - float(rv["mask_coverage"])) > 1e-12:
            raise AssertionError(f"mask_coverage mismatch control vs variant at {dataset_tag}/{k}")
        for r in (rc, rv):
            cd = abs(float(r["missing_fraction"]) - float(r["mask_coverage"]))
            if cd > COV_TOL:
                raise AssertionError(
                    f"Coverage mismatch ({dataset_tag}/{k}/{r['arm']}): "
                    f"missing_fraction={r['missing_fraction']} vs mask_coverage={r['mask_coverage']}"
                )
            max_cov_diff = max(max_cov_diff, cd)

    return {
        "n_paired_frames": len(ctrl),
        "max_abs_cov_diff": max_cov_diff,
        "cov_tol": COV_TOL,
        "status": "PASS",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--starter-kit", required=True)
    ap.add_argument("--split-manifest", required=True)
    ap.add_argument("--loso-summary", required=True)
    ap.add_argument("--ref-routed-primary-csv", required=True)
    ap.add_argument("--ref-routed-stale-csv", required=True)
    ap.add_argument("--ref-routed-meta", required=True)
    ap.add_argument("--weights-dir-a0", required=True)
    ap.add_argument("--weights-dir-a1", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tmp-dir", required=True)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    t_start = time.time()
    base._cpu_init()
    workers = int(args.workers)
    if workers < 1 or workers > 6:
        raise ValueError(f"--workers must be in [1, 6] (remote host thread cap), got {workers}")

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
    eval_py = (Path(args.starter_kit) / "evaluate.py").resolve()

    scar_mod, _ = hg.load_organizer(args.starter_kit)
    sp_path = Path(args.split_manifest)
    if sha256_file(sp_path) != EXPECTED_SPLIT_SHA256:
        raise RuntimeError("split manifest SHA-256 mismatch")
    split = json.loads(sp_path.read_text(encoding="utf-8"))
    seq_fold = {k: int(v) for k, v in split["sequence_fold"].items()}
    loso_sel = json.loads(Path(args.loso_summary).read_text(encoding="utf-8"))["loso_selection"]
    ref_routed_meta = json.loads(Path(args.ref_routed_meta).read_text(encoding="utf-8"))

    w_a0 = Path(args.weights_dir_a0)
    w_a1 = Path(args.weights_dir_a1)
    ckpt_info = verify_checkpoints(w_a0, w_a1, split, ref_routed_meta)
    print("[0] Checkpoint hash, fold-match, equal-step, and zero-leakage checks PASS (3 A0 + 3 A1 folds)", flush=True)

    models_a0 = {k: load_model("paper", k, w_a0, dev) for k in (0, 1, 2)}
    models_a1 = {k: load_model("paper", k, w_a1, dev) for k in (0, 1, 2)}

    ff = {
        "control_A0": routed.run_routed_forced_failure_checks(models_a0[0], dev),
        "variant_A1": routed.run_routed_forced_failure_checks(models_a1[0], dev),
    }
    (out_dir / "routed_a1_forced_failure.json").write_text(json.dumps(ff, indent=2) + "\n", encoding="utf-8")
    print(f"[0] Forced-failure checks PASS (control={len(ff['control_A0'])}, variant={len(ff['variant_A1'])})", flush=True)

    # Warm up GPU kernels identically before timing
    for mdl_warm in (models_a0[0], models_a1[0]):
        for shape in ((200, 300), (256, 256)):
            y_w = np.linspace(0.0, 65535.0, shape[0] * shape[1]).reshape(shape)
            m_w = np.zeros(shape, bool)
            m_w[1::2] = True
            for _ in range(3):
                ayar_reconstruct(mdl_warm, np.where(m_w, 0.0, y_w), m_w, 65535.0, dev)
            torch.cuda.synchronize()

    prim_data = rpl.load_sequences(data_dir, scar_mod, base.PRIMARY_SEQS)
    stale_data = rpl.load_sequences(data_dir, scar_mod, base.STALE_SEQS)
    eval_stdouts: dict[str, str] = {}

    arms_spec = [
        (CONTROL_ARM, models_a0, f"ayar_paper_routed_bih_maxrun{MAX_RUN}"),
        (VARIANT_ARM, models_a1, f"ayar_paper_a1_routed_bih_maxrun{MAX_RUN}"),
    ]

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

            for arm_id, models_by_fold, filler_label in arms_spec:
                arm_frames = {}
                extra_diag = {}
                for s in seqs:
                    frames = seq_data[s]["frames"]
                    pvs_outs, dmax_list = pvs_by_seq[s]
                    fold = seq_fold[s]
                    mdl = models_by_fold[fold]
                    arm_frames[s] = []
                    for t, o in enumerate(pvs_outs):
                        rec = o.record
                        pre = bih_res.get((s, t))
                        res = routed.routed_reconstruct_single(
                            mdl,
                            frames[t],
                            rec.mask,
                            dmax_list[t],
                            dev,
                            bih_rec_precomp=pre[0] if pre is not None else None,
                            bih_clip_precomp=pre[1] if pre is not None else 0,
                            bih_ms_precomp=pre[2] if pre is not None else 0.0,
                        )
                        mask_cov = float(rec.mask.mean())
                        arm_frames[s].append({
                            "mask": rec.mask,
                            "recon": res["recon"],
                            "fold": fold,
                            "row_choice": "pvs_shipped",
                            "filler": filler_label,
                            "lines_traversed": rec.lines_traversed,
                            "time_total": rec.time_total,
                            "time_budget": rec.time_budget,
                            "n_audit_rows": int(rec.audit[:, 0].sum()),
                            "n_clipped_px": res["n_clipped_px"],
                            "hole_mask0_px": res["hole_mask0_px"],
                            "fill_ms": res["fill_ms"],
                            "plan_ms": float(o.diag.get("plan_s", 0.0)) * 1e3,
                        })
                        extra_diag[(s, t)] = {
                            "mask_coverage": mask_cov,
                            "wide_rows": res["wide_rows"],
                            "narrow_rows": res["narrow_rows"],
                            "wide_frac": res["wide_frac"],
                            "narrow_frac": res["narrow_frac"],
                            "stage1_bih_ms": res["stage1_bih_ms"],
                            "stage2_ayar_ms": res["stage2_ayar_ms"],
                        }

                cdir = tmp_dir / f"routed_a1_{dataset_tag}_{btag}_{arm_id}"
                rows, out_all, _ = base.score_arm_cli(
                    scar_mod,
                    eval_py,
                    cdir,
                    seq_data,
                    arm_frames,
                    dataset_tag,
                    btag,
                    B,
                    arm_id,
                    compute_nr0=False,
                )
                max_cov_arm = 0.0
                for r in rows:
                    diag = extra_diag[(r["sequence"], int(r["frame_index"]))]
                    r.update(diag)
                    cov_diff = abs(float(r["missing_fraction"]) - float(r["mask_coverage"]))
                    if cov_diff > COV_TOL:
                        raise AssertionError(
                            f"Coverage assertion FAILED at {dataset_tag}/{btag}/{arm_id}/"
                            f"{r['sequence']}/f{r['frame_index']}: missing_fraction={r['missing_fraction']} "
                            f"vs mask_coverage={r['mask_coverage']}"
                        )
                    max_cov_arm = max(max_cov_arm, cov_diff)

                eval_stdouts[f"{dataset_tag}_{btag}_{arm_id}_all"] = out_all
                suite_rows.extend(rows)

                by_s = {}
                for r in rows:
                    by_s.setdefault(r["sequence"], []).append(r)
                m_psnr = float(np.mean([np.mean([x["PSNR"] for x in v]) for v in by_s.values()]))
                m_fpsnr = float(np.mean([np.mean([x["full_PSNR"] for x in v]) for v in by_s.values()]))
                m_ssim = float(np.mean([np.mean([x["SSIM"] for x in v]) for v in by_s.values()]))
                print(
                    f"    {arm_id}: mean_seq PSNR={m_psnr:.3f} full_PSNR={m_fpsnr:.3f} "
                    f"SSIM={m_ssim:.4f} max_cov_diff={max_cov_arm:.2e} "
                    f"hole0={sum(int(x['hole_mask0_px']) for x in rows)}",
                    flush=True,
                )
        return suite_rows

    prim_rows = _run_suite("primary", base.PRIMARY_SEQS, prim_data)
    stale_rows = _run_suite("stale", base.STALE_SEQS, stale_data)

    # Hard-stop gate 1: control reproduces committed routed headline per frame
    ctrl_prim = [r for r in prim_rows if r["arm"] == CONTROL_ARM]
    ctrl_stale = [r for r in stale_rows if r["arm"] == CONTROL_ARM]
    repro_prim = verify_control_reproduction(ctrl_prim, Path(args.ref_routed_primary_csv), "primary")
    repro_stale = verify_control_reproduction(ctrl_stale, Path(args.ref_routed_stale_csv), "stale")
    print(f"\n[CONTROL REPRO PASS] primary={repro_prim}", flush=True)
    print(f"[CONTROL REPRO PASS] stale={repro_stale}", flush=True)

    # Hard-stop gate 2: control vs variant equal-mask & coverage parity
    parity_prim = verify_arm_mask_parity(prim_rows, "primary")
    parity_stale = verify_arm_mask_parity(stale_rows, "stale")
    print(f"[MASK & COV PARITY PASS] primary={parity_prim}", flush=True)
    print(f"[MASK & COV PARITY PASS] stale={parity_stale}", flush=True)

    base.write_csv_gz(out_dir / "routed_a1_primary_per_frame.csv.gz", prim_rows)
    base.write_csv_gz(out_dir / "routed_a1_stale_per_frame.csv.gz", stale_rows)
    (out_dir / "routed_a1_evaluate_stdout.txt").write_text(
        "\n\n".join(f"=== {k} ===\n{v.strip()}" for k, v in eval_stdouts.items()) + "\n",
        encoding="utf-8",
    )

    meta = {
        "study": "side_102_routed_a1",
        "control_arm": CONTROL_ARM,
        "variant_arm": VARIANT_ARM,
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
        "checkpoints": ckpt_info,
        "elapsed_s": round(time.time() - t_start, 2),
    }
    (out_dir / "routed_a1_run_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"DONE in {meta['elapsed_s']}s | peak GPU={meta['gpu_peak_allocated_mb']} MB", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
