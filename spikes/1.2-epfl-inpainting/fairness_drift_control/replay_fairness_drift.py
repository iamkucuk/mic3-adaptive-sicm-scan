#!/usr/bin/env python3
"""Pure-stdlib replay of the equal-footing drift control (Challenge 1.2). Protocol: PREREG.md.

No numpy, no network; Python >= 3.8. Steps:
  1. SHA-256 of SHA256SUMS (pinned below), of every raw per-frame CSV it lists, of PREREG.md and
     run_drift_control.py (pinned below), and of every raw input file (optional summary JSONs are
     verified when present; replay rebuilds all aggregates from raw CSVs alone when absent).
  2. Per-frame structure: 3 sequences x 15 frames x 5 shifts per budget, budget N_hops = round(keep*H*W),
     PSNR == 10*log10(range^2/MSE) for every arm, dx=0 drifted Mode 1 == static Mode 1,
     registration sample accounting (n_used == N_hops - dropped Pass-1 samples).
  3. Reproduction gate against the committed predict_to_omit per-frame CSVs: static Mode 1, naive
     Mode 2 (dx 0, 2, 4, 8), uniform_2d_grid, and the copied 1D hybrid values.
  4. Recomputes every aggregate (mean, median, pooled-MSE PSNR, mean MSE), win count, registration
     hit count and the pre-registered reading strictly from the raw CSVs, and compares with
     drift_control_summary.json whenever present (failing loud on any mismatch).
Exit 0 when everything matches, exit 1 on any hash, structure or number mismatch.

Run: env -i PATH=/usr/bin:/bin /usr/bin/python3 -O replay_fairness_drift.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPIKE = HERE.parent
ART = HERE / "artifacts"
# Anchors: a consistent edit of an artifact plus its SHA256SUMS line still fails here.
SHA256SUMS_SHA256 = "03d05207c39453331689a74a14d29d3a466327ee724ef7aa24d887026459ef8c"
PINNED = {
    "PREREG.md": "88a5b1685bcfb01b59f5ffb9603bdab7be900999d1dcf940de9633770b1aeb50",
    "run_drift_control.py": "e03a24f5154804c7944d3ad496a28e601e0d37c9af9d2d63d59c73be28932d0a",
}
PINNED_RAW_INPUTS = {
    "artifacts/replay_adaptive_pack.npz": "c5930d119ac6169d5c972efd15c26322f9cbc0734c0a2b606338bb44e69d6145",
    "predict_to_omit/artifacts/heldout_frames_keep50.csv": "06927c449ae5c10b8279ab8db8bc1acc2fcde361ae4548845b254a7c5bc65ece",
    "predict_to_omit/artifacts/heldout_frames_keep25.csv": "c995dbb319a83890217c0c62138c9c34f9a3d9a30c32cbf0f793b85afcf468f6",
    "predict_to_omit/artifacts/heldout_drift_keep50.csv": "eea5453de2b11585f0a6caca7298df3dd2aa12b4d2a65b8e1cb264659e70330c",
    "predict_to_omit/artifacts/heldout_drift_keep25.csv": "d6f9fd1904acdfe0f2601277c9dc68e7c7f830062d406fbd03c02d1ee21e5d08",
}
PINNED_OPTIONAL_INPUTS = {
    "predict_to_omit/artifacts/val_killtest_summary.json": "c2470eeee5b040e39f8471103b65d017db21ba5a8fb2afa277c0f32d0183cec3",
}
ARMS = [
    "naive_m2",
    "registered_m2",
    "static_m1",
    "drifted_m1",
    "drifted_m1_shearref",
    "uniform_2d_grid",
    "hyb1d_pc",
    "hyb1d_fp",
]
WIN_PAIRS = {
    "W1": ["registered_m2", "drifted_m1"],
    "W2": ["naive_m2", "static_m1"],
    "W3": ["registered_m2", "naive_m2"],
    "W4": ["drifted_m1", "static_m1"],
    "W5": ["registered_m2", "uniform_2d_grid"],
    "W6": ["registered_m2", "hyb1d_pc"],
    "W7": ["drifted_m1", "uniform_2d_grid"],
    "W8": ["drifted_m1", "hyb1d_pc"],
}
KEEPS = (50, 25)
SHIFTS = (0, 1, 2, 4, 8)
PUBLISHED = (0, 2, 4, 8)
SEQS = ("seq_2020_06_04", "seq_gwy_0xx_2", "seq_gwy_xx_256")
FULL_RANGE = 65535.0
REL_TOL = 1e-9
RANGE_COL = {"naive_m2": "ref_range", "registered_m2": "ref_range", "static_m1": "ref_range",
             "drifted_m1": "ref_range", "drifted_m1_shearref": "shear_range",
             "uniform_2d_grid": "gt_range", "hyb1d_pc": "gt_range", "hyb1d_fp": "gt_range"}
LABEL = {"naive_m2": "Naive Mode 2 (no registration)", "registered_m2": "Registered Mode 2 (Arm A)",
         "static_m1": "Static Mode 1 (drift-free sweep)", "drifted_m1": "Intra-sweep-drifted Mode 1 (Arm B)",
         "drifted_m1_shearref": "  [diag] Arm B vs its sheared frame", "uniform_2d_grid": "uniform_2d_grid (drift-free)",
         "hyb1d_pc": "1D Hybrid PConv-V2 (drift-free)", "hyb1d_fp": "1D Hybrid FP (drift-free)"}

FAILS = []


def fail(msg: str) -> None:
    FAILS.append(msg)
    if len(FAILS) <= 20:
        print(f"  MISMATCH: {msg}")


def close(a: float, b: float, what: str) -> None:
    if a == b:
        return
    if not (math.isfinite(a) and math.isfinite(b)) or abs(a - b) > REL_TOL * max(1.0, abs(a), abs(b)):
        fail(f"{what}: got {a!r}, expected {b!r}")


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def median(xs: list) -> float:
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def read_csv(p: Path) -> list:
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


def check_hashes() -> dict | None:
    sums = ART / "SHA256SUMS"
    if not sums.exists():
        fail("Missing artifacts/SHA256SUMS")
        return None
    if sha(sums) != SHA256SUMS_SHA256:
        fail("SHA256SUMS hash differs from the pinned value")
    for line in sums.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        digest, name = line.split("  ", 1)
        target = ART / name
        if not target.exists():
            fail(f"artifacts/{name} is missing")
        elif sha(target) != digest:
            fail(f"artifacts/{name} hash differs from SHA256SUMS")
    for name, digest in PINNED.items():
        target = HERE / name
        if not target.exists():
            fail(f"{name} is missing")
        elif sha(target) != digest:
            fail(f"{name} hash differs from the pinned value")
    for rel, digest in PINNED_RAW_INPUTS.items():
        target = SPIKE / rel
        if not target.exists():
            fail(f"raw input {rel} is missing")
        elif sha(target) != digest:
            fail(f"raw input {rel} hash differs from pinned value")
    for rel, digest in PINNED_OPTIONAL_INPUTS.items():
        target = SPIKE / rel
        if target.exists() and sha(target) != digest:
            fail(f"optional input {rel} hash differs from pinned value")

    summary_path = ART / "drift_control_summary.json"
    if not summary_path.exists():
        return None
    summary = json.loads(summary_path.read_text())
    for rel, digest in summary["inputs_sha256"].items():
        target = SPIKE / rel
        if target.exists():
            if sha(target) != digest:
                fail(f"input {rel} hash differs from drift_control_summary.json")
        elif rel in PINNED_RAW_INPUTS:
            fail(f"raw input {rel} missing for drift_control_summary.json")
    return summary


def check_frames(rows: list, kp: int, pub_drift: dict, pub_frames: dict) -> None:
    keys = {(r["sequence"], int(r["frame_idx"]), int(r["dx"])) for r in rows}
    want = {(s, t, dx) for s in SEQS for t in range(1, 16) for dx in SHIFTS}
    if keys != want or len(rows) != len(want):
        fail(f"keep {kp}: frame/shift set is not 3 sequences x 15 frames x 5 shifts")
    for r in rows:
        tag = f"keep{kp}/{r['sequence']}/t{r['frame_idx']}/dx{r['dx']}"
        H, W, n = int(r["H"]), int(r["W"]), int(r["n_hops"])
        if n != int(round(float(kp / 100.0) * H * W)):
            fail(f"{tag}: n_hops {n} != round(keep*H*W)")
        for arm, rc in RANGE_COL.items():
            p, m, rng = float(r[f"{arm}_PSNR"]), float(r[f"{arm}_MSE"]), float(r[rc])
            close(p, 10.0 * math.log10(rng * rng / m), f"{tag}/{arm} PSNR vs MSE")
        dropped = int(r["reg_p1_drop_outside"]) + int(r["reg_p1_drop_collision"])
        if int(r["reg_n_used"]) != n - dropped:
            fail(f"{tag}: registration n_used != n_hops - dropped")
        dx = int(r["dx"])
        if dx == 0:
            for a in ("drifted_m1", "drifted_m1_shearref"):
                if r[f"{a}_PSNR"] != r["static_m1_PSNR"]:
                    fail(f"{tag}: dx=0 {a} differs from static_m1")
        fr = pub_frames[(r["sequence"], int(r["frame_idx"]), kp)]
        for arm, col in (("uniform_2d_grid", "uniform_2d_grid_fp"), ("hyb1d_pc", "single_sweep_hybrid_pc"),
                         ("hyb1d_fp", "single_sweep_hybrid_fp")):
            close(float(r[f"{arm}_PSNR"]), float(fr[f"{col}_PSNR"]), f"{tag}/{arm} vs published frame CSV")
        if dx == 0:
            close(float(r["static_m1_PSNR"]), float(fr["mode1_hybrid_fp_PSNR"]), f"{tag}/static_m1 vs published")
            close(float(r["naive_m2_PSNR"]), float(fr["mode2_scout_zoom_fp_PSNR"]), f"{tag}/naive_m2 vs published")
        if dx in PUBLISHED and dx > 0:
            pr = pub_drift[(r["sequence"], int(r["frame_idx"]), dx)]
            close(float(r["static_m1_PSNR"]), float(pr["mode1_hybrid_PSNR"]), f"{tag}/static_m1 vs published drift")
            close(float(r["naive_m2_PSNR"]), float(pr["mode2_scout_PSNR"]), f"{tag}/naive_m2 vs published drift")


def compute_summary_from_rows(all_rows: dict) -> dict:
    results = {}
    for kp in KEEPS:
        rows = all_rows[kp]
        for dx in SHIFTS:
            sel = [r for r in rows if int(r["dx"]) == dx]
            if len(sel) != 45:
                fail(f"keep {kp} dx {dx}: expected 45 frames, got {len(sel)}")
            arms_out = {}
            for a in ARMS:
                ps = [float(r[f"{a}_PSNR"]) for r in sel]
                ms = [float(r[f"{a}_MSE"]) for r in sel]
                mm = math.fsum(ms) / len(ms)
                arms_out[a] = {
                    "mean_PSNR": math.fsum(ps) / len(ps),
                    "median_PSNR": median(ps),
                    "pooled_MSE_PSNR": 10.0 * math.log10(FULL_RANGE ** 2 / mm),
                    "mean_MSE": mm,
                }
            wins_out = {}
            for wid, (a, b) in WIN_PAIRS.items():
                pa = [float(r[f"{a}_PSNR"]) for r in sel]
                pb = [float(r[f"{b}_PSNR"]) for r in sel]
                wins_out[wid] = {
                    "a": a,
                    "b": b,
                    "a_wins": sum(x > y for x, y in zip(pa, pb)),
                    "b_wins": sum(x < y for x, y in zip(pa, pb)),
                    "ties": sum(x == y for x, y in zip(pa, pb)),
                }
            hits = sum(int(r["reg_est_dy"]) == 0 and int(r["reg_est_dx"]) == dx for r in sel)
            est = {}
            for r in sel:
                k = f"({int(r['reg_est_dy'])},{int(r['reg_est_dx'])})"
                est[k] = est.get(k, 0) + 1
            A, B = arms_out["drifted_m1"], arms_out["registered_m2"]
            ks = ("mean_PSNR", "median_PSNR", "pooled_MSE_PSNR")
            w1 = wins_out["W1"]
            if all(A[k] > B[k] for k in ks) and w1["b_wins"] > 22:
                reading = "survives"
            elif all(B[k] > A[k] for k in ks) and w1["a_wins"] > 22:
                reading = "reversed"
            else:
                reading = "mixed"
            results[f"keep_{kp}/dx_{dx}"] = {
                "n_frames": len(sel),
                "arms": arms_out,
                "wins": wins_out,
                "registration": {
                    "exact_hits": hits,
                    "estimated_shift_counts": est,
                },
                "reading": reading,
            }
    return {"arms": list(ARMS), "win_pairs": dict(WIN_PAIRS), "results": results}


def check_summary(computed: dict, summary: dict) -> None:
    if summary["arms"] != computed["arms"]:
        fail(f"summary arms mismatch: {summary['arms']} vs {computed['arms']}")
    if summary["win_pairs"] != computed["win_pairs"]:
        fail("summary win_pairs mismatch")
    for kp in KEEPS:
        for dx in SHIFTS:
            key = f"keep_{kp}/dx_{dx}"
            got_r = computed["results"][key]
            ref = summary["results"][key]
            if ref["n_frames"] != got_r["n_frames"]:
                fail(f"keep {kp} dx {dx}: n_frames")
            for a in computed["arms"]:
                for k, v in got_r["arms"][a].items():
                    close(v, float(ref["arms"][a][k]), f"keep{kp}/dx{dx}/{a}/{k}")
            for wid, w_got in got_r["wins"].items():
                w = ref["wins"][wid]
                if (w_got["a_wins"], w_got["b_wins"], w_got["ties"]) != (w["a_wins"], w["b_wins"], w["ties"]) or (w["a"], w["b"]) != (w_got["a"], w_got["b"]):
                    fail(f"keep{kp}/dx{dx}/{wid}: wins {w_got} vs {w}")
            if got_r["registration"]["exact_hits"] != ref["registration"]["exact_hits"] or got_r["registration"]["estimated_shift_counts"] != ref["registration"]["estimated_shift_counts"]:
                fail(f"keep{kp}/dx{dx}: registration hit counts")
            if got_r["reading"] != ref["reading"]:
                fail(f"keep{kp}/dx{dx}: reading {got_r['reading']} vs {ref['reading']}")
    g = summary["reproduction_gate"]
    if not (g["passed"] and g["max_abs_diff_dB"] <= g["tolerance_dB"]):
        fail("summary reproduction gate not passed")


def report(summary: dict, all_rows: dict) -> None:
    for kp in KEEPS:
        print(f"\n=== Keep {kp}% (45 development frames; PSNR in dB: mean / median / pooled-MSE; mean MSE) ===")
        for dx in SHIFTS:
            ref = summary["results"][f"keep_{kp}/dx_{dx}"]
            note = " (drift-free reference row)" if dx == 0 else ""
            print(f" dx = {dx} px{note}: reading = {ref['reading']}; registration exact hits = "
                  f"{ref['registration']['exact_hits']}/45")
            for a in summary["arms"]:
                s = ref["arms"][a]
                print(f"   {LABEL[a]:40s} {s['mean_PSNR']:6.2f} / {s['median_PSNR']:6.2f} / "
                      f"{s['pooled_MSE_PSNR']:6.2f}   {s['mean_MSE']:12,.0f}")
            print("   wins (a / b / ties): " + "  ".join(
                f"{w}={v['a_wins']}/{v['b_wins']}/{v['ties']}" for w, v in ref["wins"].items()))
        print(" POST HOC (not pre-registered) win counts, a / b / ties:")
        for a, b in (("registered_m2", "static_m1"), ("drifted_m1_shearref", "registered_m2")):
            cells = []
            for dx in SHIFTS[1:]:
                sel = [r for r in all_rows[kp] if int(r["dx"]) == dx]
                pa = [float(r[f"{a}_PSNR"]) for r in sel]
                pb = [float(r[f"{b}_PSNR"]) for r in sel]
                cells.append(f"dx{dx}={sum(x > y for x, y in zip(pa, pb))}/{sum(x < y for x, y in zip(pa, pb))}"
                             f"/{sum(x == y for x, y in zip(pa, pb))}")
            print(f"   {a} vs {b}: " + "  ".join(cells))
        print(" registration exact hits per sequence (15 frames each):")
        for dx in SHIFTS:
            per = []
            for s in SEQS:
                sel = [r for r in all_rows[kp] if int(r["dx"]) == dx and r["sequence"] == s]
                per.append(f"{s}={sum(int(r['reg_est_dy']) == 0 and int(r['reg_est_dx']) == dx for r in sel)}")
            print(f"   dx={dx}: " + ", ".join(per))


def main() -> int:
    summary = check_hashes()
    pub_drift, pub_frames, all_rows = {}, {}, {}
    p2o = SPIKE / "predict_to_omit" / "artifacts"
    for kp in KEEPS:
        for r in read_csv(p2o / f"heldout_frames_keep{kp}.csv"):
            pub_frames[(r["sequence"], int(r["frame_idx"]), kp)] = r
        drift_kp = {(r["sequence"], int(r["frame_idx"]), int(r["drift_px"])): r
                    for r in read_csv(p2o / f"heldout_drift_keep{kp}.csv")}
        rows = read_csv(ART / f"drift_control_frames_keep{kp}.csv")
        all_rows[kp] = rows
        check_frames(rows, kp, drift_kp, pub_frames)
    computed = compute_summary_from_rows(all_rows)
    if summary is not None:
        check_summary(computed, summary)
    if not FAILS:
        report(computed, all_rows)
    print(f"\n[replay_fairness_drift] {'PASS' if not FAILS else 'FAIL'}: {len(FAILS)} mismatches")
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
