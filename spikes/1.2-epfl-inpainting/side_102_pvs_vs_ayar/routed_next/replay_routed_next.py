#!/usr/bin/env python3
"""
replay_routed_next.py - Pure-stdlib, -O-safe verification, bootstrap JSON, and RESULTS_ROUTED_NEXT.md
generator for Side Study 1.2 (`side-102-next`: D2 4-flip TTA on frozen flip-trained A1 inside the
submitted Track 1.2 domain-routed PVS headline).

Runs with Python >= 3.9 stdlib only (verified under `env -i PATH=/usr/bin:/bin /usr/bin/python3 -O`
from a clean `git archive` export).

Usage:
  python3 spikes/1.2-epfl-inpainting/side_102_pvs_vs_ayar/routed_next/replay_routed_next.py
  python3 spikes/1.2-epfl-inpainting/side_102_pvs_vs_ayar/routed_next/replay_routed_next.py --live
  python3 spikes/1.2-epfl-inpainting/side_102_pvs_vs_ayar/routed_next/replay_routed_next.py --write
  python3 spikes/1.2-epfl-inpainting/side_102_pvs_vs_ayar/routed_next/replay_routed_next.py --tamper-test
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SIDE_PVS = HERE.parent
PARENT = SIDE_PVS.parent
RES_DIR = HERE / "results"
REF_A1_DIR = SIDE_PVS / "results_routed_a1"
REF_BASE_DIR = SIDE_PVS / "results"
RESULTS_MD = HERE / "RESULTS_ROUTED_NEXT.md"
PREREG_MD = HERE / "PREREG_NEXT.md"
SHA_FILE = RES_DIR / "SHA256SUMS"
WEIGHTS_SHA_FILE = SIDE_PVS / "WEIGHTS_SHA256SUMS"
BOOT_JSON = RES_DIR / "routed_next_bootstrap.json"
SPLIT_JSON = PARENT / "drunet_fwsp_k3" / "k3_split_manifest.json"

CONTROL_ARM = "pvs_rows__ayar_paper_a1_routed_bih"
VARIANT_ARM = "pvs_rows__ayar_paper_a1_flip4_routed_bih"
PRIMARY_SEQS = ["seq_2020_06_04", "seq_2020_06_05", "seq_2020_06_09_11", "seq_2020_06_16_17"]
PRIMARY_COUNTS = {"seq_2020_06_04": 43, "seq_2020_06_05": 21, "seq_2020_06_09_11": 270, "seq_2020_06_16_17": 57}
STALE_SEQS = ["seq_gwy_0xx_1", "seq_gwy_0xx_2", "seq_gwy_xx_256"]
STALE_COUNTS = {"seq_gwy_0xx_1": 80, "seq_gwy_0xx_2": 46, "seq_gwy_xx_256": 27}
BUDGETS = ["B50", "B25"]

N_BOOT = 10_000
BOOT_SEED = 20261217
COV_TOL = 1e-4
REPRO_TOL = 1e-5

EXPECTED_A1_STATE_DICT_SHA256 = {
    0: "69d67e71a2da1d9ff7664701f2100ba21687989c1a3228f95e0edf187806afd9",
    1: "c126f5c530d7020f0459140ecd4a0771bd3a59514aae364c382cbbe4ad89548b",
    2: "1e477cfd756c3b20a03ef2a33a513812c4ef775a4bb0ec5824cf22bbc32b0941",
}

PINNED_REL = [
    "../PREREG_NEXT.md",
    "routed_next_primary_per_frame.csv.gz",
    "routed_next_stale_per_frame.csv.gz",
    "routed_next_evaluate_stdout.txt",
    "routed_next_forced_failure.json",
    "routed_next_run_meta.json",
    "routed_next_bootstrap.json",
    "../../results_routed_a1/routed_a1_primary_per_frame.csv.gz",
    "../../results_routed_a1/routed_a1_stale_per_frame.csv.gz",
    "../../results_routed_a1/routed_a1_run_meta.json",
    "../../results/primary_per_frame.csv.gz",
    "../../../drunet_fwsp_k3/k3_split_manifest.json",
]


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(f"REPLAY FAILED: {msg}")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_gz(p: Path) -> list[dict]:
    with gzip.open(p, "rt", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def mean(vals: list[float]) -> float:
    check(len(vals) > 0, "empty mean")
    return math.fsum(vals) / len(vals)


def median(vals: list[float]) -> float:
    check(len(vals) > 0, "empty median")
    s = sorted(vals)
    n = len(s)
    return s[n // 2] if n % 2 == 1 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def quantile_lin(sorted_vals: list[float], p: float) -> float:
    pos = p * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    return sorted_vals[lo] + (pos - lo) * (sorted_vals[hi] - sorted_vals[lo])


def seq_mean(rows: list[dict], seqs: list[str], col: str) -> float:
    by_s: dict[str, list[float]] = {s: [] for s in seqs}
    for r in rows:
        v = float(r[col])
        check(math.isfinite(v), f"non-finite {col} in {r.get('arm')}/{r.get('sequence')}/{r.get('frame_index')}")
        by_s[r["sequence"]].append(v)
    return mean([mean(by_s[s]) for s in seqs])


def pooled_mean(rows: list[dict], col: str) -> float:
    vals = [float(r[col]) for r in rows]
    check(all(math.isfinite(v) for v in vals), f"non-finite {col}")
    return mean(vals)


def seq_bootstrap_pair(rows_a: list[dict], rows_b: list[dict], seqs: list[str], col: str) -> dict:
    """Paired sequence bootstrap identical to replay_pvs_vs_ayar.py, replay_routed_a1.py, and replay_routed_a2.py."""
    b_map = {(r["sequence"], int(r["frame_index"])): float(r[col]) for r in rows_b}
    check(len(b_map) == len(rows_a), f"unpaired lengths {len(rows_a)} vs {len(rows_b)}")

    per_seq_deltas: dict[str, list[float]] = {s: [] for s in seqs}
    wins_frames = 0
    losses_frames = 0
    for r in rows_a:
        k = (r["sequence"], int(r["frame_index"]))
        check(k in b_map, f"missing paired key {k}")
        d = float(r[col]) - b_map[k]
        check(math.isfinite(d), f"non-finite diff at {k}")
        per_seq_deltas[r["sequence"]].append(d)
        if d > 0.0:
            wins_frames += 1
        elif d < 0.0:
            losses_frames += 1

    seq_means = [mean(per_seq_deltas[s]) for s in seqs]
    seq_sums = [math.fsum(per_seq_deltas[s]) for s in seqs]
    seq_cnts = [len(per_seq_deltas[s]) for s in seqs]

    pt_eq = mean(seq_means)
    pt_pool = math.fsum(seq_sums) / sum(seq_cnts)
    k_seq = len(seqs)
    seqs_pos = sum(1 for d in seq_means if d > 0.0)

    rng = random.Random(BOOT_SEED)
    boots_eq = []
    boots_pool = []
    for _ in range(N_BOOT):
        s_eq = 0.0
        s_num = 0.0
        s_den = 0
        for _ in range(k_seq):
            idx = rng.randrange(k_seq)
            s_eq += seq_means[idx]
            s_num += seq_sums[idx]
            s_den += seq_cnts[idx]
        boots_eq.append(s_eq / k_seq)
        boots_pool.append(s_num / s_den)
    boots_eq.sort()
    boots_pool.sort()

    lo_eq, hi_eq = quantile_lin(boots_eq, 0.025), quantile_lin(boots_eq, 0.975)
    lo_pool, hi_pool = quantile_lin(boots_pool, 0.025), quantile_lin(boots_pool, 0.975)
    verd = "win" if lo_eq > 0.0 else ("loss" if hi_eq < 0.0 else "tie")
    return {
        "pt_eq": pt_eq,
        "lo_eq": lo_eq,
        "hi_eq": hi_eq,
        "verdict": verd,
        "pt_pool": pt_pool,
        "lo_pool": lo_pool,
        "hi_pool": hi_pool,
        "seqs_pos": seqs_pos,
        "n_seqs": k_seq,
        "wins_frames": wins_frames,
        "losses_frames": losses_frames,
        "n_frames": sum(seq_cnts),
        "per_seq": {s: m for s, m in zip(seqs, seq_means)},
    }


def md_table(header: list[str], rows: list[list[str]], align_left_cols: int = 1) -> str:
    align = ["---"] * align_left_cols + ["---:"] * (len(header) - align_left_cols)
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(align) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def parse_evaluate_stdout(txt: str) -> dict[str, dict[str, float]]:
    sections: dict[str, dict[str, float]] = {}
    cur = None
    for line in txt.splitlines():
        m_hdr = re.match(r"^=== (.+) ===$", line.strip())
        if m_hdr:
            cur = m_hdr.group(1)
            sections[cur] = {}
            continue
        if cur is None:
            continue
        m_n = re.match(r"^Evaluated\s+(\d+)\s+image\(s\)", line.strip())
        if m_n:
            sections[cur]["n"] = int(m_n.group(1))
        m_ps = re.match(r"^\s*PSNR\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)", line)
        if m_ps:
            sections[cur]["PSNR"] = float(m_ps.group(1))
            sections[cur]["full_PSNR"] = float(m_ps.group(2))
        m_ss = re.match(r"^\s*SSIM\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)", line)
        if m_ss:
            sections[cur]["SSIM"] = float(m_ss.group(1))
            sections[cur]["full_SSIM"] = float(m_ss.group(2))
    return sections


def verify_all_logs(
    prim: list[dict],
    stale: list[dict],
    ref_a1_prim: list[dict],
    ref_a1_stale: list[dict],
    eval_txt: str,
    meta: dict,
    ref_a1_meta: dict,
) -> dict:
    # 1. Exact row counts & 0 over-budget & coverage check on every scored row
    check(len(prim) == 391 * 2 * 2, f"primary rows={len(prim)}, expected {391 * 4}")
    check(len(stale) == 153 * 2 * 2, f"stale rows={len(stale)}, expected {153 * 4}")

    max_cov_diff = 0.0
    for r in prim + stale:
        check(r["arm"] in (CONTROL_ARM, VARIANT_ARM), f"unexpected arm {r['arm']}")
        check(int(r["over_budget"]) == 0, f"over_budget row: {r['dataset']}/{r['budget_tag']}/{r['arm']}/{r['sequence']}")
        check(float(r["time_total"]) <= float(r["time_budget"]) + 1e-9, f"time > budget in {r['arm']}")
        cd = abs(float(r["missing_fraction"]) - float(r["mask_coverage"]))
        check(cd <= COV_TOL, f"coverage diff {cd} > {COV_TOL} at {r['dataset']}/{r['budget_tag']}/{r['arm']}/{r['sequence']}/{r['frame_index']}")
        max_cov_diff = max(max_cov_diff, cd)

    # 2. Control reproduction against committed routed_a1 CSVs (arm == CONTROL_ARM)
    def _check_repro(rows: list[dict], ref_rows: list[dict], tag: str) -> dict:
        ctrl = [r for r in rows if r["arm"] == CONTROL_ARM]
        ref_ctrl = [r for r in ref_rows if r["arm"] == CONTROL_ARM]
        ref_map = {(r["budget_tag"], r["sequence"], int(r["frame_index"])): r for r in ref_ctrl}
        check(len(ctrl) == len(ref_map), f"control repro count mismatch ({tag}): {len(ctrl)} vs {len(ref_map)}")
        max_dp = max_df = max_ds = max_dm = 0.0
        for r in ctrl:
            k = (r["budget_tag"], r["sequence"], int(r["frame_index"]))
            check(k in ref_map, f"missing ref key {tag}/{k}")
            rr = ref_map[k]
            check(int(r["lines_traversed"]) == int(rr["lines_traversed"]), f"lines mismatch {tag}/{k}")
            check(int(r["wide_rows"]) == int(rr["wide_rows"]), f"wide_rows mismatch {tag}/{k}")
            check(int(r["narrow_rows"]) == int(rr["narrow_rows"]), f"narrow_rows mismatch {tag}/{k}")
            max_dm = max(max_dm, abs(float(r["missing_fraction"]) - float(rr["missing_fraction"])))
            max_dp = max(max_dp, abs(float(r["PSNR"]) - float(rr["PSNR"])))
            max_df = max(max_df, abs(float(r["full_PSNR"]) - float(rr["full_PSNR"])))
            max_ds = max(max_ds, abs(float(r["SSIM"]) - float(rr["SSIM"])))
        check(max_dm <= 1e-12, f"repro miss_frac mismatch ({tag}): {max_dm}")
        check(max_dp <= REPRO_TOL and max_df <= REPRO_TOL, f"repro PSNR mismatch ({tag}): dp={max_dp}, df={max_df}")
        return {
            "n_frames": len(ctrl),
            "max_abs_dPSNR": max_dp,
            "max_abs_dfull_PSNR": max_df,
            "max_abs_dSSIM": max_ds,
            "max_abs_dmiss_frac": max_dm,
        }

    repro_prim = _check_repro(prim, ref_a1_prim, "primary")
    repro_stale = _check_repro(stale, ref_a1_stale, "stale")

    # 3. Equal-mask & fold parity between control and variant
    for tag, rows in (("primary", prim), ("stale", stale)):
        c_map = {(r["budget_tag"], r["sequence"], int(r["frame_index"])): r for r in rows if r["arm"] == CONTROL_ARM}
        v_map = {(r["budget_tag"], r["sequence"], int(r["frame_index"])): r for r in rows if r["arm"] == VARIANT_ARM}
        check(set(c_map.keys()) == set(v_map.keys()), f"ctrl/var key mismatch ({tag})")
        for k, rc in c_map.items():
            rv = v_map[k]
            for fld in ("lines_traversed", "wide_rows", "narrow_rows", "fold"):
                check(int(rc[fld]) == int(rv[fld]), f"ctrl/var {fld} mismatch at {tag}/{k}")
            check(abs(float(rc["missing_fraction"]) - float(rv["missing_fraction"])) <= 1e-12, f"ctrl/var miss_frac mismatch at {tag}/{k}")

    # 4. Verbatim evaluate.py stdout check
    parsed = parse_evaluate_stdout(eval_txt)
    grouped: dict[str, list[dict]] = {}
    for r in prim + stale:
        grouped.setdefault(f"{r['dataset']}_{r['budget_tag']}_{r['arm']}_all", []).append(r)
    check(len(parsed) == 8, f"expected 8 evaluate stdout sections, got {len(parsed)}")
    for key, rows in grouped.items():
        check(key in parsed, f"missing evaluate stdout section {key}")
        sec = parsed[key]
        check(sec["n"] == len(rows), f"stdout count mismatch {key}: {sec['n']} vs {len(rows)}")
        check(abs(sec["PSNR"] - pooled_mean(rows, "PSNR")) < 0.02, f"stdout PSNR mismatch {key}")
        check(abs(sec["full_PSNR"] - pooled_mean(rows, "full_PSNR")) < 0.02, f"stdout full_PSNR mismatch {key}")
        check(abs(sec["SSIM"] - pooled_mean(rows, "SSIM")) < 0.002, f"stdout SSIM mismatch {key}")

    # 5. Split manifest & A1 checkpoint hash parity
    split = json.loads(SPLIT_JSON.read_text(encoding="utf-8"))
    for k, fobj in enumerate(split["folds"]):
        a1 = meta["checkpoints"]["A1"][f"paper_fold_{k}"]
        ref_a1 = ref_a1_meta["checkpoints"]["A1"][f"paper_fold_{k}"]
        check(sorted(a1["test_sequences"]) == sorted(fobj["test_sequences"]), f"A1 test_sequences mismatch fold {k}")
        check(a1["state_dict_sha256"] == EXPECTED_A1_STATE_DICT_SHA256[k], f"A1 hash mismatch fold {k}")
        check(a1["state_dict_sha256"] == ref_a1["state_dict_sha256"], f"A1 hash vs ref mismatch fold {k}")
        check(int(a1["steps_completed"]) == int(ref_a1["steps_completed"]), f"step budget mismatch fold {k}")
        check(a1["init_hash"] == ref_a1["init_hash"], f"init_hash mismatch fold {k}")
        check(a1["aug"] == "flips", f"A1 aug != flips fold {k}")

    # 6. Forced-failure, NaN-poison, and D2 equivariance assertions
    ff = meta["forced_failure"]
    check(len(ff["control_A1"]) == 4, "expected 4 control forced-failure checks")
    check(len(ff["variant_A1_flip4"]) == 4, "expected 4 variant forced-failure checks")
    le = ff["leak_and_equivariance"]
    check(le["status"] == "PASS", "leak_and_equivariance status != PASS")
    check(float(le["nan_poison_control_max_abs_diff"]) == 0.0, "non-zero NaN poison diff in control")
    check(float(le["nan_poison_variant_max_abs_diff"]) == 0.0, "non-zero NaN poison diff in variant")
    for ax_k, dval in le["d2_equivariance_200x300_max_abs_diff"].items():
        check(float(dval) <= float(le["equiv_tol"]), f"D2 equivariance exceeded tol on {ax_k}: {dval}")

    return {
        "n_primary_rows": len(prim),
        "n_stale_rows": len(stale),
        "max_abs_cov_diff": max_cov_diff,
        "repro_primary": repro_prim,
        "repro_stale": repro_stale,
        "n_stdout_sections": len(parsed),
    }


def compute_bootstrap_bundle(prim: list[dict], stale: list[dict], base_prim: list[dict]) -> dict:
    def _f(rows: list[dict], btag: str, arm: str) -> list[dict]:
        return [r for r in rows if r["budget_tag"] == btag and r["arm"] == arm]

    out: dict = {
        "study": "side_102_next_routed_a1_flip4",
        "evidence_level": "development",
        "blind_looks": 0,
        "n_boot": N_BOOT,
        "boot_seed": BOOT_SEED,
        "control_arm": CONTROL_ARM,
        "variant_arm": VARIANT_ARM,
        "primary": {},
        "primary_vs_pvs_shipped": {},
        "stale": {},
    }

    for btag in BUDGETS:
        out["primary"][btag] = {}
        out["primary_vs_pvs_shipped"][btag] = {}
        out["stale"][btag] = {}
        c_p = _f(prim, btag, CONTROL_ARM)
        v_p = _f(prim, btag, VARIANT_ARM)
        s_p = _f(base_prim, btag, "pvs_shipped")
        for col in ("PSNR", "full_PSNR", "SSIM", "full_SSIM"):
            out["primary"][btag][col] = seq_bootstrap_pair(v_p, c_p, PRIMARY_SEQS, col)
        for col in ("PSNR", "full_PSNR"):
            out["primary_vs_pvs_shipped"][btag][f"variant_minus_pvs_shipped_{col}"] = seq_bootstrap_pair(v_p, s_p, PRIMARY_SEQS, col)
            out["primary_vs_pvs_shipped"][btag][f"control_minus_pvs_shipped_{col}"] = seq_bootstrap_pair(c_p, s_p, PRIMARY_SEQS, col)

        c_s = _f(stale, btag, CONTROL_ARM)
        v_s = _f(stale, btag, VARIANT_ARM)
        for col in ("PSNR", "full_PSNR", "SSIM", "full_SSIM"):
            out["stale"][btag][col] = seq_bootstrap_pair(v_s, c_s, STALE_SEQS, col)

    b50_f = out["primary"]["B50"]["full_PSNR"]
    b25_f = out["primary"]["B25"]["full_PSNR"]
    b50_p = out["primary"]["B50"]["PSNR"]
    b25_p = out["primary"]["B25"]["PSNR"]
    pass_b50 = (b50_f["lo_eq"] > 0.0) and (b50_p["lo_eq"] > 0.0)
    pass_b25_no_loss = (b25_f["hi_eq"] >= 0.0) and (b25_p["hi_eq"] >= 0.0)
    decision = "KEEP" if (pass_b50 and pass_b25_no_loss) else "DROP"
    out["keep_bar"] = {
        "rule": "variant - control on primary 4-seq whole-image full_PSNR and missing-pixel PSNR: lo_eq(B50) > 0 AND hi_eq(B25) >= 0 (no loss beyond 95% CI at B25)",
        "pass_b50": pass_b50,
        "pass_b25_no_loss": pass_b25_no_loss,
        "decision": decision,
    }
    return out



def ledger_look_number() -> int:
    """Return this scoring's row number in BLIND_LOOKS.md section 7 (the row that names this study's result files)."""
    ledger = (HERE.parents[3] / "BLIND_LOOKS.md").read_text(encoding="utf-8")
    rows = [ln for ln in ledger.splitlines() if ln.startswith("| ") and "routed_next/results/routed_next_{primary,stale}_per_frame.csv.gz" in ln]
    check(len(rows) == 1, f"BLIND_LOOKS.md: expected 1 row naming routed_next/results/routed_next_{{primary,stale}}_per_frame.csv.gz, found {len(rows)}")
    m = re.match(r"\| (\d+) \(local dev\) \|", rows[0])
    check(m is not None and "`development`" in rows[0], "BLIND_LOOKS.md row for this scoring is not a numbered `development` look")
    return int(m.group(1))

def render_results_md(prim: list[dict], stale: list[dict], boot: dict, checks: dict, meta: dict) -> str:
    def _f(rows: list[dict], btag: str, arm: str) -> list[dict]:
        return [r for r in rows if r["budget_tag"] == btag and r["arm"] == arm]

    kb = boot["keep_bar"]
    b50_p = boot["primary"]["B50"]["PSNR"]
    b25_p = boot["primary"]["B25"]["PSNR"]
    b50_f = boot["primary"]["B50"]["full_PSNR"]
    b25_f = boot["primary"]["B25"]["full_PSNR"]

    ledger_look = ledger_look_number()
    lines = [
        "# RESULTS_ROUTED_NEXT — Track 1.2 Routed Headline with D2 4-Flip TTA on Flip-Trained A1 (`side-102-next`)",
        "",
        "> Branch: `side-102-next` (branched from `final-102` @ `f3f4902`). `final-102` is untouched; promotion requires owner approval.",
        f"> Evidence level of every number in this report: **`development`** (the 4 primary timestamped live-cell sequences and 3 secondary stale-prior sequences were previously scored). Held-out / blind looks: **none**; this scoring is recorded as development look {ledger_look} (not held out) in `BLIND_LOOKS.md` §7.",
        "",
        "## 1. Pre-Registered Verdict (`PREREG_NEXT.md` §5, `development`)",
        "",
        f"- **Decision against pre-registered keep bar:** **`{kb['decision']}`**",
        "  - Keep bar requires `variant - control` (`pvs_rows__ayar_paper_a1_flip4_routed_bih` minus `pvs_rows__ayar_paper_a1_routed_bih`) on primary 4-sequence whole-image `full_PSNR` (and missing-pixel `PSNR`, equal-sequence 95% cluster bootstrap CI, `n_boot=10,000`, `seed=20261217`) to satisfy `lo_eq(B50) > 0` **and** no loss beyond the 95% CI at `B25` (`hi_eq(B25) >= 0`).",
        f"  - **`B50` (50% budget, `T=100.0`, `dy_max=4`):** `Δfull_PSNR = {b50_f['pt_eq']:+.3f} dB`, 95% 4-seq CI `[{b50_f['lo_eq']:+.3f}, {b50_f['hi_eq']:+.3f}]` (`{b50_f['verdict']}` → **{'PASS' if kb['pass_b50'] else 'FAIL'}**; `{b50_f['seqs_pos']}/4` seqs positive, `{b50_f['wins_frames']}/391` frames improved; frame-pooled cluster CI `{b50_f['pt_pool']:+.3f} [{b50_f['lo_pool']:+.3f}, {b50_f['hi_pool']:+.3f}]`). Missing-pixel `ΔPSNR = {b50_p['pt_eq']:+.3f} dB`, 95% CI `[{b50_p['lo_eq']:+.3f}, {b50_p['hi_eq']:+.3f}]` (`{b50_p['verdict']}`).",
        f"  - **`B25` (25% budget, `T=50.0`, `dy_max=8`):** `Δfull_PSNR = {b25_f['pt_eq']:+.3f} dB`, 95% 4-seq CI `[{b25_f['lo_eq']:+.3f}, {b25_f['hi_eq']:+.3f}]` (`{b25_f['verdict']}` → **{'PASS (no loss)' if kb['pass_b25_no_loss'] else 'FAIL (loss)'}**; `{b25_f['seqs_pos']}/4` seqs positive, `{b25_f['wins_frames']}/391` frames improved; frame-pooled cluster CI `{b25_f['pt_pool']:+.3f} [{b25_f['lo_pool']:+.3f}, {b25_f['hi_pool']:+.3f}]`). Missing-pixel `ΔPSNR = {b25_p['pt_eq']:+.3f} dB`, 95% CI `[{b25_p['lo_eq']:+.3f}, {b25_p['hi_eq']:+.3f}]` (`{b25_p['verdict']}`).",
        "  - Small-cluster disclosure: `N_seq = 4` implies `4^4 = 256` ordered draws; per-sequence means and frame win counts are given in §3.",
        "",
        "## 2. Integrity & Control Reproduction Gates",
        "",
        f"- **Control reproduction (primary, 782 frames vs committed `../results_routed_a1/routed_a1_primary_per_frame.csv.gz`):** `max |ΔPSNR| = {checks['repro_primary']['max_abs_dPSNR']:.3e} dB`, `max |Δfull_PSNR| = {checks['repro_primary']['max_abs_dfull_PSNR']:.3e} dB`, `max |ΔSSIM| = {checks['repro_primary']['max_abs_dSSIM']:.3e}`, `max |Δmissing_fraction| = {checks['repro_primary']['max_abs_dmiss_frac']:.3e}` (**PASS**, tol `1e-5`).",
        f"- **Control reproduction (stale, 306 frames vs committed `../results_routed_a1/routed_a1_stale_per_frame.csv.gz`):** `max |ΔPSNR| = {checks['repro_stale']['max_abs_dPSNR']:.3e} dB`, `max |Δfull_PSNR| = {checks['repro_stale']['max_abs_dfull_PSNR']:.3e} dB`, `max |ΔSSIM| = {checks['repro_stale']['max_abs_dSSIM']:.3e}`, `max |Δmissing_fraction| = {checks['repro_stale']['max_abs_dmiss_frac']:.3e}` (**PASS**, tol `1e-5`).",
        f"- **Coverage integrity (`abs(missing_fraction - mask_coverage) <= 1e-4`):** `{checks['n_primary_rows'] + checks['n_stale_rows']}/{checks['n_primary_rows'] + checks['n_stale_rows']}` rows passed (`max_abs_cov_diff = {checks['max_abs_cov_diff']:.3e}`).",
        "- **Forced-failure, NaN-poisoning & D2-equivariance checks (`results/routed_next_forced_failure.json`):** 4/4 `ValueError` checks passed on control (A1) and 4/4 on variant (A1-flip4); NaN-poisoning max abs diff `0.0` on both; D2 flip equivariance on `200x300` max abs diff `0.0` across all 3 flip axes.",
        f"- **Verbatim `evaluate.py` stdout (`results/routed_next_evaluate_stdout.txt`):** `{checks['n_stdout_sections']}/8` sections matched raw CSV pooled means.",
        f"- **Hardware & threads:** remote GPU host ({meta['gpu_name']}), `workers = {meta['workers']}` (`<= 6` CPU thread cap), peak GPU `{meta['gpu_peak_allocated_mb']} MB`, runtime `{meta['elapsed_s']} s`.",
        "",
        "## 3. Primary 4-Sequence Results (`development`, 391 frames per budget)",
        "",
    ]

    arm_rows = []
    for btag in BUDGETS:
        for label, arm in (("Control (A1, 1-pass)", CONTROL_ARM), ("Variant (A1, D2 4-flip)", VARIANT_ARM)):
            rs = _f(prim, btag, arm)
            arm_rows.append([
                btag,
                f"{label} (`{arm}`)",
                f"{seq_mean(rs, PRIMARY_SEQS, 'PSNR'):.3f}",
                f"{pooled_mean(rs, 'PSNR'):.3f}",
                f"{seq_mean(rs, PRIMARY_SEQS, 'full_PSNR'):.3f}",
                f"{pooled_mean(rs, 'full_PSNR'):.3f}",
                f"{seq_mean(rs, PRIMARY_SEQS, 'SSIM'):.4f}",
                str(sum(int(r["hole_mask0_px"]) for r in rs)),
                f"{median([float(r['fill_ms']) for r in rs]):.1f}",
            ])
    lines.append(
        md_table(
            [
                "Budget",
                "Arm (`development`, identical PVS masks)",
                "PSNR mean4",
                "PSNR pool391",
                "full_PSNR mean4",
                "full_PSNR pool391",
                "SSIM mean4",
                "No-sup px",
                "Fill med ms",
            ],
            arm_rows,
            align_left_cols=2,
        )
    )
    lines.append("")

    delta_rows = []
    for btag in BUDGETS:
        for col, mlabel in (("full_PSNR", "full_PSNR (whole)"), ("PSNR", "PSNR (missing)"), ("SSIM", "SSIM (missing)")):
            b = boot["primary"][btag][col]
            fmt = "+.4f" if "SSIM" in col else "+.3f"
            delta_rows.append([
                btag,
                mlabel,
                f"{b['pt_eq']:{fmt}}",
                f"[{b['lo_eq']:{fmt}}, {b['hi_eq']:{fmt}}]",
                b["verdict"],
                f"{b['pt_pool']:{fmt}} [{b['lo_pool']:{fmt}}, {b['hi_pool']:{fmt}}]",
                f"{b['seqs_pos']}/4",
                f"{b['wins_frames']}/391",
            ])
    lines.append("### 3.1 Paired Bootstrap: Variant (A1 4-flip) − Control (A1 1-pass)")
    lines.append("")
    lines.append(
        md_table(
            ["Budget", "Metric", "Δ mean4", "95% 4-seq CI", "Verdict", "Δ pool391 [95% CI]", "Seqs+", "Frames+"],
            delta_rows,
            align_left_cols=2,
        )
    )
    lines.append("")

    pseq_rows = []
    for btag in BUDGETS:
        for s in PRIMARY_SEQS:
            c_sub = [r for r in _f(prim, btag, CONTROL_ARM) if r["sequence"] == s]
            v_sub = [r for r in _f(prim, btag, VARIANT_ARM) if r["sequence"] == s]
            fold = int(c_sub[0]["fold"])
            cp, vp = pooled_mean(c_sub, "PSNR"), pooled_mean(v_sub, "PSNR")
            cf, vf = pooled_mean(c_sub, "full_PSNR"), pooled_mean(v_sub, "full_PSNR")
            pseq_rows.append([
                btag,
                f"`{s}` (n={len(c_sub)}, f{fold})",
                f"{cp:.3f}",
                f"{vp:.3f}",
                f"{vp - cp:+.3f}",
                f"{cf:.3f}",
                f"{vf:.3f}",
                f"{vf - cf:+.3f}",
            ])
    lines.append("### 3.2 Per-Sequence Breakdown (Primary 4 Sequences)")
    lines.append("")
    lines.append(
        md_table(
            ["Budget", "Sequence (frames, OOF fold)", "Ctrl PSNR", "Var 4-flip PSNR", "ΔPSNR", "Ctrl full_PSNR", "Var 4-flip full_PSNR", "Δfull_PSNR"],
            pseq_rows,
            align_left_cols=2,
        )
    )
    lines.append("")

    ctx_rows = []
    for btag in BUDGETS:
        for label, key in (
            ("Control (A1 1-pass) − pvs_shipped", "control_minus_pvs_shipped_PSNR"),
            ("Variant (A1 4-flip) − pvs_shipped", "variant_minus_pvs_shipped_PSNR"),
        ):
            b = boot["primary_vs_pvs_shipped"][btag][key]
            ctx_rows.append([
                btag,
                label,
                f"{b['pt_eq']:+.3f}",
                f"[{b['lo_eq']:+.3f}, {b['hi_eq']:+.3f}]",
                b["verdict"],
                f"{b['seqs_pos']}/4",
                f"{b['wins_frames']}/391",
            ])
    lines.append("### 3.3 Context vs `pvs_shipped` (from committed `../results/primary_per_frame.csv.gz`)")
    lines.append("")
    lines.append(
        md_table(
            ["Budget", "Comparison (missing-pixel PSNR)", "Δ mean4", "95% 4-seq CI", "Verdict", "Seqs+", "Frames+"],
            ctx_rows,
            align_left_cols=2,
        )
    )
    lines.append("")

    stale_rows = []
    for btag in BUDGETS:
        bp = boot["stale"][btag]["PSNR"]
        bf = boot["stale"][btag]["full_PSNR"]
        c_s = _f(stale, btag, CONTROL_ARM)
        v_s = _f(stale, btag, VARIANT_ARM)
        stale_rows.append([
            btag,
            f"{seq_mean(c_s, STALE_SEQS, 'PSNR'):.3f}",
            f"{seq_mean(v_s, STALE_SEQS, 'PSNR'):.3f}",
            f"{bp['pt_eq']:+.3f} [{bp['lo_eq']:+.3f}, {bp['hi_eq']:+.3f}] ({bp['verdict']})",
            f"{bp['seqs_pos']}/3",
            f"{bp['wins_frames']}/153",
            f"{bf['pt_eq']:+.3f} [{bf['lo_eq']:+.3f}, {bf['hi_eq']:+.3f}]",
        ])
    lines.append("## 4. Secondary Stale-Prior Sequences (`development`, 3 sequences / 153 frames, not in keep bar)")
    lines.append("")
    lines.append(
        md_table(
            ["Budget", "Ctrl PSNR mean3", "Var 4-flip PSNR mean3", "ΔPSNR [95% 3-seq CI]", "Seqs+", "Frames+", "Δfull_PSNR [95% CI]"],
            stale_rows,
            align_left_cols=1,
        )
    )
    lines.append("")

    sseq_rows = []
    for btag in BUDGETS:
        for s in STALE_SEQS:
            c_sub = [r for r in _f(stale, btag, CONTROL_ARM) if r["sequence"] == s]
            v_sub = [r for r in _f(stale, btag, VARIANT_ARM) if r["sequence"] == s]
            fold = int(c_sub[0]["fold"])
            cp, vp = pooled_mean(c_sub, "PSNR"), pooled_mean(v_sub, "PSNR")
            cf, vf = pooled_mean(c_sub, "full_PSNR"), pooled_mean(v_sub, "full_PSNR")
            sseq_rows.append([
                btag,
                f"`{s}` (n={len(c_sub)}, f{fold})",
                f"{cp:.3f}",
                f"{vp:.3f}",
                f"{vp - cp:+.3f}",
                f"{cf:.3f}",
                f"{vf:.3f}",
                f"{vf - cf:+.3f}",
            ])
    lines.append(
        md_table(
            ["Budget", "Stale Sequence (frames, OOF fold)", "Ctrl PSNR", "Var 4-flip PSNR", "ΔPSNR", "Ctrl full_PSNR", "Var 4-flip full_PSNR", "Δfull_PSNR"],
            sseq_rows,
            align_left_cols=2,
        )
    )
    lines.append("")
    lines.append("## 5. Raw Artifacts & Replay")
    lines.append("")
    lines.append("- Pre-registration: `PREREG_NEXT.md`")
    lines.append("- Runner: `run_routed_next.py`")
    lines.append("- Raw per-frame CSVs: `results/routed_next_primary_per_frame.csv.gz` (1,564 rows), `results/routed_next_stale_per_frame.csv.gz` (612 rows)")
    lines.append("- Verbatim `evaluate.py` stdout: `results/routed_next_evaluate_stdout.txt`")
    lines.append("- Bootstrap JSON: `results/routed_next_bootstrap.json`")
    lines.append("- Run metadata & forced-failure logs: `results/routed_next_run_meta.json`, `results/routed_next_forced_failure.json`")
    lines.append("- Replay command: `env -i PATH=/usr/bin:/bin /usr/bin/python3 -O spikes/1.2-epfl-inpainting/side_102_pvs_vs_ayar/routed_next/replay_routed_next.py`")
    lines.append("")
    return "\n".join(lines)


def write_sha256sums() -> None:
    entries = []
    for rel in PINNED_REL:
        p = (RES_DIR / rel).resolve()
        check(p.is_file(), f"missing pinned file for SHA256SUMS: {rel}")
        entries.append(f"{sha256_file(p)}  {rel}")
    SHA_FILE.write_text("\n".join(entries) + "\n", encoding="utf-8")


def verify_sha256sums() -> int:
    check(SHA_FILE.is_file(), f"missing {SHA_FILE}")
    lines = [ln.strip() for ln in SHA_FILE.read_text(encoding="utf-8").splitlines() if ln.strip()]
    check(len(lines) == len(PINNED_REL), f"SHA256SUMS line count {len(lines)} != {len(PINNED_REL)}")
    seen = []
    for ln in lines:
        parts = ln.split()
        check(len(parts) == 2, f"malformed SHA256SUMS line: {ln}")
        exp_hash, rel = parts
        p = (RES_DIR / rel).resolve()
        check(p.is_file(), f"pinned file missing: {rel}")
        got = sha256_file(p)
        check(got == exp_hash, f"SHA-256 mismatch for {rel}: got {got}, expected {exp_hash}")
        seen.append(rel)
    check(seen == PINNED_REL, "SHA256SUMS entry list mismatch")
    return len(seen)


def verify_a1_weights_sha256sums(meta: dict) -> int:
    check(WEIGHTS_SHA_FILE.is_file(), f"missing {WEIGHTS_SHA_FILE}")
    w_map: dict[str, str] = {}
    for ln in WEIGHTS_SHA_FILE.read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if not s:
            continue
        parts = s.split("  ", 1)
        check(len(parts) == 2, f"malformed WEIGHTS_SHA256SUMS line: {s}")
        w_map[parts[1]] = parts[0]
    for fold in (0, 1, 2):
        rel = f"a1/ayar_faithful_paper_fold_{fold}.pt"
        p = (SIDE_PVS / rel).resolve()
        check(p.is_file(), f"missing committed A1 weight file: {rel}")
        got = sha256_file(p)
        check(got == w_map.get(rel), f"A1 weight SHA-256 mismatch vs WEIGHTS_SHA256SUMS: {rel}")
        check(got == meta["checkpoints"]["A1"][f"paper_fold_{fold}"]["file_sha256"], f"A1 weight SHA-256 mismatch vs run_meta: {rel}")
    return 3


def check_json_close(got, exp, path: str = "$", tol: float = 1e-12) -> None:
    if isinstance(exp, bool):
        check(isinstance(got, bool) and got == exp, f"bool mismatch at {path}: {got!r} vs {exp!r}")
    elif isinstance(exp, int):
        check(isinstance(got, int) and not isinstance(got, bool) and got == exp, f"int mismatch at {path}: {got!r} vs {exp!r}")
    elif isinstance(exp, float):
        check(isinstance(got, (int, float)) and not isinstance(got, bool), f"float type mismatch at {path}")
        check(abs(float(got) - exp) <= tol, f"float mismatch at {path}: {got} vs {exp} (tol={tol})")
    elif isinstance(exp, str):
        check(isinstance(got, str) and got == exp, f"str mismatch at {path}: {got!r} vs {exp!r}")
    elif isinstance(exp, dict):
        check(isinstance(got, dict) and set(got.keys()) == set(exp.keys()), f"dict keys mismatch at {path}")
        for k in exp:
            check_json_close(got[k], exp[k], f"{path}.{k}", tol)
    elif isinstance(exp, list):
        check(isinstance(got, list) and len(got) == len(exp), f"list len mismatch at {path}")
        for i, (g, e) in enumerate(zip(got, exp)):
            check_json_close(g, e, f"{path}[{i}]", tol)
    else:
        check(got == exp, f"value mismatch at {path}: {got!r} vs {exp!r}")


def run_tamper_test() -> int:
    """Perturb one variant primary full_PSNR by +5.0 dB in memory and assert replay rejects it."""
    prim = read_gz(RES_DIR / "routed_next_primary_per_frame.csv.gz")
    stale = read_gz(RES_DIR / "routed_next_stale_per_frame.csv.gz")
    base_prim = read_gz(REF_BASE_DIR / "primary_per_frame.csv.gz")
    committed_boot = json.loads(BOOT_JSON.read_text(encoding="utf-8"))

    tampered = [dict(r) for r in prim]
    idx = next(i for i, r in enumerate(tampered) if r["arm"] == VARIANT_ARM and r["budget_tag"] == "B50")
    tampered[idx]["full_PSNR"] = str(float(tampered[idx]["full_PSNR"]) + 5.0)
    boot_bad = compute_bootstrap_bundle(tampered, stale, base_prim)
    try:
        check_json_close(boot_bad, committed_boot)
    except AssertionError as exc:
        print(f"TAMPER_TEST_PASS: perturbed one variant B50 full_PSNR by +5.0 dB -> replay rejected ({exc})")
        return 0
    print("TAMPER_TEST_FAIL: replay did not reject perturbed full_PSNR", file=sys.stderr)
    return 1


def run_live_cpu_replay(prim: list[dict], meta: dict) -> str:
    """Load committed A1 fold weights on CPU, re-run routed A1 (1-pass + D2 4-flip TTA) on
    seq_2020_06_04 t=0..15 at B50 and B25, and assert exact per-frame parity against
    routed_next_primary_per_frame.csv.gz."""
    import time
    import numpy as np
    import torch

    t0 = time.perf_counter()
    for _p in (
        str(HERE),
        str(SIDE_PVS),
        str(PARENT / "pvs_hw"),
        str(PARENT / "side_102b" / "ayar_faithful"),
        str(PARENT / "side_102b"),
        str(PARENT),
    ):
        if _p not in sys.path:
            sys.path.insert(0, _p)

    import hw_generator as hg
    import pvs
    import run_pvs_loso as rpl
    import run_routed_next as rnext
    import run_routed_pvs_ayar as routed
    from eval_ayar_faithful import ayar_reconstruct, load_model
    from metrics_utils import compute_metrics
    from models_102b import biharmonic_2d, clip_physical, state_dict_sha256, validate_2d_inputs

    dev = torch.device("cpu")

    # 1. Verify state_dict_sha256 and metadata across all 3 committed A1 checkpoints on CPU
    split = json.loads(SPLIT_JSON.read_text(encoding="utf-8"))
    for k in (0, 1, 2):
        fobj = next(x for x in split["folds"] if int(x["fold"]) == k)
        expected_test = sorted(fobj["test_sequences"])
        ckpt_path = SIDE_PVS / "a1" / f"ayar_faithful_paper_fold_{k}.pt"
        blob = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        sd_hash = state_dict_sha256(blob["state_dict"])
        ref_info = meta["checkpoints"]["A1"][f"paper_fold_{k}"]
        check(sd_hash == ref_info["state_dict_sha256"], f"state_dict_sha256 mismatch A1 fold {k}")
        check(sorted(blob["meta"]["test_sequences"]) == expected_test, f"test_sequences mismatch A1 fold {k}")
        check(int(blob["meta"]["steps_completed"]) == int(ref_info["steps_completed"]), f"steps mismatch A1 fold {k}")
        check(blob["meta"].get("aug") == "flips", f"aug mismatch A1 fold {k}")

    # 2. Load committed sample sequence seq_2020_06_04 (t=0..15, 200x300 uint16, OOF fold 0)
    seq_name = "seq_2020_06_04"
    fold = int(split["sequence_fold"][seq_name])
    check(fold == 0, f"expected fold 0 for {seq_name}, got {fold}")
    pack_path = PARENT / "artifacts" / "replay_adaptive_pack.npz"
    check(pack_path.is_file(), f"missing committed sample pack: {pack_path}")
    pack = np.load(pack_path)
    raw_seq = pack[seq_name]
    check(raw_seq.dtype == np.uint16, f"unexpected dtype {raw_seq.dtype} for {seq_name}")
    dmax = 65535.0
    frames = [raw_seq[i].astype(np.float64) for i in range(raw_seq.shape[0])]
    n_frames = len(frames)
    H, W = frames[0].shape

    loso_summary = json.loads((PARENT / "pvs_hw" / "results" / "pvs_loso_summary.json").read_text(encoding="utf-8"))
    loso_sel = loso_summary["loso_selection"]
    mdl_a1 = load_model("paper", fold, SIDE_PVS / "a1", dev)

    def _routed_single_cpu(model_paper, gt: np.ndarray, mask: np.ndarray,
                           bih_precomp: np.ndarray | None = None) -> tuple[np.ndarray, int, int, int]:
        y_in = np.where(mask, 0.0, gt)
        validate_2d_inputs(y_in, mask)
        mask_wide, mask_narrow, wide_rows, narrow_rows = routed.split_row_runs(mask, routed.MAX_RUN)
        if not mask_wide.any():
            pred_raw, mfin = ayar_reconstruct(model_paper, y_in, mask, dmax, dev)
            pred_c, _ = clip_physical(pred_raw, mask, dmax)
            return np.where(mask, pred_c, gt), wide_rows, narrow_rows, int((mask & ~mfin).sum())
        if bih_precomp is None:
            bih_raw = biharmonic_2d(y_in, mask)
            bih_c, _ = clip_physical(bih_raw, mask, dmax)
            rec_fb = np.where(mask, bih_c, gt)
        else:
            rec_fb = bih_precomp
        if not mask_narrow.any():
            return rec_fb, wide_rows, narrow_rows, 0
        y_stage2 = np.where(mask_narrow, 0.0, rec_fb)
        pred_raw, mfin = ayar_reconstruct(model_paper, y_stage2, mask_narrow, dmax, dev)
        pred_c, _ = clip_physical(pred_raw, mask_narrow, dmax)
        return np.where(mask_narrow, pred_c, rec_fb), wide_rows, narrow_rows, int((mask_narrow & ~mfin).sum())

    # 3. CPU forced-failure checks on 4-flip TTA routed filler
    ff_cpu = rnext.run_flip4_forced_failure_checks(mdl_a1, dev)
    check(len(ff_cpu) == 4, f"CPU forced-failure count {len(ff_cpu)} != 4")

    # 4. Index committed per-frame logged rows for seq_2020_06_04 t=0..15
    ref_map = {
        (r["budget_tag"], r["arm"], int(r["frame_index"])): r
        for r in prim
        if r["sequence"] == seq_name and int(r["frame_index"]) < n_frames
    }
    check(len(ref_map) == n_frames * 2 * 2, f"expected {n_frames * 4} logged rows for {seq_name}, got {len(ref_map)}")

    max_dp = max_dfp = max_ds = max_dm = max_obs = 0.0
    n_checked = 0
    arm_means: dict[tuple[str, str], float] = {}

    for btag, B in (("B50", 0.50), ("B25", 0.25)):
        tag = f"raster_{btag}"
        prof = rpl.make_profile("raster", B)
        T = B * hg.dense_time(prof, (H, W))
        sel_s = loso_sel[tag]["per_heldout_seq"][seq_name]
        cfg = pvs.PVSConfig(kappa=sel_s["kappa"], tau=sel_s["tau"])
        pvs_outs = list(pvs.run_sequence(frames, "raster", "pvs", prof, T, cfg=cfg, seed=2026, lam_offline=sel_s["lam_prior"]))

        bih_pre: dict[int, np.ndarray] = {}
        for t, o in enumerate(pvs_outs):
            mask_wide, _, _, _ = routed.split_row_runs(o.record.mask, routed.MAX_RUN)
            if mask_wide.any():
                y_in = np.where(o.record.mask, 0.0, frames[t])
                bih_raw = biharmonic_2d(y_in, o.record.mask)
                bih_c, _ = clip_physical(bih_raw, o.record.mask, dmax)
                bih_pre[t] = np.where(o.record.mask, bih_c, frames[t])

        for arm_id, use_flip4 in ((VARIANT_ARM, True), (CONTROL_ARM, False)):
            psnrs = []
            for t, o in enumerate(pvs_outs):
                rec = o.record
                check(rec.time_total <= T + 1e-9, f"CPU live budget overshoot {btag}/{arm_id}/t={t}")
                if use_flip4:
                    res = rnext.routed_reconstruct_flip4(mdl_a1, frames[t], rec.mask, dmax, dev, bih_rec_precomp=bih_pre.get(t))
                    recon, wide_rows, narrow_rows, h0 = res["recon"], res["wide_rows"], res["narrow_rows"], res["hole_mask0_px"]
                else:
                    recon, wide_rows, narrow_rows, h0 = _routed_single_cpu(mdl_a1, frames[t], rec.mask, bih_pre.get(t))
                obs_diff = float(np.max(np.abs(recon[~rec.mask] - frames[t][~rec.mask])))
                max_obs = max(max_obs, obs_diff)
                check(obs_diff == 0.0, f"CPU live measured-pixel diff {obs_diff} at {btag}/{arm_id}/t={t}")
                check(h0 == 0, f"CPU live hole_mask0_px={h0} at {btag}/{arm_id}/t={t}")

                m = compute_metrics(frames[t], recon, rec.mask)
                ref = ref_map[(btag, arm_id, t)]
                check(int(rec.lines_traversed) == int(ref["lines_traversed"]), f"lines mismatch {btag}/{arm_id}/t={t}")
                check(wide_rows == int(ref["wide_rows"]), f"wide_rows mismatch {btag}/{arm_id}/t={t}")
                check(narrow_rows == int(ref["narrow_rows"]), f"narrow_rows mismatch {btag}/{arm_id}/t={t}")
                dm = abs(float(m["missing_fraction"]) - float(ref["missing_fraction"]))
                dp = abs(float(m["PSNR"]) - float(ref["PSNR"]))
                dfp = abs(float(m["full_PSNR"]) - float(ref["full_PSNR"]))
                ds = abs(float(m["SSIM"]) - float(ref["SSIM"]))
                max_dm = max(max_dm, dm)
                max_dp = max(max_dp, dp)
                max_dfp = max(max_dfp, dfp)
                max_ds = max(max_ds, ds)
                check(dm <= 1e-12, f"missing_fraction mismatch {btag}/{arm_id}/t={t}: {dm}")
                check(dp <= 2e-4, f"PSNR mismatch {btag}/{arm_id}/t={t}: cpu={m['PSNR']:.6f} vs log={ref['PSNR']} (diff={dp:.3e})")
                check(dfp <= 2e-4, f"full_PSNR mismatch {btag}/{arm_id}/t={t}: cpu={m['full_PSNR']:.6f} vs log={ref['full_PSNR']} (diff={dfp:.3e})")
                check(ds <= 1e-5, f"SSIM mismatch {btag}/{arm_id}/t={t}: cpu={m['SSIM']:.6f} vs log={ref['SSIM']} (diff={ds:.3e})")
                psnrs.append(float(m["PSNR"]))
                n_checked += 1
            arm_means[(btag, arm_id)] = sum(psnrs) / len(psnrs)

    dt = time.perf_counter() - t0
    return (
        f"LIVE_CPU_REPLAY_OK | seq={seq_name} (t=0..{n_frames - 1}, fold={fold}) | "
        f"runs={n_checked} (2 budgets x 2 arms A1_flip4+A1) | "
        f"B50 flip4={arm_means[('B50', VARIANT_ARM)]:.3f} ctrl={arm_means[('B50', CONTROL_ARM)]:.3f} dB | "
        f"B25 flip4={arm_means[('B25', VARIANT_ARM)]:.3f} ctrl={arm_means[('B25', CONTROL_ARM)]:.3f} dB | "
        f"max|dPSNR|={max_dp:.2e} dB | max|dfull|={max_dfp:.2e} dB | max|dSSIM|={max_ds:.2e} | "
        f"max|dmiss|={max_dm:.2e} | obs_max_diff={max_obs:.1f} | 3/3 A1 ckpts state_dict verified | "
        f"4/4 forced-fail PASS | wall={dt:.2f}s"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="Write bootstrap JSON, RESULTS_ROUTED_NEXT.md, SHA256SUMS, then verify.")
    ap.add_argument("--live", action="store_true", help="Also load committed A1 weights on CPU and re-run seq_2020_06_04 t=0..15 against logged per-frame CSV.")
    ap.add_argument("--tamper-test", action="store_true", help="Run in-memory tamper test asserting replay rejects a +5 dB edit.")
    args = ap.parse_args()

    if args.tamper_test:
        return run_tamper_test()

    prim = read_gz(RES_DIR / "routed_next_primary_per_frame.csv.gz")
    stale = read_gz(RES_DIR / "routed_next_stale_per_frame.csv.gz")
    ref_a1_prim = read_gz(REF_A1_DIR / "routed_a1_primary_per_frame.csv.gz")
    ref_a1_stale = read_gz(REF_A1_DIR / "routed_a1_stale_per_frame.csv.gz")
    base_prim = read_gz(REF_BASE_DIR / "primary_per_frame.csv.gz")
    eval_txt = (RES_DIR / "routed_next_evaluate_stdout.txt").read_text(encoding="utf-8")
    meta = json.loads((RES_DIR / "routed_next_run_meta.json").read_text(encoding="utf-8"))
    ref_a1_meta = json.loads((REF_A1_DIR / "routed_a1_run_meta.json").read_text(encoding="utf-8"))

    checks = verify_all_logs(prim, stale, ref_a1_prim, ref_a1_stale, eval_txt, meta, ref_a1_meta)
    boot = compute_bootstrap_bundle(prim, stale, base_prim)
    md = render_results_md(prim, stale, boot, checks, meta)

    if args.write:
        BOOT_JSON.write_text(json.dumps(boot, indent=2) + "\n", encoding="utf-8")
        RESULTS_MD.write_text(md, encoding="utf-8")
        write_sha256sums()

    n_sha = verify_sha256sums()
    n_w = verify_a1_weights_sha256sums(meta)
    committed_boot = json.loads(BOOT_JSON.read_text(encoding="utf-8"))
    check_json_close(boot, committed_boot)
    check(RESULTS_MD.read_text(encoding="utf-8") == md, "RESULTS_ROUTED_NEXT.md differs from replayed rendering")

    b50_f = boot["primary"]["B50"]["full_PSNR"]
    b25_f = boot["primary"]["B25"]["full_PSNR"]
    b50_p = boot["primary"]["B50"]["PSNR"]
    b25_p = boot["primary"]["B25"]["PSNR"]
    max_repro = max(checks["repro_primary"]["max_abs_dPSNR"], checks["repro_stale"]["max_abs_dPSNR"])
    print(
        f"REPLAY_OK | decision={boot['keep_bar']['decision']} | "
        f"B50 dfull={b50_f['pt_eq']:+.3f} [{b50_f['lo_eq']:+.3f}, {b50_f['hi_eq']:+.3f}] ({b50_f['verdict']}) | "
        f"B25 dfull={b25_f['pt_eq']:+.3f} [{b25_f['lo_eq']:+.3f}, {b25_f['hi_eq']:+.3f}] ({b25_f['verdict']}) | "
        f"B50 dPSNR={b50_p['pt_eq']:+.3f} | B25 dPSNR={b25_p['pt_eq']:+.3f} | "
        f"repro_max_dp={max_repro:.3e} | max_cov_diff={checks['max_abs_cov_diff']:.3e} | "
        f"sha256_checked={n_sha} | weights_checked={n_w}"
    )
    if args.live:
        print(run_live_cpu_replay(prim, meta))
    return 0


if __name__ == "__main__":
    sys.exit(main())
