#!/usr/bin/env python3
"""
replay_pvs_vs_ayar.py - Pure-stdlib verification and RESULTS.md generator for Side Study 1.2
(Line-Skip PVS vs Ayar et al. 2025 Partial-CNN).

Runs with Python >= 3.9 stdlib only (verified under `env -i PATH=/usr/bin:/bin /usr/bin/python3 -O`).
Usage:
  python3 spikes/1.2-epfl-inpainting/side_102_pvs_vs_ayar/replay_pvs_vs_ayar.py          # verify + print REPLAY_OK
  python3 spikes/1.2-epfl-inpainting/side_102_pvs_vs_ayar/replay_pvs_vs_ayar.py --write  # regenerate RESULTS.md & SHA256SUMS, then verify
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
PARENT = HERE.parent
RES_DIR = HERE / "results"
RESULTS_MD = HERE / "RESULTS.md"
SHA_FILE = HERE / "SHA256SUMS"
SPLIT_JSON = PARENT / "drunet_fwsp_k3" / "k3_split_manifest.json"
LOSO_CSV = PARENT / "pvs_hw" / "results" / "loso_per_frame.csv.gz"
PREREG_MD = HERE / "PREREG.md"

PRIMARY_SEQS = ["seq_2020_06_04", "seq_2020_06_05", "seq_2020_06_09_11", "seq_2020_06_16_17"]
PRIMARY_COUNTS = {"seq_2020_06_04": 43, "seq_2020_06_05": 21, "seq_2020_06_09_11": 270, "seq_2020_06_16_17": 57}
STALE_SEQS = ["seq_gwy_0xx_1", "seq_gwy_0xx_2", "seq_gwy_xx_256"]
STALE_COUNTS = {"seq_gwy_0xx_1": 80, "seq_gwy_0xx_2": 46, "seq_gwy_xx_256": 27}
BUDGETS = ["B50", "B25"]

PRIMARY_ARMS = [
    "pvs_shipped",
    "pvs_spatial",
    "pvs_rows__bridge_allobs",
    "pvs_rows__biharmonic",
    "pvs_rows__ayar_paper",
    "pvs_rows__ayar_10recipe",
    "pvs_closedloop__ayar_paper",
    "uniform__bridge",
    "uniform__biharmonic",
    "uniform__ayar_paper",
    "uniform__ayar_10recipe",
]
ORG_ARMS = ["org_default__biharmonic", "org_default__ayar_paper", "org_default__ayar_10recipe"]
STALE_ARMS = [
    "pvs_shipped",
    "pvs_rows__bridge_allobs",
    "pvs_rows__biharmonic",
    "pvs_rows__ayar_paper",
    "pvs_rows__ayar_10recipe",
    "uniform__bridge",
    "uniform__biharmonic",
    "uniform__ayar_paper",
    "uniform__ayar_10recipe",
]

# Pre-registered pairwise comparisons (PREREG.md Section 6)
PAIRS = [
    ("pvs_shipped", "uniform__ayar_paper", "End-to-end: PVS vs equal-time uniform + Ayar row a"),
    ("pvs_shipped", "uniform__ayar_10recipe", "End-to-end: PVS vs equal-time uniform + Ayar row b"),
    ("pvs_shipped", "uniform__biharmonic", "End-to-end: PVS vs equal-time uniform + biharmonic"),
    ("pvs_rows__ayar_paper", "pvs_shipped", "Filler swap on PVS rows: Ayar row a vs PVS shipped fill"),
    ("pvs_rows__ayar_10recipe", "pvs_shipped", "Filler swap on PVS rows: Ayar row b vs PVS shipped fill"),
    ("pvs_rows__ayar_paper", "pvs_rows__bridge_allobs", "Audit-controlled filler swap on PVS rows (both all ~mask)"),
    ("pvs_rows__ayar_paper", "pvs_rows__biharmonic", "Filler on PVS rows: Ayar row a vs biharmonic"),
    ("pvs_rows__ayar_paper", "uniform__ayar_paper", "Row choice (PVS vs uniform), holding Ayar row a fixed"),
    ("pvs_rows__ayar_10recipe", "uniform__ayar_10recipe", "Row choice (PVS vs uniform), holding Ayar row b fixed"),
    ("pvs_rows__biharmonic", "uniform__biharmonic", "Row choice (PVS vs uniform), holding biharmonic fixed"),
    ("uniform__ayar_paper", "uniform__biharmonic", "Filler on uniform rows: Ayar row a vs biharmonic"),
    ("uniform__ayar_10recipe", "uniform__biharmonic", "Filler on uniform rows: Ayar row b vs biharmonic"),
    ("pvs_closedloop__ayar_paper", "pvs_rows__ayar_paper", "Prior feedback: closed-loop Ayar prior vs PVS bridge prior"),
    ("pvs_closedloop__ayar_paper", "pvs_shipped", "Full hybrid (closed-loop PVS+Ayar row a) vs shipped PVS"),
]

ROUTED_ARM = "pvs_rows__ayar_paper_routed_bih"
ROUTED_COMPARE_ARMS = [
    ROUTED_ARM,
    "pvs_shipped",
    "pvs_rows__ayar_paper",
    "pvs_rows__ayar_10recipe",
    "pvs_rows__biharmonic",
    "pvs_rows__bridge_allobs",
]
ROUTED_PAIRS = [
    (ROUTED_ARM, "pvs_shipped", "KEEP-BAR comparison: routed Ayar+biharmonic vs shipped PVS"),
    (ROUTED_ARM, "pvs_rows__ayar_paper", "Routing effect: routed vs unrouted Ayar paper on identical PVS masks"),
    (ROUTED_ARM, "pvs_rows__ayar_10recipe", "Routed Ayar paper + biharmonic vs single-model Ayar 10recipe"),
    (ROUTED_ARM, "pvs_rows__biharmonic", "Value of Ayar paper on L<=3 runs vs biharmonic everywhere"),
    (ROUTED_ARM, "pvs_rows__bridge_allobs", "Audit-controlled comparison on identical ~rec.mask"),
]

N_BOOT = 10_000
BOOT_SEED = 20261217

PINNED_REL = [
    "PREREG.md",
    "PREREG_ROUTED.md",
    "results/primary_per_frame.csv.gz",
    "results/org_default_per_frame.csv.gz",
    "results/stale_per_frame.csv.gz",
    "results/evaluate_stdout.txt",
    "results/run_meta.json",
    "results/forced_failure.json",
    "results/routed_primary_per_frame.csv.gz",
    "results/routed_stale_per_frame.csv.gz",
    "results/routed_evaluate_stdout.txt",
    "results/routed_run_meta.json",
    "results/routed_forced_failure.json",
    "../drunet_fwsp_k3/k3_split_manifest.json",
    "../pvs_hw/results/loso_per_frame.csv.gz",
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
    return sum(vals) / len(vals)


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


def seq_bootstrap_pair(rows_a: list[dict], rows_b: list[dict], seqs: list[str], col: str):
    """Paired sequence bootstrap (PREREG.md Section 6): equal-sequence primary + frame-pooled sensitivity."""
    b_map = {(r["sequence"], int(r["frame_index"])): float(r[col]) for r in rows_b}
    check(len(b_map) == len(rows_a), f"unpaired lengths {len(rows_a)} vs {len(rows_b)}")

    per_seq_deltas: dict[str, list[float]] = {s: [] for s in seqs}
    wins_frames = 0
    for r in rows_a:
        k = (r["sequence"], int(r["frame_index"]))
        check(k in b_map, f"missing paired key {k}")
        d = float(r[col]) - b_map[k]
        check(math.isfinite(d), f"non-finite diff at {k}")
        per_seq_deltas[r["sequence"]].append(d)
        if d > 0.0:
            wins_frames += 1

    seq_means = [mean(per_seq_deltas[s]) for s in seqs]
    seq_sums = [sum(per_seq_deltas[s]) for s in seqs]
    seq_cnts = [len(per_seq_deltas[s]) for s in seqs]

    pt_eq = mean(seq_means)
    pt_pool = sum(seq_sums) / sum(seq_cnts)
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
        "n_frames": sum(seq_cnts),
        "per_seq": {s: m for s, m in zip(seqs, seq_means)},
    }


def md_table(header: list[str], rows: list[list[str]], align_left_cols: int = 1) -> str:
    align = ["---"] * align_left_cols + ["---:"] * (len(header) - align_left_cols)
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(align) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def parse_evaluate_stdout(txt: str) -> dict[str, dict[str, float]]:
    """Parse pooled PSNR and full_PSNR printed by unmodified evaluate.py for each section."""
    sections = {}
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


def verify_raw_logs(prim: list[dict], org: list[dict], stale: list[dict], eval_txt: str, meta: dict) -> dict:
    # 1. Exact row counts & 0 over-budget on equal-time arms
    check(len(prim) == 391 * len(PRIMARY_ARMS) * 2, f"primary rows={len(prim)}")
    check(len(org) == 391 * len(ORG_ARMS) * 2, f"org_default rows={len(org)}")
    check(len(stale) == 153 * len(STALE_ARMS) * 2, f"stale rows={len(stale)}")
    for r in prim + stale:
        check(int(r["over_budget"]) == 0, f"over_budget row: {r['dataset']}/{r['budget_tag']}/{r['arm']}/{r['sequence']}/{r['frame_index']}")
        check(float(r["time_total"]) <= float(r["time_budget"]) + 1e-9, f"time > budget in {r['arm']}")

    # 2. Verify PVS anchor directly against pvs_hw/results/loso_per_frame.csv.gz
    loso = read_gz(LOSO_CSV)
    ref = {}
    for r in loso:
        if r["kind"] == "raster" and r["method"] in ("pvs", "uniform"):
            btag = "B50" if float(r["budget_frac"]) > 0.4 else "B25"
            arm = "pvs_shipped" if r["method"] == "pvs" else "uniform__bridge"
            ref[(btag, arm, r["sequence"], int(r["frame_index"]))] = r
    max_dp = 0.0
    max_df = 0.0
    n_anc = 0
    for r in prim:
        if r["arm"] in ("pvs_shipped", "uniform__bridge"):
            k = (r["budget_tag"], r["arm"], r["sequence"], int(r["frame_index"]))
            check(k in ref, f"missing anchor {k}")
            rr = ref[k]
            check(int(r["lines_traversed"]) == int(rr["lines_traversed"]), f"lines mismatch at {k}")
            max_dp = max(max_dp, abs(float(r["PSNR"]) - float(rr["PSNR"])))
            max_df = max(max_df, abs(float(r["full_PSNR"]) - float(rr["full_PSNR"])))
            n_anc += 1
    check(n_anc == 391 * 4, f"anchor n={n_anc}")
    check(max_dp < 1e-5 and max_df < 1e-5, f"anchor diff dp={max_dp} df={max_df}")

    # 3. Verify every verbatim evaluate.py stdout pooled PSNR/full_PSNR matches raw CSV
    parsed = parse_evaluate_stdout(eval_txt)
    grouped: dict[str, list[dict]] = {}
    for r in prim + org + stale:
        grouped.setdefault(f"{r['dataset']}_{r['budget_tag']}_{r['arm']}_all", []).append(r)
    for key, rows in grouped.items():
        check(key in parsed, f"missing evaluate_stdout section {key}")
        sec = parsed[key]
        check(sec["n"] == len(rows), f"stdout count mismatch in {key}: {sec['n']} vs {len(rows)}")
        p_psnr = pooled_mean(rows, "PSNR")
        p_fpsnr = pooled_mean(rows, "full_PSNR")
        check(abs(sec["PSNR"] - p_psnr) < 0.02, f"stdout PSNR mismatch {key}: {sec['PSNR']} vs {p_psnr:.4f}")
        check(abs(sec["full_PSNR"] - p_fpsnr) < 0.02, f"stdout full_PSNR mismatch {key}: {sec['full_PSNR']} vs {p_fpsnr:.4f}")

    # Also verify nr0 sections for org_default
    org_grp: dict[str, list[dict]] = {}
    for r in org:
        org_grp.setdefault(f"{r['dataset']}_{r['budget_tag']}_{r['arm']}_norow0", []).append(r)
    for key, rows in org_grp.items():
        check(key in parsed, f"missing evaluate_stdout section {key}")
        sec = parsed[key]
        check(sec["n"] == len(rows), f"stdout nr0 count mismatch {key}")
        check(abs(sec["PSNR"] - pooled_mean(rows, "nr0_PSNR")) < 0.02, f"stdout nr0 PSNR mismatch {key}")

    # 4. Verify split manifest & zero leakage metadata
    split = json.loads(SPLIT_JSON.read_text(encoding="utf-8"))
    for k, fobj in enumerate(split["folds"]):
        for mode in ("paper", "10recipe"):
            ci = meta["checkpoints"][f"{mode}_fold_{k}"]
            check(sorted(ci["test_sequences"]) == sorted(fobj["test_sequences"]), f"ckpt test_sequences mismatch {mode} fold {k}")

    return {"n_anchor": n_anc, "max_abs_dPSNR": max_dp, "max_abs_dfull_PSNR": max_df, "n_stdout_sections": len(parsed)}


def verify_routed_logs(
    r_prim: list[dict],
    r_stale: list[dict],
    r_eval_txt: str,
    r_meta: dict,
    prim: list[dict],
    stale: list[dict],
    base_meta: dict,
) -> dict:
    check(len(r_prim) == 391 * 2, f"routed primary rows={len(r_prim)}")
    check(len(r_stale) == 153 * 2, f"routed stale rows={len(r_stale)}")
    for r in r_prim + r_stale:
        check(r["arm"] == ROUTED_ARM, f"unexpected routed arm {r['arm']}")
        check(int(r["over_budget"]) == 0, f"over_budget in routed {r['dataset']}/{r['budget_tag']}/{r['sequence']}")
        check(float(r["time_total"]) <= float(r["time_budget"]) + 1e-9, "routed time > budget")

    # Mask parity vs pvs_shipped + exact B50 identity vs pvs_rows__ayar_paper
    def _check_parity(r_rows, base_rows, tag):
        ref_pvs = {(r["budget_tag"], r["sequence"], int(r["frame_index"])): r for r in base_rows if r["arm"] == "pvs_shipped"}
        ref_ayp = {(r["budget_tag"], r["sequence"], int(r["frame_index"])): r for r in base_rows if r["arm"] == "pvs_rows__ayar_paper"}
        max_dp = 0.0
        max_df = 0.0
        for r in r_rows:
            k = (r["budget_tag"], r["sequence"], int(r["frame_index"]))
            rp = ref_pvs[k]
            check(int(r["lines_traversed"]) == int(rp["lines_traversed"]), f"routed mask lines mismatch {tag}/{k}")
            check(abs(float(r["missing_fraction"]) - float(rp["missing_fraction"])) < 1e-12, f"routed miss_frac mismatch {tag}/{k}")
            if r["budget_tag"] == "B50":
                check(int(r["wide_rows"]) == 0, f"routed B50 non-zero wide_rows at {tag}/{k}")
                ra = ref_ayp[k]
                max_dp = max(max_dp, abs(float(r["PSNR"]) - float(ra["PSNR"])))
                max_df = max(max_df, abs(float(r["full_PSNR"]) - float(ra["full_PSNR"])))
        check(max_dp < 1e-5 and max_df < 1e-5, f"routed B50 identity diff {tag}: dp={max_dp} df={max_df}")
        return max_dp, max_df

    p_dp, p_df = _check_parity(r_prim, prim, "primary")
    s_dp, s_df = _check_parity(r_stale, stale, "stale")

    # Verbatim routed evaluate_stdout check
    parsed = parse_evaluate_stdout(r_eval_txt)
    grouped: dict[str, list[dict]] = {}
    for r in r_prim + r_stale:
        grouped.setdefault(f"{r['dataset']}_{r['budget_tag']}_{r['arm']}_all", []).append(r)
    check(len(parsed) == 4, f"routed stdout sections={len(parsed)}")
    for key, rows in grouped.items():
        check(key in parsed, f"missing routed stdout {key}")
        sec = parsed[key]
        check(sec["n"] == len(rows), f"routed stdout n mismatch {key}")
        check(abs(sec["PSNR"] - pooled_mean(rows, "PSNR")) < 0.02, f"routed stdout PSNR mismatch {key}")
        check(abs(sec["full_PSNR"] - pooled_mean(rows, "full_PSNR")) < 0.02, f"routed stdout full_PSNR mismatch {key}")

    # Checkpoint parity vs base run_meta
    for k in (0, 1, 2):
        check(
            r_meta["checkpoints"][f"paper_fold_{k}"]["state_dict_sha256"]
            == base_meta["checkpoints"][f"paper_fold_{k}"]["state_dict_sha256"],
            f"routed ckpt sha mismatch fold {k}",
        )
    return {
        "n_routed_primary": len(r_prim),
        "n_routed_stale": len(r_stale),
        "max_b50_dPSNR": max(p_dp, s_dp),
        "max_b50_dfull_PSNR": max(p_df, s_df),
        "n_routed_stdout": len(parsed),
    }


def build_routed_blocks(
    r_prim: list[dict],
    r_stale: list[dict],
    r_meta: dict,
    r_stats: dict,
    prim: list[dict],
    stale: list[dict],
) -> dict[str, str]:
    blocks: dict[str, str] = {}
    all_prim = prim + r_prim
    all_stale = stale + r_stale

    def _f(rows, btag, arm):
        return [r for r in rows if r["budget_tag"] == btag and r["arm"] == arm]

    # 1. Pre-registered KEEP BAR evaluation (PREREG_ROUTED.md §4.1)
    kb50 = seq_bootstrap_pair(_f(all_prim, "B50", ROUTED_ARM), _f(all_prim, "B50", "pvs_shipped"), PRIMARY_SEQS, "PSNR")
    kb25 = seq_bootstrap_pair(_f(all_prim, "B25", ROUTED_ARM), _f(all_prim, "B25", "pvs_shipped"), PRIMARY_SEQS, "PSNR")
    kb50_f = seq_bootstrap_pair(_f(all_prim, "B50", ROUTED_ARM), _f(all_prim, "B50", "pvs_shipped"), PRIMARY_SEQS, "full_PSNR")
    kb25_f = seq_bootstrap_pair(_f(all_prim, "B25", ROUTED_ARM), _f(all_prim, "B25", "pvs_shipped"), PRIMARY_SEQS, "full_PSNR")
    pass_b50 = kb50["lo_eq"] > 0.0
    pass_b25 = kb25["lo_eq"] > 0.0
    kb_overall = "PASS (MET AT BOTH BUDGETS)" if (pass_b50 and pass_b25) else "FAIL (NOT MET AT BOTH BUDGETS)"
    blocks["routed_keep_bar"] = "\n".join([
        f"- **Pre-registered Keep Bar (`PREREG_ROUTED.md` §4.1, `development`):** **`{kb_overall}`** (requires 95% 4-sequence bootstrap CI lower bound `> 0` for `{ROUTED_ARM} - pvs_shipped` on missing-pixel `PSNR` at both `B50` and `B25`).",
        f"  - **`B50` (`T=100.0`):** `ΔPSNR = {kb50['pt_eq']:+.3f} dB`, 95% 4-seq CI `[{kb50['lo_eq']:+.3f}, {kb50['hi_eq']:+.3f}]` → **{'PASS' if pass_b50 else 'FAIL'}** (`{kb50['seqs_pos']}/4` seqs, `{kb50['wins_frames']}/391` frames; pooled `{kb50['pt_pool']:+.3f} [{kb50['lo_pool']:+.3f}, {kb50['hi_pool']:+.3f}]`; `Δfull_PSNR = {kb50_f['pt_eq']:+.3f} [{kb50_f['lo_eq']:+.3f}, {kb50_f['hi_eq']:+.3f}]`).",
        f"  - **`B25` (`T=50.0`):** `ΔPSNR = {kb25['pt_eq']:+.3f} dB`, 95% 4-seq CI `[{kb25['lo_eq']:+.3f}, {kb25['hi_eq']:+.3f}]` → **{'PASS' if pass_b25 else 'FAIL'}** (`{kb25['seqs_pos']}/4` seqs, `{kb25['wins_frames']}/391` frames; pooled `{kb25['pt_pool']:+.3f} [{kb25['lo_pool']:+.3f}, {kb25['hi_pool']:+.3f}]`; `Δfull_PSNR = {kb25_f['pt_eq']:+.3f} [{kb25_f['lo_eq']:+.3f}, {kb25_f['hi_eq']:+.3f}]`).",
        f"  - **B25 per-sequence `ΔPSNR` (`routed - pvs_shipped`):** "
        + ", ".join(f"`{s}` `{kb25['per_seq'][s]:+.3f} dB`" for s in PRIMARY_SEQS) + ".",
    ])

    # 2. Routed comparison summary tables (B50 and B25)
    for btag in BUDGETS:
        trows = []
        for arm in ROUTED_COMPARE_ARMS:
            rs = _f(all_prim, btag, arm)
            wf = f"{mean([float(r['wide_frac']) for r in rs]) * 100:.2f}%" if arm == ROUTED_ARM else "n/a"
            nf = f"{mean([float(r['narrow_frac']) for r in rs]) * 100:.2f}%" if arm == ROUTED_ARM else "n/a"
            trows.append([
                f"`{arm}`",
                f"{seq_mean(rs, PRIMARY_SEQS, 'PSNR'):.3f}",
                f"{pooled_mean(rs, 'PSNR'):.3f}",
                f"{seq_mean(rs, PRIMARY_SEQS, 'full_PSNR'):.3f}",
                f"{pooled_mean(rs, 'full_PSNR'):.3f}",
                f"{seq_mean(rs, PRIMARY_SEQS, 'SSIM'):.4f}",
                wf,
                nf,
                str(sum(int(r["hole_mask0_px"]) for r in rs)),
                f"{median([float(r['fill_ms']) for r in rs]):.1f}",
            ])
        blocks[f"routed_summary_{btag}"] = md_table(
            [
                "Arm (`development`, identical PVS rows)",
                "PSNR mean4",
                "PSNR pool391",
                "full_PSNR mean4",
                "full_PSNR pool391",
                "SSIM mean4",
                "Wide (L>=4)%",
                "Narrow (L<=3)%",
                "No-sup px",
                "Fill med ms",
            ],
            trows,
        )

    # 3. Per-sequence breakdown for routed arm vs PVS baselines (B50 & B25)
    for btag in BUDGETS:
        trows = []
        for arm in ROUTED_COMPARE_ARMS:
            rs = _f(all_prim, btag, arm)
            cells = [f"`{arm}`"]
            for s in PRIMARY_SEQS:
                sub = [r for r in rs if r["sequence"] == s]
                cells.append(f"{pooled_mean(sub, 'PSNR'):.3f} / {pooled_mean(sub, 'full_PSNR'):.3f}")
            trows.append(cells)
        blocks[f"routed_per_seq_{btag}"] = md_table(
            [
                "Arm (`development`)",
                "`seq_2020_06_04` (43) miss / full",
                "`seq_2020_06_05` (21) miss / full",
                "`seq_2020_06_09_11` (270) miss / full",
                "`seq_2020_06_16_17` (57) miss / full",
            ],
            trows,
        )

    # 4. Pre-registered pairwise bootstrap CIs (B50 & B25 × PSNR & full_PSNR)
    for btag in BUDGETS:
        for col, ctag in (("PSNR", "psnr"), ("full_PSNR", "full_psnr")):
            trows = []
            for arm_a, arm_b, _ in ROUTED_PAIRS:
                res = seq_bootstrap_pair(_f(all_prim, btag, arm_a), _f(all_prim, btag, arm_b), PRIMARY_SEQS, col)
                trows.append([
                    f"`{arm_a}` vs `{arm_b}`",
                    f"{res['pt_eq']:+.3f}",
                    f"[{res['lo_eq']:+.3f}, {res['hi_eq']:+.3f}]",
                    f"**{res['verdict']}**",
                    f"{res['seqs_pos']}/4",
                    f"{res['wins_frames']}/391",
                    f"{res['pt_pool']:+.3f} [{res['lo_pool']:+.3f}, {res['hi_pool']:+.3f}]",
                ])
            blocks[f"routed_pairs_{btag}_{ctag}"] = md_table(
                [
                    "Comparison (`A vs B`, `development`)",
                    "Δ mean4 (dB)",
                    "95% CI (4-seq boot)",
                    "Verdict",
                    "Seqs>0",
                    "Frames>0",
                    "Pooled Δ [95% CI]",
                ],
                trows,
            )

    # 5. Stale-prior secondary table (B50 & B25)
    srows = []
    for btag in BUDGETS:
        for arm in ROUTED_COMPARE_ARMS:
            rs = _f(all_stale, btag, arm)
            if not rs:
                continue
            per_s = [f"{pooled_mean([r for r in rs if r['sequence'] == s], 'PSNR'):.3f}" for s in STALE_SEQS]
            srows.append([
                btag,
                f"`{arm}`",
                f"{seq_mean(rs, STALE_SEQS, 'PSNR'):.3f}",
                f"{seq_mean(rs, STALE_SEQS, 'full_PSNR'):.3f}",
                f"{seq_mean(rs, STALE_SEQS, 'SSIM'):.4f}",
                *per_s,
            ])
    blocks["routed_stale"] = md_table(
        [
            "Budget",
            "Arm (`development`, stale-prior)",
            "PSNR mean3",
            "full_PSNR mean3",
            "SSIM mean3",
            "`seq_gwy_0xx_1` (80)",
            "`seq_gwy_0xx_2` (46)",
            "`seq_gwy_xx_256` (27, 256²)",
        ],
        srows,
        align_left_cols=2,
    )

    # 6. Routed verification & wall-clock note
    r50 = _f(r_prim, "B50", ROUTED_ARM)
    r25 = _f(r_prim, "B25", ROUTED_ARM)
    blocks["routed_checks"] = "\n".join([
        f"- **Config & wall-clock:** `pvs_rows__ayar_paper_routed_bih` uses `MAX_RUN = 3` (`train_ayar_faithful.py:70-92` / Ayar et al. 2025 SI Table S2; 0 tuning on these 4 sequences), Stage-1 `biharmonic_2d` (untrained, `models_102b.py:107-116`) for `L >= 4`, Stage-2 frozen OOF `ayar2025_pcnn_paper` (from scratch, Glorot-uniform seed 102, `model_ayar_faithful.py:56-60`; no flips, random `192x288` crop only on `200x300` frames, fresh 30–35% row mask `<=3` consec redrawn/step, `train_ayar_faithful.py:21,57,70-92,172-178`) for `L <= 3`. Median fill latency: **`{median([float(r['fill_ms']) for r in r50]):.1f} ms`** at `B50` (Stage-1 skipped, GPU only), **`{median([float(r['fill_ms']) for r in r25]):.1f} ms`** at `B25` (Stage-1 biharmonic `{median([float(r['stage1_bih_ms']) for r in r25]):.1f} ms` on 1 CPU core + Stage-2 Ayar `{median([float(r['stage2_ayar_ms']) for r in r25]):.1f} ms` on GPU).",
        f"- **Parity & forced-failure checks:** `{r_stats['n_routed_primary']}` primary + `{r_stats['n_routed_stale']}` stale rows matched `pvs_shipped` masks identically; B50 identity vs `pvs_rows__ayar_paper` `max|dPSNR| = {r_stats['max_b50_dPSNR']:.2e}` dB (`wide_rows = 0` on 100% of B50 frames); `{r_stats['n_routed_stdout']}/4` `routed_evaluate_stdout.txt` sections verified; `{len(r_meta['forced_failure'])}/{len(r_meta['forced_failure'])}` forced-failure checks PASS (incl. non-whole-row mask rejection); peak GPU `{r_meta['gpu_peak_allocated_mb']} MB`, elapsed `{r_meta['elapsed_s']} s`.",
    ])
    return blocks


def build_blocks(prim: list[dict], org: list[dict], stale: list[dict], meta: dict, check_stats: dict) -> dict[str, str]:
    blocks: dict[str, str] = {}

    def _filt(rows, btag, arm):
        return [r for r in rows if r["budget_tag"] == btag and r["arm"] == arm]

    # 1. Primary equal-hardware-time summary tables (B50 and B25)
    for btag in BUDGETS:
        trows = []
        for arm in PRIMARY_ARMS:
            rs = _filt(prim, btag, arm)
            check(len(rs) == 391, f"{btag}/{arm}: {len(rs)} rows")
            trows.append([
                f"`{arm}`",
                f"{seq_mean(rs, PRIMARY_SEQS, 'PSNR'):.3f}",
                f"{pooled_mean(rs, 'PSNR'):.3f}",
                f"{seq_mean(rs, PRIMARY_SEQS, 'full_PSNR'):.3f}",
                f"{pooled_mean(rs, 'full_PSNR'):.3f}",
                f"{seq_mean(rs, PRIMARY_SEQS, 'SSIM'):.4f}",
                f"{seq_mean(rs, PRIMARY_SEQS, 'full_SSIM'):.4f}",
                f"{seq_mean(rs, PRIMARY_SEQS, 'lines_traversed'):.1f}",
                f"{seq_mean(rs, PRIMARY_SEQS, 'missing_fraction') * 100:.2f}%",
                str(sum(int(r["hole_mask0_px"]) for r in rs)),
                f"{median([float(r['fill_ms']) for r in rs]):.1f}",
            ])
        blocks[f"primary_{btag}"] = md_table(
            [
                "Arm (`development`)",
                "PSNR mean4 (dB)",
                "PSNR pool391 (dB)",
                "full_PSNR mean4 (dB)",
                "full_PSNR pool391 (dB)",
                "SSIM mean4",
                "full_SSIM mean4",
                "Lines",
                "Miss%",
                "No-sup px",
                "Fill med ms",
            ],
            trows,
        )

    # 2. Per-sequence breakdown (both PSNR and full_PSNR)
    for btag in BUDGETS:
        trows = []
        for arm in PRIMARY_ARMS:
            rs = _filt(prim, btag, arm)
            cells = [f"`{arm}`"]
            for s in PRIMARY_SEQS:
                sub = [r for r in rs if r["sequence"] == s]
                check(len(sub) == PRIMARY_COUNTS[s], f"seq count {btag}/{arm}/{s}")
                cells.append(f"{pooled_mean(sub, 'PSNR'):.3f} / {pooled_mean(sub, 'full_PSNR'):.3f}")
            trows.append(cells)
        blocks[f"per_seq_{btag}"] = md_table(
            [
                "Arm (`development`)",
                "`seq_2020_06_04` (43) miss / full",
                "`seq_2020_06_05` (21) miss / full",
                "`seq_2020_06_09_11` (270) miss / full",
                "`seq_2020_06_16_17` (57) miss / full",
            ],
            trows,
        )

    # 3. Pre-registered pairwise comparisons + 95% 4-sequence bootstrap CIs (PSNR and full_PSNR)
    for btag in BUDGETS:
        for col, ctag in (("PSNR", "psnr"), ("full_PSNR", "full_psnr")):
            trows = []
            for arm_a, arm_b, role in PAIRS:
                res = seq_bootstrap_pair(_filt(prim, btag, arm_a), _filt(prim, btag, arm_b), PRIMARY_SEQS, col)
                trows.append([
                    f"`{arm_a}` vs `{arm_b}`",
                    f"{res['pt_eq']:+.3f}",
                    f"[{res['lo_eq']:+.3f}, {res['hi_eq']:+.3f}]",
                    f"**{res['verdict']}**",
                    f"{res['seqs_pos']}/4",
                    f"{res['wins_frames']}/391",
                    f"{res['pt_pool']:+.3f} [{res['lo_pool']:+.3f}, {res['hi_pool']:+.3f}]",
                ])
            blocks[f"pairs_{btag}_{ctag}"] = md_table(
                [
                    "Comparison (`A vs B`, `development`)",
                    "Δ mean4 (dB)",
                    "95% CI (4-seq boot)",
                    "Verdict",
                    "Seqs>0",
                    "Frames>0",
                    "Pooled Δ [95% CI]",
                ],
                trows,
            )

    # 4. Headline executive bullets (auto-generated so zero hand-typed numbers exist)
    hlines = []
    for btag in BUDGETS:
        b_lbl = "50% line budget (`B50`, `T=100.0`)" if btag == "B50" else "25% line budget (`B25`, `T=50.0`)"
        pvs_r = _filt(prim, btag, "pvs_shipped")
        ayp_p = _filt(prim, btag, "pvs_rows__ayar_paper")
        ayb_p = _filt(prim, btag, "pvs_rows__ayar_10recipe")
        ayp_u = _filt(prim, btag, "uniform__ayar_paper")
        bih_u = _filt(prim, btag, "uniform__biharmonic")
        cl_p = _filt(prim, btag, "pvs_closedloop__ayar_paper")

        c_e2e_m = seq_bootstrap_pair(pvs_r, ayp_u, PRIMARY_SEQS, "PSNR")
        c_e2e_f = seq_bootstrap_pair(pvs_r, ayp_u, PRIMARY_SEQS, "full_PSNR")
        c_swp_m = seq_bootstrap_pair(ayp_p, pvs_r, PRIMARY_SEQS, "PSNR")
        c_swp_f = seq_bootstrap_pair(ayp_p, pvs_r, PRIMARY_SEQS, "full_PSNR")
        c_row_m = seq_bootstrap_pair(ayp_p, ayp_u, PRIMARY_SEQS, "PSNR")
        c_cl_m = seq_bootstrap_pair(cl_p, pvs_r, PRIMARY_SEQS, "PSNR")

        hlines.append(
            f"- **{b_lbl} (`development`, mean of 4 seqs):** "
            f"`pvs_shipped` = **{seq_mean(pvs_r, PRIMARY_SEQS, 'PSNR'):.3f} dB** miss / **{seq_mean(pvs_r, PRIMARY_SEQS, 'full_PSNR'):.3f} dB** full; "
            f"`uniform__ayar_paper` = **{seq_mean(ayp_u, PRIMARY_SEQS, 'PSNR'):.3f} dB** miss / **{seq_mean(ayp_u, PRIMARY_SEQS, 'full_PSNR'):.3f} dB** full; "
            f"`uniform__biharmonic` = **{seq_mean(bih_u, PRIMARY_SEQS, 'PSNR'):.3f} dB** miss / **{seq_mean(bih_u, PRIMARY_SEQS, 'full_PSNR'):.3f} dB** full; "
            f"`pvs_rows__ayar_paper` = **{seq_mean(ayp_p, PRIMARY_SEQS, 'PSNR'):.3f} dB** miss / **{seq_mean(ayp_p, PRIMARY_SEQS, 'full_PSNR'):.3f} dB** full; "
            f"`pvs_rows__ayar_10recipe` = **{seq_mean(ayb_p, PRIMARY_SEQS, 'PSNR'):.3f} dB** miss / **{seq_mean(ayb_p, PRIMARY_SEQS, 'full_PSNR'):.3f} dB** full."
        )
        hlines.append(
            f"  - End-to-end `pvs_shipped` vs `uniform__ayar_paper`: **{c_e2e_m['verdict']}** on missing-pixel PSNR "
            f"(`{c_e2e_m['pt_eq']:+.3f} dB`, 95% CI `[{c_e2e_m['lo_eq']:+.3f}, {c_e2e_m['hi_eq']:+.3f}]`, `{c_e2e_m['seqs_pos']}/4` seqs) and "
            f"**{c_e2e_f['verdict']}** on full-image PSNR (`{c_e2e_f['pt_eq']:+.3f} dB`, 95% CI `[{c_e2e_f['lo_eq']:+.3f}, {c_e2e_f['hi_eq']:+.3f}]`)."
        )
        hlines.append(
            f"  - Filler swap on identical PVS rows (`pvs_rows__ayar_paper` vs `pvs_shipped`): **{c_swp_m['verdict']}** on missing-pixel PSNR "
            f"(`{c_swp_m['pt_eq']:+.3f} dB`, 95% CI `[{c_swp_m['lo_eq']:+.3f}, {c_swp_m['hi_eq']:+.3f}]`, `{c_swp_m['seqs_pos']}/4` seqs) and "
            f"**{c_swp_f['verdict']}** on full-image PSNR (`{c_swp_f['pt_eq']:+.3f} dB`, 95% CI `[{c_swp_f['lo_eq']:+.3f}, {c_swp_f['hi_eq']:+.3f}]`); "
            f"PVS row choice with Ayar row a fixed (`pvs_rows__ayar_paper` vs `uniform__ayar_paper`): **{c_row_m['verdict']}** (`{c_row_m['pt_eq']:+.3f} dB`, `[{c_row_m['lo_eq']:+.3f}, {c_row_m['hi_eq']:+.3f}]`); "
            f"closed-loop `pvs_closedloop__ayar_paper` vs `pvs_shipped`: **{c_cl_m['verdict']}** (`{c_cl_m['pt_eq']:+.3f} dB`, `[{c_cl_m['lo_eq']:+.3f}, {c_cl_m['hi_eq']:+.3f}]`)."
        )
    blocks["headline"] = "\n".join(hlines)

    # 5. Secondary Reference A: organizer-default fixed-line-count masks (undersampled_2x / 4x)
    org_rows_md = []
    for btag, rname in (("B50", "undersampled_2x"), ("B25", "undersampled_4x")):
        for arm in ORG_ARMS:
            rs = _filt(org, btag, arm)
            check(len(rs) == 391, f"org {btag}/{arm}: {len(rs)}")
            org_rows_md.append([
                f"{btag} (`{rname}`)",
                f"`{arm}`",
                f"{seq_mean(rs, PRIMARY_SEQS, 'lines_traversed'):.0f}",
                f"{seq_mean(rs, PRIMARY_SEQS, 'time_total'):.2f} / {seq_mean(rs, PRIMARY_SEQS, 'time_budget'):.1f}",
                f"{seq_mean(rs, PRIMARY_SEQS, 'PSNR'):.3f} / {seq_mean(rs, PRIMARY_SEQS, 'nr0_PSNR'):.3f}",
                f"{seq_mean(rs, PRIMARY_SEQS, 'full_PSNR'):.3f} / {seq_mean(rs, PRIMARY_SEQS, 'nr0_full_PSNR'):.3f}",
                f"{seq_mean(rs, PRIMARY_SEQS, 'SSIM'):.4f} / {seq_mean(rs, PRIMARY_SEQS, 'nr0_SSIM'):.4f}",
                f"{median([float(r['fill_ms']) for r in rs]):.1f}",
            ])
    blocks["org_default"] = md_table(
        [
            "Recipe (fixed line count, `k_y=k_s=0`)",
            "Arm (`development`)",
            "Lines",
            "HW Time / Budget",
            "PSNR all / nr0 (dB)",
            "full_PSNR all / nr0 (dB)",
            "SSIM all / nr0",
            "Fill med ms",
        ],
        org_rows_md,
        align_left_cols=2,
    )

    # 6. Secondary Reference B: stale-prior stress set (3 untimestamped sequences, 153 frames)
    for btag in BUDGETS:
        srows = []
        for arm in STALE_ARMS:
            rs = _filt(stale, btag, arm)
            check(len(rs) == 153, f"stale {btag}/{arm}: {len(rs)}")
            per_s_cells = []
            for s in STALE_SEQS:
                sub = [r for r in rs if r["sequence"] == s]
                check(len(sub) == STALE_COUNTS[s], f"stale seq count {btag}/{arm}/{s}")
                per_s_cells.append(f"{pooled_mean(sub, 'PSNR'):.3f}")
            srows.append([
                f"`{arm}`",
                f"{seq_mean(rs, STALE_SEQS, 'PSNR'):.3f}",
                f"{seq_mean(rs, STALE_SEQS, 'full_PSNR'):.3f}",
                f"{seq_mean(rs, STALE_SEQS, 'SSIM'):.4f}",
                *per_s_cells,
            ])
        blocks[f"stale_{btag}"] = md_table(
            [
                "Arm (`development`, stale-prior)",
                "PSNR mean3 (dB)",
                "full_PSNR mean3 (dB)",
                "SSIM mean3",
                "`seq_gwy_0xx_1` (80)",
                "`seq_gwy_0xx_2` (46)",
                "`seq_gwy_xx_256` (27, 256²)",
            ],
            srows,
        )

    # 7. Per-method config & measured wall-clock table
    wall_map = {}
    for arm in PRIMARY_ARMS:
        rs50 = _filt(prim, "B50", arm)
        rs25 = _filt(prim, "B25", arm)
        wall_map[arm] = (
            median([float(r["fill_ms"]) for r in rs50]),
            median([float(r["fill_ms"]) for r in rs25]),
            median([float(r["plan_ms"]) for r in rs50]),
        )

    ay_init = "From scratch (Glorot-uniform, seed 102)"
    ay_p_aug = "No flips; random `192x288` crop on `200x300` (full if ÷8); fresh 30–35% row mask (`<=3` consec) redrawn/step"
    ay_10_aug = "No flips; random `192x288` crop on `200x300` (full if ÷8); 10 fixed official-recipe masks/img (no redraw)"
    ay_p_src = "`model_ayar_faithful.py:56-60`; `train_ayar_faithful.py:21,57,70-92,172-178,475`"
    ay_10_src = "`model_ayar_faithful.py:56-60`; `train_ayar_faithful.py:21,57,123-132,186,194-200,475`"
    cfg_rows = [
        ["`pvs_shipped`", "50% / 25% HW time (`T=100 / 50`)", "PVS adaptive (`RasterPVS`, LOSO `kappa/tau`, ~5% audit lines)", "PVS audit-selected spatial/temporal-fused bridge (audit withheld)", "n/a (untrained)", "n/a (untrained; LOSO `kappa, tau` on 3 other seqs)", f"plan {wall_map['pvs_shipped'][2]:.1f} ms; fill {wall_map['pvs_shipped'][0]:.1f} / {wall_map['pvs_shipped'][1]:.1f} ms (CPU)", "`pvs_hw/pvs.py:274`"],
        ["`pvs_spatial`", "50% / 25% HW time (`T=100 / 50`)", "PVS adaptive (`RasterPVS`, `mode=spatial`, ~5% audit lines)", "PVS spatial bridge only (audit withheld)", "n/a (untrained)", "n/a (untrained; LOSO `kappa, tau` on 3 other seqs)", f"fill {wall_map['pvs_spatial'][0]:.1f} / {wall_map['pvs_spatial'][1]:.1f} ms (CPU)", "`pvs_hw/pvs.py:274`"],
        ["`pvs_rows__bridge_allobs`", "50% / 25% HW time (`T=100 / 50`)", "Exact `pvs_shipped` masks (`rec.mask`)", "PVS spatial bridge seeing ALL `~rec.mask` (incl. audit)", "n/a (untrained)", "n/a (untrained; isolates ~5% audit withholding)", f"fill {wall_map['pvs_rows__bridge_allobs'][0]:.1f} / {wall_map['pvs_rows__bridge_allobs'][1]:.1f} ms (CPU)", "`pvs_hw/pvs.py:274`"],
        ["`pvs_rows__biharmonic`", "50% / 25% HW time (`T=100 / 50`)", "Exact `pvs_shipped` masks (`rec.mask`)", "`biharmonic_2d` (physical `[0,65535]` clip)", "n/a (untrained)", "n/a (untrained `skimage` PDE)", f"fill {wall_map['pvs_rows__biharmonic'][0]:.1f} / {wall_map['pvs_rows__biharmonic'][1]:.1f} ms (1 CPU core)", "`side_102b/models_102b.py:107-116`"],
        ["`pvs_rows__ayar_paper`", "50% / 25% HW time (`T=100 / 50`)", "Exact `pvs_shipped` masks (`rec.mask`)", "`ayar2025_pcnn_paper` (frozen row a, 3.87M params, fp32)", ay_init, f"{ay_p_aug} (1,500 s/fold, 80/20 inner val)", f"fill {wall_map['pvs_rows__ayar_paper'][0]:.1f} / {wall_map['pvs_rows__ayar_paper'][1]:.1f} ms (GPU)", ay_p_src],
        ["`pvs_rows__ayar_10recipe`", "50% / 25% HW time (`T=100 / 50`)", "Exact `pvs_shipped` masks (`rec.mask`)", "`ayar2025_pcnn_10recipe` (frozen row b, 3.87M params, fp32)", ay_init, f"{ay_10_aug} (300 s/fold, full train fold)", f"fill {wall_map['pvs_rows__ayar_10recipe'][0]:.1f} / {wall_map['pvs_rows__ayar_10recipe'][1]:.1f} ms (GPU)", ay_10_src],
        ["`pvs_closedloop__ayar_paper`", "50% / 25% HW time (`T=100 / 50`)", "Closed-loop `RasterPVS` using Ayar row a recon as `prior`", "`ayar2025_pcnn_paper` (frozen row a, OOF)", ay_init, f"{ay_p_aug} (+ LOSO `kappa, tau`)", f"plan {wall_map['pvs_closedloop__ayar_paper'][2]:.1f} ms; fill {wall_map['pvs_closedloop__ayar_paper'][0]:.1f} / {wall_map['pvs_closedloop__ayar_paper'][1]:.1f} ms (GPU)", ay_p_src],
        ["`uniform__bridge`", "50% / 25% HW time (`T=100 / 50`)", "Equal-time `RasterUniform` (93 / 43 lines)", "PVS spatial bridge", "n/a (untrained)", "n/a (untrained)", f"fill {wall_map['uniform__bridge'][0]:.1f} / {wall_map['uniform__bridge'][1]:.1f} ms (CPU)", "`pvs_hw/pvs.py:274`"],
        ["`uniform__biharmonic`", "50% / 25% HW time (`T=100 / 50`)", "Exact `RasterUniform` masks (93 / 43 lines)", "`biharmonic_2d` (physical `[0,65535]` clip)", "n/a (untrained)", "n/a (untrained `skimage` PDE)", f"fill {wall_map['uniform__biharmonic'][0]:.1f} / {wall_map['uniform__biharmonic'][1]:.1f} ms (1 CPU core)", "`side_102b/models_102b.py:107-116`"],
        ["`uniform__ayar_paper`", "50% / 25% HW time (`T=100 / 50`)", "Exact `RasterUniform` masks (93 / 43 lines)", "`ayar2025_pcnn_paper` (frozen row a, OOF)", ay_init, f"{ay_p_aug} (1,500 s/fold)", f"fill {wall_map['uniform__ayar_paper'][0]:.1f} / {wall_map['uniform__ayar_paper'][1]:.1f} ms (GPU)", ay_p_src],
        ["`uniform__ayar_10recipe`", "50% / 25% HW time (`T=100 / 50`)", "Exact `RasterUniform` masks (93 / 43 lines)", "`ayar2025_pcnn_10recipe` (frozen row b, OOF)", ay_init, f"{ay_10_aug} (300 s/fold)", f"fill {wall_map['uniform__ayar_10recipe'][0]:.1f} / {wall_map['uniform__ayar_10recipe'][1]:.1f} ms (GPU)", ay_10_src],
        ["`org_default__*` (secondary)", "Fixed 50% / 25% lines (`k_y=k_s=0`, **NOT** equal HW time)", "`scar.py` `undersampled_2x` (100 lines, `T=106.0`) / `undersampled_4x` (50 lines, `T=56.5`)", "`biharmonic` / `ayar_paper` / `ayar_10recipe`", "n/a (bih) / From scratch (Ayar, seed 102)", "Same frozen row a/b checkpoints / untrained biharmonic", "Same per-frame filler latencies as above", "`model_ayar_faithful.py:56-60`; `train_ayar_faithful.py:21,57,172-200`"],
    ]
    blocks["config_table"] = md_table(
        ["Arm", "Budget", "Row Choice", "Filler", "Initialisation", "Training Augmentation", "Median Wall-Clock (B50 / B25)", "Source (`file:line`)"],
        cfg_rows,
        align_left_cols=8,
    )

    # 7b. B25 consecutive-gap collapse note (auto-generated from raw logs)
    o4_a = _filt(org, "B25", "org_default__ayar_paper")
    u25_a = _filt(prim, "B25", "uniform__ayar_paper")
    p25_a = _filt(prim, "B25", "pvs_rows__ayar_paper")
    u25_b = _filt(prim, "B25", "uniform__ayar_10recipe")
    p25_b = _filt(prim, "B25", "pvs_rows__ayar_10recipe")
    p25_bih = _filt(prim, "B25", "pvs_rows__biharmonic")
    blocks["b25_gap_note"] = (
        f"- **Why `ayar2025_pcnn_paper` (row a) collapses at `B25` despite `hole_mask0_px = 0`:** "
        f"row a was trained exclusively on random 30–35% row masks capped at `<= 3` consecutive masked rows "
        f"(`RESULTS_AYAR_FAITHFUL.md` §6). On `org_default__ayar_paper` (`undersampled_4x`, 50 lines, every interior gap = 3 consecutive masked rows), "
        f"row a reaches **{seq_mean(o4_a, PRIMARY_SEQS, 'PSNR'):.3f} dB** missing / **{seq_mean(o4_a, PRIMARY_SEQS, 'full_PSNR'):.3f} dB** full. "
        f"Under equal-hardware-time `B25` (`T = 50.0`, `k_y = 0.01`, `k_s = 0.05`), `RasterUniform` drops to 43 lines "
        f"(31 of 42 gaps are 4 consecutive masked rows) and row a drops to **{seq_mean(u25_a, PRIMARY_SEQS, 'PSNR'):.3f} dB**; "
        f"`RasterPVS` (`dy_max = 8`, gaps up to 7 consecutive masked rows) drops row a to **{seq_mean(p25_a, PRIMARY_SEQS, 'PSNR'):.3f} dB**. "
        f"By contrast, `ayar2025_pcnn_10recipe` (row b, same architecture/loss trained on multi-recipe masks including larger holes) "
        f"does not collapse (**{seq_mean(u25_b, PRIMARY_SEQS, 'PSNR'):.3f} dB** uniform, **{seq_mean(p25_b, PRIMARY_SEQS, 'PSNR'):.3f} dB** PVS rows), "
        f"and untrained `pvs_rows__biharmonic` achieves **{seq_mean(p25_bih, PRIMARY_SEQS, 'PSNR'):.3f} dB**."
    )

    # 8. Verification & anchor summary
    blocks["checks"] = "\n".join([
        f"- **PVS anchor check vs `pvs_hw/results/loso_per_frame.csv.gz`**: PASS (`{check_stats['n_anchor']}` frame-runs matched; max `|dPSNR| = {check_stats['max_abs_dPSNR']:.2e}` dB, max `|dfull_PSNR| = {check_stats['max_abs_dfull_PSNR']:.2e}` dB).",
        f"- **Unmodified organizer `evaluate.py` stdout check**: PASS (`{check_stats['n_stdout_sections']}` sections parsed from `results/evaluate_stdout.txt`, 0 skipped rows, all pooled PSNR and full_PSNR matched within rounding).",
        f"- **Hardware compliance**: 0 budget overshoots across all `{len(prim) + len(stale)}` equal-hardware-time frame-runs; `hole_mask0_px = 0` across every Ayar arm.",
        f"- **Forced-failure checks (`results/forced_failure.json`)**: `{len(meta['forced_failure'])}/{len(meta['forced_failure'])}` PASS (all-masked, NaN, zero-variance inputs raised `ValueError`; over-budget raster schedule raised `ScanViolation`).",
        f"- **Runtime & GPU memory (remote GPU host, `{meta['gpu_name']}`)**: total elapsed `{meta['elapsed_s']} s`, peak GPU allocated `{meta['gpu_peak_allocated_mb']} MB` (`< 8,000 MB` limit).",
    ])
    return blocks


def render_results_md(blocks: dict[str, str]) -> str:
    return f"""# Side Study 1.2: Line-Skip PVS vs Ayar et al. (2025) Partial-CNN

> Built on branch `side-102-pvs-vs-ayar` (from `fb0f080`). Pre-registration committed before any scored run in [`PREREG.md`](PREREG.md).
> **Evidence level:** Every number in this document is **`development`** (the 4 timestamped live-cell SICM sequences and 3 untimestamped stale-prior sequences were previously scored in `pvs_hw/` and `side_102b/`; PVS underwent the V1→V2 redesign on the 4 timestamped sequences). **Blind looks used: 0.**
> **Auto-generated from raw per-frame `.csv.gz` logs** by [`replay_pvs_vs_ayar.py`](replay_pvs_vs_ayar.py); every `<!-- replay:... -->` block is asserted character-for-character against the raw logs.

> **Hardware Assumptions, Units & Retrospective Scope (verbatim from `spikes/1.2-epfl-inpainting/README.md`):**
> 1. **Units:** Zenodo `24306933` stores per-frame min-max stretched `uint16` (`0..65535`) exports with no calibrated nm/µm Z-scale metadata.
> 2. **Retrospective masks:** All masks are applied retrospectively to completed scans; no sparse scan was acquired on hardware. Ayar et al. (2025) reports **28.86 dB** between two consecutive full scans of a fixed sample, so reported PSNR measures agreement with a single acquisition.
> 3. **Line-skipping timing model:** Equal-hardware-time arms use `pvs_hw/hw_generator.py`'s `TimeModel(k_y=0.01, k_s=0.05)` (`dx_max=1`, monotone slow axis, row 0 and last row traversed, `time_total <= T` enforced by `ScanViolation`). This is a line-skipping cost model (continuous-raster AFM / line-skipped SICM) rather than claiming AFM hardware data.
> 4. **Modality scope:** All data are live-cell SICM topography (0 real STEM images).

## 1. Headline Findings (`development`, 4 Timestamped Sequences, 391 Frames)

<!-- replay:headline -->
{blocks['headline']}
<!-- end:headline -->

**Small-cluster note:** The primary set contains `N_seq = 4` timestamped sequences (`43, 21, 270, 57` frames), so the paired 4-sequence bootstrap (`10,000` resamples, seed `20261217`) samples from `4^4 = 256` ordered draws (35 distinct multisets). Every pairwise comparison below reports per-sequence sign counts (`k/4`), frame win counts (`w/391`), and frame-pooled cluster-bootstrap sensitivity CIs alongside the primary equal-sequence 95% CI.

## 2. Primary Equal-Hardware-Time Results (391 Frames, Unmodified `evaluate.py`)

### 2.1 Line-Skipping 50% Hardware Time Budget (`B50`, `T = 100.0`, `dy_max = 4`, `age_max = 4`)

<!-- replay:primary_B50 -->
{blocks['primary_B50']}
<!-- end:primary_B50 -->

### 2.2 Line-Skipping 25% Hardware Time Budget (`B25`, `T = 50.0`, `dy_max = 8`, `age_max = 8`)

<!-- replay:primary_B25 -->
{blocks['primary_B25']}
<!-- end:primary_B25 -->

## 3. Per-Sequence Breakdown (`PSNR` missing / `full_PSNR` whole-image, dB, `development`)

### 3.1 `B50` Per-Sequence Means

<!-- replay:per_seq_B50 -->
{blocks['per_seq_B50']}
<!-- end:per_seq_B50 -->

### 3.2 `B25` Per-Sequence Means

<!-- replay:per_seq_B25 -->
{blocks['per_seq_B25']}
<!-- end:per_seq_B25 -->

## 4. Pairwise Differences & 95% Sequence-Bootstrap CIs (`PREREG.md` Section 6, `development`)

Decision rule (pre-registered): **win** if 95% equal-sequence bootstrap CI lower bound `> 0`; **loss** if upper bound `< 0`; **tie** if CI spans `0`.

### 4.1 `B50` — Missing-Pixel `PSNR` (dB)

<!-- replay:pairs_B50_psnr -->
{blocks['pairs_B50_psnr']}
<!-- end:pairs_B50_psnr -->

### 4.2 `B50` — Whole-Image `full_PSNR` (dB, Ayar et al. 2025 Eq. 4)

<!-- replay:pairs_B50_full_psnr -->
{blocks['pairs_B50_full_psnr']}
<!-- end:pairs_B50_full_psnr -->

### 4.3 `B25` — Missing-Pixel `PSNR` (dB)

<!-- replay:pairs_B25_psnr -->
{blocks['pairs_B25_psnr']}
<!-- end:pairs_B25_psnr -->

### 4.4 `B25` — Whole-Image `full_PSNR` (dB, Ayar et al. 2025 Eq. 4)

<!-- replay:pairs_B25_full_psnr -->
{blocks['pairs_B25_full_psnr']}
<!-- end:pairs_B25_full_psnr -->

## 5. Per-Method Configuration & Equal-Footing Table

<!-- replay:config_table -->
{blocks['config_table']}
<!-- end:config_table -->

**Equal-footing disclosures:**
- **Frozen weights (no retraining):** `ayar2025_pcnn_paper` (row a, 1,500 s/fold, paper random 30–35% row masks `<= 3` consecutive) and `ayar2025_pcnn_10recipe` (row b, 300 s/fold, 10 official recipes) are evaluated strictly out-of-fold (`seq_2020_06_04` and `seq_2020_06_05` → fold 0; `seq_2020_06_09_11` → fold 1; `seq_2020_06_16_17` → fold 2). Note that row a did not reach the ±1% validation-loss plateau in `RESULTS_AYAR_FAITHFUL.md` §5, and B25 (`~78.5%` missing rows, gaps up to 7 consecutive rows on PVS) lies above Ayar et al.'s 63% segmented-regression break point.
<!-- replay:b25_gap_note -->
{blocks['b25_gap_note']}
<!-- end:b25_gap_note -->
- **Audit-row isolation:** `pvs_shipped` and `pvs_spatial` withhold ~5% audit rows (`5` lines at B50, `2` lines at B25) from their own filler for online conformal UQ and mode selection, then paste measured audit rows back into the output. `pvs_rows__bridge_allobs` removes that withholding so `pvs_rows__ayar_paper` vs `pvs_rows__bridge_allobs` compares fillers on the exact same observed-row input `~rec.mask`.
- **Temporal information:** `pvs_shipped` uses the previous frame both to choose scan lines and (when selected by audit) in temporal-fused fill; `pvs_spatial`, `pvs_rows__*`, and `pvs_closedloop__ayar_paper` use the previous frame only to choose scan lines and reconstruct each frame from single-frame measurements; `uniform__*` and `org_default__*` use no temporal information.
- **Wall-clock readings:** Measured on a shared remote GPU host (not isolated benchmarks); Ayar runs in fp32 on GPU, biharmonic runs on 1 CPU core per frame, and PVS bridge runs on 1 CPU core per frame.

## 6. Secondary References (`development`)

### 6.1 Organizer-Default Fixed-Line-Count Masks (`undersampled_2x` / `undersampled_4x`, 391 Frames)

These masks correspond to zero skip overhead (`k_y = k_s = 0`) and **exceed** `pvs_hw`'s equal-hardware-time budget (`106.0 > 100.0` at 2x; `56.5 > 50.0` at 4x). `undersampled_2x` masks row 0, so both all-missing and `nr0` (row-0-excluded) columns are reported.

<!-- replay:org_default -->
{blocks['org_default']}
<!-- end:org_default -->

### 6.2 Stale-Prior Stress Set (3 Untimestamped Sequences, 153 Frames, Equal Hardware Time)

Consecutive files have uncorrelated/stale priors (including native `256×256` `seq_gwy_xx_256`). Frozen Ayar checkpoints remain strictly out-of-fold (`seq_gwy_0xx_2` → fold 0; `seq_gwy_xx_256` → fold 1; `seq_gwy_0xx_1` → fold 2).

#### `B50` Stale-Prior Stress

<!-- replay:stale_B50 -->
{blocks['stale_B50']}
<!-- end:stale_B50 -->

#### `B25` Stale-Prior Stress

<!-- replay:stale_B25 -->
{blocks['stale_B25']}
<!-- end:stale_B25 -->

## 7. Verification, Anchor & Replay

<!-- replay:checks -->
{blocks['checks']}
<!-- end:checks -->

## 8. Pre-Registered Domain-Routed Filler Follow-Up (`PREREG_ROUTED.md`, `development`)

Pre-registered in [`PREREG_ROUTED.md`](PREREG_ROUTED.md) (committed at `f5f21a3` before scoring): `pvs_rows__ayar_paper_routed_bih` routes missing-row runs of length `L <= 3` to frozen OOF `ayar2025_pcnn_paper` (threshold taken directly from Ayar et al. 2025 SI Table S2 and `side_102b/ayar_faithful/train_ayar_faithful.py:70-92` `paper_row_mask(..., max_run=3)`, zero tuning on these 4 sequences) and wide runs `L >= 4` to `biharmonic_2d` (Stage-1 fallback before Stage-2 Ayar on `mask_narrow` only). Same 4 timestamped sequences (391 frames), budgets (`B50`, `B25`), unmodified `evaluate.py`, and paired 4-sequence bootstrap (`10,000` resamples, seed `20261217`; `N_seq = 4` small-cluster disclosure applies).

### 8.1 Pre-Registered Keep Bar Verdict

<!-- replay:routed_keep_bar -->
{blocks['routed_keep_bar']}
<!-- end:routed_keep_bar -->

### 8.2 Routed Arm vs PVS-Row Baselines (`B50` & `B25`, `development`)

#### `B50` (`T = 100.0`, `dy_max = 4`)

<!-- replay:routed_summary_B50 -->
{blocks['routed_summary_B50']}
<!-- end:routed_summary_B50 -->

#### `B25` (`T = 50.0`, `dy_max = 8`)

<!-- replay:routed_summary_B25 -->
{blocks['routed_summary_B25']}
<!-- end:routed_summary_B25 -->

### 8.3 Per-Sequence Means (`PSNR` missing / `full_PSNR` whole-image, dB, `development`)

#### `B50` Per-Sequence

<!-- replay:routed_per_seq_B50 -->
{blocks['routed_per_seq_B50']}
<!-- end:routed_per_seq_B50 -->

#### `B25` Per-Sequence

<!-- replay:routed_per_seq_B25 -->
{blocks['routed_per_seq_B25']}
<!-- end:routed_per_seq_B25 -->

### 8.4 Pre-Registered Pairwise 4-Sequence Bootstrap Comparisons (`development`)

#### `B50` — Missing-Pixel `PSNR` (dB)

<!-- replay:routed_pairs_B50_psnr -->
{blocks['routed_pairs_B50_psnr']}
<!-- end:routed_pairs_B50_psnr -->

#### `B50` — Whole-Image `full_PSNR` (dB)

<!-- replay:routed_pairs_B50_full_psnr -->
{blocks['routed_pairs_B50_full_psnr']}
<!-- end:routed_pairs_B50_full_psnr -->

#### `B25` — Missing-Pixel `PSNR` (dB)

<!-- replay:routed_pairs_B25_psnr -->
{blocks['routed_pairs_B25_psnr']}
<!-- end:routed_pairs_B25_psnr -->

#### `B25` — Whole-Image `full_PSNR` (dB)

<!-- replay:routed_pairs_B25_full_psnr -->
{blocks['routed_pairs_B25_full_psnr']}
<!-- end:routed_pairs_B25_full_psnr -->

### 8.5 Stale-Prior Stress Check (3 Untimestamped Sequences, 153 Frames, `development`)

<!-- replay:routed_stale -->
{blocks['routed_stale']}
<!-- end:routed_stale -->

### 8.6 Routed Arm Config, Wall-Clock & Verification

<!-- replay:routed_checks -->
{blocks['routed_checks']}
<!-- end:routed_checks -->

Replay command (stdlib only, Python >= 3.9, no external packages):

```sh
env -i PATH=/usr/bin:/bin /usr/bin/python3 -O spikes/1.2-epfl-inpainting/side_102_pvs_vs_ayar/replay_pvs_vs_ayar.py
```
"""


def write_sha256sums() -> None:
    lines = []
    for rel in PINNED_REL:
        p = (HERE / rel).resolve()
        check(p.exists(), f"missing pinned file {rel}")
        lines.append(f"{sha256_file(p)}  {rel}")
    SHA_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")


def verify_sha256sums() -> int:
    check(SHA_FILE.exists(), f"missing {SHA_FILE.name}")
    lines = [ln.strip() for ln in SHA_FILE.read_text(encoding="utf-8").splitlines() if ln.strip()]
    check(len(lines) == len(PINNED_REL), f"SHA256SUMS line count {len(lines)} != {len(PINNED_REL)}")
    for ln in lines:
        digest, rel = ln.split(None, 1)
        p = (HERE / rel).resolve()
        check(p.exists(), f"missing SHA-pinned file {rel}")
        got = sha256_file(p)
        check(got == digest, f"SHA-256 mismatch for {rel}: got {got} != {digest}")
    return len(lines)


def verify_code_config_facts() -> None:
    """Assert config-table init/augmentation numbers directly against the committed training scripts."""
    af_dir = PARENT / "side_102b" / "ayar_faithful"
    m_lines = (af_dir / "model_ayar_faithful.py").read_text(encoding="utf-8").splitlines()
    t_lines = (af_dir / "train_ayar_faithful.py").read_text(encoding="utf-8").splitlines()
    check("xavier_uniform_" in m_lines[57] and "zeros_" in m_lines[59], "model_ayar_faithful.py:58,60 init mismatch")
    check("no augmentation" in t_lines[20], "train_ayar_faithful.py:21 no-augmentation docstring mismatch")
    check("CROP_200x300 = (192, 288)" in t_lines[56], "train_ayar_faithful.py:57 CROP_200x300 mismatch")
    check("frac_lo: float = 0.30" in t_lines[69] and "frac_hi: float = 0.35" in t_lines[69], "train_ayar_faithful.py:70 frac mismatch")
    check("max_run: int = 3" in t_lines[70], "train_ayar_faithful.py:71 max_run mismatch")
    check("paper_row_mask(h, w, rng)" in t_lines[181], "train_ayar_faithful.py:182 fresh row mask redraw mismatch")
    check("no flips" in t_lines[198], "train_ayar_faithful.py:199 no-flips note mismatch")
    check("CROP_200x300" in t_lines[175] and "CROP_200x300" in t_lines[206], "train_ayar_faithful.py:176,207 crop mismatch")
    check('default=102' in t_lines[501], "train_ayar_faithful.py:502 default seed=102 mismatch")


def verify_results_md_blocks(blocks: dict[str, str]) -> int:
    check(RESULTS_MD.exists(), f"missing {RESULTS_MD.name}")
    txt = RESULTS_MD.read_text(encoding="utf-8")
    n_checked = 0
    for name, expected in blocks.items():
        pat = re.compile(
            rf"<!-- replay:{re.escape(name)} -->\n(.*?)\n<!-- end:{re.escape(name)} -->",
            re.DOTALL,
        )
        m = pat.search(txt)
        check(m is not None, f"missing replay block {name} in RESULTS.md")
        got = m.group(1)
        check(got == expected, f"block {name} mismatch in RESULTS.md")
        n_checked += 1
    return n_checked


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="Regenerate SHA256SUMS and RESULTS.md, then verify")
    args = ap.parse_args()

    prim = read_gz(RES_DIR / "primary_per_frame.csv.gz")
    org = read_gz(RES_DIR / "org_default_per_frame.csv.gz")
    stale = read_gz(RES_DIR / "stale_per_frame.csv.gz")
    eval_txt = (RES_DIR / "evaluate_stdout.txt").read_text(encoding="utf-8")
    meta = json.loads((RES_DIR / "run_meta.json").read_text(encoding="utf-8"))

    r_prim = read_gz(RES_DIR / "routed_primary_per_frame.csv.gz")
    r_stale = read_gz(RES_DIR / "routed_stale_per_frame.csv.gz")
    r_eval_txt = (RES_DIR / "routed_evaluate_stdout.txt").read_text(encoding="utf-8")
    r_meta = json.loads((RES_DIR / "routed_run_meta.json").read_text(encoding="utf-8"))

    check_stats = verify_raw_logs(prim, org, stale, eval_txt, meta)
    r_stats = verify_routed_logs(r_prim, r_stale, r_eval_txt, r_meta, prim, stale, meta)
    blocks = build_blocks(prim, org, stale, meta, check_stats)
    blocks.update(build_routed_blocks(r_prim, r_stale, r_meta, r_stats, prim, stale))

    if args.write:
        write_sha256sums()
        RESULTS_MD.write_text(render_results_md(blocks), encoding="utf-8")

    verify_code_config_facts()
    n_sha = verify_sha256sums()
    n_blk = verify_results_md_blocks(blocks)
    print(
        f"REPLAY_OK: {n_sha} SHA-256 files verified; primary={len(prim)} rows, org_default={len(org)} rows, "
        f"stale={len(stale)} rows, routed_primary={len(r_prim)} rows, routed_stale={len(r_stale)} rows; "
        f"PVS anchor={check_stats['n_anchor']} rows (max|dPSNR|={check_stats['max_abs_dPSNR']:.2e}); "
        f"routed B50 identity max|dPSNR|={r_stats['max_b50_dPSNR']:.2e}; "
        f"evaluate_stdout={check_stats['n_stdout_sections']}+{r_stats['n_routed_stdout']} sections; "
        f"RESULTS.md={n_blk} replay blocks matched."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
