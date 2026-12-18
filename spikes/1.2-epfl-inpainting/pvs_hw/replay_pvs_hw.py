#!/usr/bin/env python3
"""
replay_pvs_hw.py - Pure-stdlib SHA-pinned replay & consistency verifier for Challenge 1.2
hardware-faithful Predict-Verify-Skip (PVS), equal-footing 3-stratum baseline UQ parity,
Tier B stress traces, equal-footing 10-recipe K=3 evaluation, and judge-facing document assertions.

Default pure-stdlib mode (no numpy/scipy/network, Python >= 3.9, safe under -O):
  env -i PATH=/usr/bin:/bin /usr/bin/python3 -O replay_pvs_hw.py

Live CPU execution spot-check mode (requires numpy, scipy, scikit-image):
  python3 replay_pvs_hw.py --live

Verifies (strictly from raw .csv.gz logs and code; exits 0 even if derived *summary*.json files
are absent, and cross-checks them fail-loud whenever present):
  1. SHA-256 of SHA256SUMS itself (pinned below) and every raw log, code, figure & doc file it lists.
  2. Compliance record C1-C6 (7 hardware violations incl. raster & hopping budget overflow) + K10 causality.
  3. Exact pure-stdlib recomputation of every Tier A LOSO table (391 frames x 4 sequences x
     2 profiles x 2 budgets x all methods with 3-stratum LOSO UQ parity; both all-missing and nr0)
     from loso_per_frame.csv.gz.
  4. Exact pure-stdlib recomputation of 5-method stale-prior stress tables (153 frames) from
     stale_per_frame.csv.gz.
  5. Exact pure-stdlib recomputation of time-model sweeps (sweep_per_frame.csv.gz) and ALL
     Tier B stress tables (K5, K8, K4, K2, K7 incl. median of per-frame decision medians).
  6. Exact pure-stdlib recomputation of equal-footing K=3 10-recipe tables (59,000 rows:
     5,900 cases x 5 fillers x 2 regimes [ungated, gated], clip_to_obs=False, tta=False)
     from k3_10recipes_per_case.csv.gz.
  7. Judge-facing document assertion: verifies every cell of spikes/1.2-epfl-inpainting/README.md
     Tables 1 & 2.1, plus every judge-facing headline number and DRAFT banner across README.md,
     spikes/1.2-epfl-inpainting/README.md, pvs_hw/RESULTS.md, SUMMARY_2PAGE.md, and
     VIDEO_SCRIPT_120S.md directly against the raw .csv.gz logs.
  8. With --live: runs pvs.run_sequence + hw_generator LIVE on CPU on seq_2020_06_04
     frames t=0..15 across 5 methods x 2 profiles (160 frame-runs) from artifacts/replay_adaptive_pack.npz
     and asserts exact numerical parity against results/loso_per_frame.csv.gz.
Exits 0 iff all checks pass; exits 1 on any hash, count, schema, doc, or numerical mismatch.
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

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
SPIKE = HERE.parent
REPO = SPIKE.parent.parent
RES = HERE / "results"
AYAR_RES = SPIKE / "side_102b" / "ayar_faithful" / "results"
AUG_DIR = SPIKE / "side_102_aug"
AUG_FLIPS_RES = AUG_DIR / "aug_flips"
AUG_ROT8_RES = AUG_DIR / "aug_rot8"
ROUTED_RES = SPIKE / "side_102_pvs_vs_ayar" / "results"
ROUTED_A1_RES = SPIKE / "side_102_pvs_vs_ayar" / "results_routed_a1"
ROUTED_NEXT_RES = SPIKE / "side_102_pvs_vs_ayar" / "routed_next" / "results"
SHA256SUMS_SHA256 = "635478f73cb0236a54a77d4d5d89d3443459006ae74c10ec781be9c6b244264f"
AUG_SHA256SUMS_SHA256 = "27b8b2bf89eb3bfa2cf7057fcd1263d37ef7a5626cc399dce1f84ca5fed19d8a"
ROUTED_A1_SHA256SUMS_SHA256 = "caaaad04e3870b72ab3db946e195ff9f3d45f23616922f93ac8b55bb444a8098"
ROUTED_NEXT_SHA256SUMS_SHA256 = "d616a501913d1d847a1698587304053e45f3ddc34616dae256a98570b28dea96"
ROUTED_NEXT6_RES = SPIKE / "side_102_pvs_vs_ayar" / "routed_next6" / "results"
ROUTED_NEXT6_SHA256SUMS_SHA256 = "caa3842f11a4954c1ba5f58dbb8975a8112e0a15ed5e48b9391959199b191231"
A1_FILLER = "ayar2025_pcnn_paper_flips"
A2_FILLER = "ayar2025_pcnn_paper_rot8"
SCAR_SHA256 = "039e7e5ac118aa8a37987539084a7bed9f4aef6ba1fa830d7fec3ea0c0e9cf59"
EVAL_SHA256 = "817eb4631c6b6164a1544a43c4affbf852c2cb39a4c2c53296a83178093c6f09"
AYAR_RAW_SHA256 = {
    "ayar_faithful_per_case_paper.csv.gz": "7f1aa97fb1d86608bdfb932fa1524910ee12e2ea37d0672bde59a96d52affbc9",
    "ayar_faithful_per_case_10recipe.csv.gz": "0a11d40bd91b792edd7c2169d77023031ec0c7a8b4f6e723c94843f70b433e85",
    "ayar_faithful_paperlike_per_case_paper.csv.gz": "c15ddbc90f10369c2341d1de710fa6409bb0d8466927e550ed72c20db196b95f",
}
ROUTED_RAW_SHA256 = {
    "primary_per_frame.csv.gz": "9f25be434ab9b6f3470dc060bfb2f0d882e87b935bb9432d52e948ec7113dad7",
    "org_default_per_frame.csv.gz": "563d737ab4452fa7ccd0fff2e143bbf181aa69fdd2817db7b23a30a936dbce3f",
    "routed_primary_per_frame.csv.gz": "ca8fec64ab5ea7779f12f0cfe518a27bb24909bc40b9f4acfe9e1601efaee898",
    "stale_per_frame.csv.gz": "546f1bc5fdc1087f2c27a8295e4e4c94be9187ee83de7f8b58cbe8ec68b111e9",
    "routed_stale_per_frame.csv.gz": "783678a4741ecf2ab7aea525b2c5ed1359101e225b33561eb2b9ef2e3ec49f7e",
}
ROUTED_ARM = "pvs_rows__ayar_paper_a1_routed_bih"
PREV_ROUTED_ARM = "pvs_rows__ayar_paper_routed_bih"
TTA_ROUTED_ARM = "pvs_rows__ayar_paper_a1_flip4_routed_bih"
NEXT6_ROUTED_ARM = "pvs_rows__ayar_paper_a1a0w_flip4_obsres_routed_bih"
# Submitted method on promote-102-final: 2/3 A1 + 1/3 A0 4-flip ensemble + damped observed-row residual correction
HEADLINE_ARM = NEXT6_ROUTED_ARM
ROUTED_N_BOOT = 10_000
ROUTED_BOOT_SEED = 20261217
TOL = 1e-9
SCORED_SEQS = ["seq_2020_06_04", "seq_2020_06_05", "seq_2020_06_09_11", "seq_2020_06_16_17"]
EXPECTED_SCORED_COUNTS = {
    "seq_2020_06_04": 43,
    "seq_2020_06_05": 21,
    "seq_2020_06_09_11": 270,
    "seq_2020_06_16_17": 57,
}
EXPECTED_STALE_COUNTS = {
    "seq_gwy_0xx_1": 80,
    "seq_gwy_0xx_2": 46,
    "seq_gwy_xx_256": 27,
}
EXPECTED_LOSO_METHODS = {
    "raster_B50": ["gp_kriging", "pvs", "pvs_noaudit", "pvs_spatial", "slads_erd", "uniform", "uniform_rotating_fused"],
    "raster_B25": ["gp_kriging", "pvs", "pvs_noaudit", "pvs_spatial", "slads_erd", "uniform", "uniform_rotating_fused"],
    "hopping_B50": ["gp_kriging", "mode2_upper", "pvs", "pvs_noaudit", "pvs_spatial", "slads_erd", "uniform", "uniform_rotating_fused"],
    "hopping_B25": ["gp_kriging", "mode2_upper", "pvs", "pvs_noaudit", "pvs_spatial", "slads_erd", "uniform", "uniform_rotating_fused"],
}
EXPECTED_STALE_TAGS = ["hopping_B50", "raster_B25", "raster_B50"]
EXPECTED_STALE_METHODS = ["pvs", "pvs_spatial", "slads_erd", "uniform", "uniform_rotating_fused"]
EXPECTED_K3_REGIMES = ["gated", "ungated"]
EXPECTED_K3_FILLERS = ["biharmonic", "drunet_ft", "kalman_rts", "linear", "pconv_k3"]
EXPECTED_K3_RECIPES = [
    "aborted_scan", "afm_scan", "detector_dust", "everything", "pixel_dropouts",
    "stem_mixed", "structured_lines", "torn", "undersampled_2x", "undersampled_4x",
]

# Pinned out-of-sequence LOSO fold parameters for seq_2020_06_04 (fitted on the other 3 sequences)
# so --live spot-check runs identically even when derived pvs_loso_summary.json is absent.
SEQ_0604_LOSO_SELECTION = {
    "raster_B50": {
        "kappa": 8.0,
        "tau": 4.0,
        "tau_rot_fused": 4.0,
        "uniform_family": "rows",
        "lam_prior": 0.9317071437835693,
        "lam_groups_uniform": [1.6506121158599854, 1.3887139558792114, 1.1463598012924194],
        "lam_groups_rot_fused": [0.4452015161514282, 0.3866198658943176, 0.4212784767150879],
        "lam_groups_gp_kriging": [0.5141964554786682, 1.8919998407363892, 9.861733436584473],
        "lam_groups_slads_erd": [1.5937507152557373, 1.344744086265564, 1.2102503776550293],
    },
    "hopping_B50": {
        "kappa": 8.0,
        "tau": 2.0,
        "tau_rot_fused": 4.0,
        "uniform_family": "cols",
        "lam_prior": 0.33841052651405334,
        "lam_groups_uniform": [2.7221500873565674, 1.006848931312561, 0.563157856464386],
        "lam_groups_rot_fused": [0.3472777307033539, 0.3282229006290436, 0.3559558093547821],
        "lam_groups_gp_kriging": [1.4699548482894897, 6.051000118255615, 29.354907989501953],
        "lam_groups_slads_erd": [0.46144720911979675, 0.4655020236968994, 0.6187146902084351],
    },
}


_ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def _int_words(n: int) -> str:
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("" if n % 10 == 0 else "-" + _ONES[n % 10])
    if n < 1000:
        return _ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + _int_words(n % 100))
    raise ValueError(f"no spoken form for {n}")


def _spoken_number(tok: str) -> str:
    """Digits as read aloud in the voice script: '44.643' -> 'forty-four point six four three'."""
    i, _, f = tok.partition(".")
    return _int_words(int(i)) + ("" if not f else " point " + " ".join(_ONES[int(c)] for c in f))


def _check(cond: bool, msg: str) -> None:
    """Non-strippable assertion (remains active under `python3 -O`)."""
    if not cond:
        raise AssertionError(msg)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_float(v: str) -> float:
    if v in ("", "nan", "NaN"):
        return float("nan")
    if v == "inf":
        return float("inf")
    return float(v)


def mean_fin(vals: list[float]) -> float:
    f = [x for x in vals if math.isfinite(x)]
    return sum(f) / len(f) if f else float("nan")


def median_fin(vals: list[float]) -> float:
    f = sorted(x for x in vals if math.isfinite(x))
    n = len(f)
    if n == 0:
        return float("nan")
    return f[n // 2] if n % 2 == 1 else 0.5 * (f[n // 2 - 1] + f[n // 2])


def check_close(name: str, got: float, exp: float, tol: float = TOL) -> None:
    if math.isnan(got) and math.isnan(exp):
        return
    if not (math.isfinite(got) and math.isfinite(exp)):
        raise AssertionError(f"{name}: non-finite mismatch got={got} exp={exp}")
    diff = abs(got - exp)
    scale = max(1.0, abs(exp))
    if diff > tol * scale:
        raise AssertionError(f"{name}: mismatch got={got:.12g} exp={exp:.12g} diff={diff:.3e}")


def read_gz_rows(path: Path) -> list[dict]:
    with gzip.open(path, "rt", newline="") as fh:
        return list(csv.DictReader(fh))


def verify_known_pixel_identity(rows: list[dict], label: str) -> float:
    """Assert full_PSNR = PSNR - 10*log10(missing_fraction) to < 1e-3 dB (proves 0 change on measured pixels)."""
    max_diff = 0.0
    for r in rows:
        p = parse_float(r["PSNR"])
        fp = parse_float(r["full_PSNR"])
        mf = parse_float(r["missing_fraction"])
        if math.isfinite(p) and math.isfinite(fp) and mf > 0.0:
            diff = abs(fp - (p - 10.0 * math.log10(mf)))
            if diff > max_diff:
                max_diff = diff
        elif math.isinf(p):
            _check(math.isinf(fp), f"{label}/{r.get('image', '?')}: PSNR=inf but full_PSNR={fp}")
    _check(max_diff < 1e-3, f"{label}: full_PSNR identity violated (max_diff={max_diff:.3e})")
    return max_diff


def compute_physical_seconds_table() -> list[dict]:
    """Pure-stdlib exact replica of run_pvs_loso.compute_physical_seconds_table()."""
    N_dense = 200 * 300
    T_dense_s = 500.0
    t_xy_ms = 0.17
    rows = []
    for scenario, h_cell_um, h_glass_um, note in (
        ("Flat cells (1-2 um retract, host)", 1.5, 0.5, "host 1-2 um; glass retract 0.5 um assumed"),
        ("Neurons (5-8 um retract, host)", 6.5, 1.5, "host 5-8 um; glass retract 1.5 um assumed"),
    ):
        for settle_ms in (0.0, 2.0):
            t_hop_dense_ms = (T_dense_s * 1000.0) / N_dense
            t_z_fixed_ms = max(0.5, t_hop_dense_ms - settle_ms - t_xy_ms)
            v_z_um_per_s = (2.0 * h_cell_um) / (t_z_fixed_ms / 1000.0)
            for B, frac_hops in ((0.50, 0.50), (0.25, 0.25)):
                n_h = N_dense * frac_hops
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


def verify_hashes() -> int:
    sums_path = HERE / "SHA256SUMS"
    _check(sums_path.exists(), f"Missing {sums_path}")
    got_sums = sha256_file(sums_path)
    _check(got_sums == SHA256SUMS_SHA256, f"SHA256SUMS hash mismatch: got {got_sums}, pinned {SHA256SUMS_SHA256}")
    n = 0
    for line in sums_path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        expected, rel = line.split("  ", 1)
        p = HERE / rel
        _check(p.exists(), f"Missing pinned file: {rel}")
        actual = sha256_file(p)
        _check(actual == expected, f"SHA-256 mismatch for {rel}: got {actual}, expected {expected}")
        n += 1
    aug_sums_path = AUG_DIR / "SHA256SUMS"
    _check(aug_sums_path.exists(), f"Missing {aug_sums_path}")
    got_aug_sums = sha256_file(aug_sums_path)
    _check(
        got_aug_sums == AUG_SHA256SUMS_SHA256,
        f"side_102_aug/SHA256SUMS hash mismatch: got {got_aug_sums}, pinned {AUG_SHA256SUMS_SHA256}",
    )
    for line in aug_sums_path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        expected, rel = line.split("  ", 1)
        p = AUG_DIR / rel
        _check(p.exists(), f"Missing side_102_aug pinned file: {rel}")
        actual = sha256_file(p)
        _check(actual == expected, f"SHA-256 mismatch for side_102_aug/{rel}: got {actual}, expected {expected}")
        n += 1
    ra1_sums_path = ROUTED_A1_RES / "SHA256SUMS"
    _check(ra1_sums_path.exists(), f"Missing {ra1_sums_path}")
    got_ra1_sums = sha256_file(ra1_sums_path)
    _check(
        got_ra1_sums == ROUTED_A1_SHA256SUMS_SHA256,
        f"results_routed_a1/SHA256SUMS hash mismatch: got {got_ra1_sums}, pinned {ROUTED_A1_SHA256SUMS_SHA256}",
    )
    for line in ra1_sums_path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        expected, rel = line.split("  ", 1)
        p = (ROUTED_A1_RES / rel).resolve()
        _check(p.exists(), f"Missing results_routed_a1 pinned file: {rel}")
        actual = sha256_file(p)
        _check(actual == expected, f"SHA-256 mismatch for results_routed_a1/{rel}: got {actual}, expected {expected}")
        n += 1
    rn_sums_path = ROUTED_NEXT_RES / "SHA256SUMS"
    _check(rn_sums_path.exists(), f"Missing {rn_sums_path}")
    got_rn_sums = sha256_file(rn_sums_path)
    _check(
        got_rn_sums == ROUTED_NEXT_SHA256SUMS_SHA256,
        f"routed_next/results/SHA256SUMS hash mismatch: got {got_rn_sums}, pinned {ROUTED_NEXT_SHA256SUMS_SHA256}",
    )
    for line in rn_sums_path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        expected, rel = line.split("  ", 1)
        p = (ROUTED_NEXT_RES / rel).resolve()
        _check(p.exists(), f"Missing routed_next pinned file: {rel}")
        actual = sha256_file(p)
        _check(actual == expected, f"SHA-256 mismatch for routed_next/{rel}: got {actual}, expected {expected}")
        n += 1
    n6_sums_path = ROUTED_NEXT6_RES / "SHA256SUMS"
    _check(n6_sums_path.exists(), f"Missing {n6_sums_path}")
    got_n6_sums = sha256_file(n6_sums_path)
    _check(
        got_n6_sums == ROUTED_NEXT6_SHA256SUMS_SHA256,
        f"routed_next6/results/SHA256SUMS hash mismatch: got {got_n6_sums}, pinned {ROUTED_NEXT6_SHA256SUMS_SHA256}",
    )
    for line in n6_sums_path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        expected, rel = line.split("  ", 1)
        p = (ROUTED_NEXT6_RES / rel).resolve()
        _check(p.exists(), f"Missing routed_next6 pinned file: {rel}")
        actual = sha256_file(p)
        _check(actual == expected, f"SHA-256 mismatch for routed_next6/{rel}: got {actual}, expected {expected}")
        n += 1
    return n


def verify_compliance() -> None:
    c = json.loads((RES / "compliance_c1_c6.json").read_text())
    _check(c["all_passed"] is True, "compliance_c1_c6.json all_passed is not True")
    _check(c["scar_sha256"] == SCAR_SHA256, "compliance scar_sha256 mismatch")
    _check(c["evaluate_sha256"] == EVAL_SHA256, "compliance evaluate_sha256 mismatch")
    _check(c["C1"]["passed"] is True and c["C1"]["files_sha256_matched"] == 1220, "compliance C1 check failed")
    _check(c["C2_C3_C4"]["passed"] is True and c["C2_C3_C4"]["c4_skipped_rows"] == 0, "compliance C2/C3/C4 check failed")
    _check(c["C2_C3_C4"]["metrics_utils_max_diff"] <= 1e-9, "compliance metrics_utils_max_diff > 1e-9")
    _check(c["C5"]["passed"] is True and c["C5"]["violations_caught"] == 7, "compliance C5 check failed")
    _check(c["C6_K10"]["c6_passed"] is True and c["C6_K10"]["k10_passed"] is True, "compliance C6/K10 check failed")
    _check(c["C6_K10"]["k10_violations"] == 0, "compliance K10 violations != 0")


def verify_loso_and_tierb() -> dict:
    # 1. Always load and verify raw per-frame .csv.gz logs directly (independent of any summary JSON)
    rows = read_gz_rows(RES / "loso_per_frame.csv.gz")
    _check(len(rows) == 11730, f"Expected 11730 LOSO rows, got {len(rows)}")
    verify_known_pixel_identity(rows, "LOSO")
    grouped: dict[tuple[str, str], dict[str, list[dict]]] = {}
    for r in rows:
        tag = f"{r['kind']}_B{int(round(float(r['budget_frac']) * 100))}"
        grouped.setdefault((tag, r["method"]), {}).setdefault(r["sequence"], []).append(r)

    checked_cells = 0
    for tag, methods in EXPECTED_LOSO_METHODS.items():
        for mname in methods:
            _check((tag, mname) in grouped, f"Missing LOSO raw rows for {tag}/{mname}")
            by_seq = grouped[(tag, mname)]
            _check(set(by_seq.keys()) == set(EXPECTED_SCORED_COUNTS.keys()), f"Sequence set mismatch in {tag}/{mname}")
            for s, rs in by_seq.items():
                _check(len(rs) == EXPECTED_SCORED_COUNTS[s], f"Count mismatch {tag}/{mname}/{s}: {len(rs)}")
                _check(sum(int(x["over_budget"]) for x in rs) == 0, f"Budget overshoot in {tag}/{mname}/{s}")
                _check(sum(int(x["crashes"]) for x in rs) == 0, f"Crash in {tag}/{mname}/{s}")
                for col in ("PSNR", "nr0_PSNR", "SSIM", "coverage_90", "steep_p95_norm", "max_norm"):
                    _check(math.isfinite(mean_fin([parse_float(x[col]) for x in rs])), f"Non-finite {tag}/{mname}/{s}/{col}")
                checked_cells += 1

    # Stale-prior stress raw CSV.GZ (5 methods x 3 tags x 153 frames = 2295 rows)
    srows = read_gz_rows(RES / "stale_per_frame.csv.gz")
    _check(len(srows) == 2295, f"Expected 2295 stale rows, got {len(srows)}")
    s_grp: dict[tuple[str, str], dict[str, list[dict]]] = {}
    for r in srows:
        tag = f"{r['kind']}_B{int(round(float(r['budget_frac']) * 100))}"
        mname = r["method"][6:] if r["method"].startswith("stale_") else r["method"]
        s_grp.setdefault((tag, mname), {}).setdefault(r["sequence"], []).append(r)
    for tag in EXPECTED_STALE_TAGS:
        for mname in EXPECTED_STALE_METHODS:
            _check((tag, mname) in s_grp, f"Missing stale raw rows for {tag}/{mname}")
            _check(set(s_grp[(tag, mname)].keys()) == set(EXPECTED_STALE_COUNTS.keys()), f"Stale seq mismatch {tag}/{mname}")
            for s, cnt in EXPECTED_STALE_COUNTS.items():
                _check(len(s_grp[(tag, mname)][s]) == cnt, f"Stale count mismatch {tag}/{mname}/{s}")

    # Time-model sweeps raw CSV.GZ
    sw_rows = read_gz_rows(RES / "sweep_per_frame.csv.gz")
    _check(len(sw_rows) == 8211, f"Expected 8211 sweep rows, got {len(sw_rows)}")
    _check(sum(int(x["over_pvs"]) for x in sw_rows) == 0, "Sweep over_pvs != 0")
    sw_grp: dict[tuple, dict[str, list[dict]]] = {}
    for r in sw_rows:
        k = (r["kind"], round(float(r["B"]), 4), round(float(r["k_y"]), 4),
             round(float(r["k_s"]), 4), round(float(r["phi_xy"]), 4))
        sw_grp.setdefault(k, {}).setdefault(r["sequence"], []).append(r)

    # Tier B raw CSV.GZ checks (K5, K8, K4, K2, K7)
    k5_rows = read_gz_rows(RES / "tierb_k5_warp_per_frame.csv.gz")
    k8_rows = read_gz_rows(RES / "tierb_k8_pert_per_frame.csv.gz")
    k4_rows = read_gz_rows(RES / "tierb_k4_events_per_frame.csv.gz")
    k2_rows = read_gz_rows(RES / "tierb_k2_adaphop_per_frame.csv.gz")
    k7_rows = read_gz_rows(RES / "tierb_k7_latency_per_frame.csv.gz")
    _check(len(k5_rows) == 1564, f"Expected 1564 k5 rows, got {len(k5_rows)}")
    _check(len(k8_rows) == 1173, f"Expected 1173 k8 rows, got {len(k8_rows)}")
    _check(len(k4_rows) == 711, f"Expected 711 k4 rows, got {len(k4_rows)}")
    _check(len(k2_rows) == 384, f"Expected 384 k2 rows, got {len(k2_rows)}")
    _check(len(k7_rows) == 78, f"Expected 78 k7 rows, got {len(k7_rows)}")

    k5_grp: dict[tuple, list[dict]] = {}
    for r in k5_rows:
        k5_grp.setdefault((round(float(r["amp"]), 4), r["sequence"]), []).append(r)
    k8_grp: dict[tuple, list[dict]] = {}
    for r in k8_rows:
        k8_grp.setdefault((r["label"], r["sequence"]), []).append(r)
    k4_grp: dict[tuple, list[dict]] = {}
    for r in k4_rows:
        k4_grp.setdefault((r["sequence"], round(float(r["height_frac"]), 4), round(float(r["fwhm"]), 4)), []).append(r)
    k2_grp: dict[tuple, list[dict]] = {}
    for r in k2_rows:
        k2_grp.setdefault((round(float(r["base_h"]), 4), round(float(r["phi_z"]), 4), r["sequence"]), []).append(r)

    phys_table = compute_physical_seconds_table()

    # 2. Optional fail-loud cross-check against derived pvs_loso_summary.json if present
    summary_path = RES / "pvs_loso_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        _check(summary["scar_sha256"] == SCAR_SHA256, "pvs_loso_summary scar_sha256 mismatch")
        _check(summary["evaluate_sha256"] == EVAL_SHA256, "pvs_loso_summary evaluate_sha256 mismatch")
        _check(sum(summary["scored_sequences"].values()) == 391, "pvs_loso_summary scored_sequences != 391")
        _check(sum(summary["stale_sequences"].values()) == 153, "pvs_loso_summary stale_sequences != 153")
        _check(summary["physical_seconds_table"] == phys_table, "pvs_loso_summary physical_seconds_table mismatch")

        comp_keys = {"pvs_vs_uniform", "pvs_vs_rot_fused", "pvs_vs_slads_erd", "pvs_vs_gp_kriging"}
        for tag, d in summary["loso"].items():
            for mname, mobj in d.items():
                if mname in comp_keys:
                    continue
                by_seq = grouped[(tag, mname)]
                for s, rs in by_seq.items():
                    exp_s = mobj["per_sequence"][s]
                    for col in ("PSNR", "nr0_PSNR", "SSIM", "nr0_SSIM", "full_PSNR", "MAE", "NRMSE",
                                "max_error", "gradient_Pearson", "uncertainty_vs_error_Pearson",
                                "coverage_90", "nr0_coverage_90", "steep_mae_norm", "steep_p95_norm"):
                        check_close(f"{tag}/{mname}/{s}/{col}", mean_fin([parse_float(x[col]) for x in rs]), exp_s[col])
                    check_close(
                        f"{tag}/{mname}/{s}/cov90_med",
                        median_fin([parse_float(x["coverage_90"]) for x in rs]),
                        exp_s["coverage_90_median"],
                    )
                    _check(sum(int(x["over_budget"]) for x in rs) == exp_s["over_budget_frames"] == 0, f"over_budget mismatch {tag}/{mname}/{s}")
                    _check(sum(int(x["crashes"]) for x in rs) == exp_s["crashes_total"] == 0, f"crashes mismatch {tag}/{mname}/{s}")
                for col in ("PSNR", "nr0_PSNR", "SSIM", "nr0_SSIM", "coverage_90", "nr0_coverage_90",
                            "uncertainty_vs_error_Pearson", "steep_mae_norm", "steep_p95_norm"):
                    got_m = mean_fin([mobj["per_sequence"][s][col] for s in EXPECTED_SCORED_COUNTS])
                    check_close(f"{tag}/{mname}/mean/{col}", got_m, mobj["mean_of_seq_means"][col])

            for comp_key, base_m in (("pvs_vs_uniform", "uniform"),
                                     ("pvs_vs_rot_fused", "uniform_rotating_fused"),
                                     ("pvs_vs_slads_erd", "slads_erd"),
                                     ("pvs_vs_gp_kriging", "gp_kriging")):
                gobj = d[comp_key]
                for s in EXPECTED_SCORED_COUNTS:
                    pr = sorted(grouped[(tag, "pvs")][s], key=lambda x: int(x["frame_index"]))
                    br = sorted(grouped[(tag, base_m)][s], key=lambda x: int(x["frame_index"]))
                    da = [parse_float(a["PSNR"]) - parse_float(b["PSNR"]) for a, b in zip(pr, br)]
                    dn = [parse_float(a["nr0_PSNR"]) - parse_float(b["nr0_PSNR"]) for a, b in zip(pr, br)]
                    check_close(f"{tag}/{comp_key}/{s}/dAll", mean_fin(da), gobj["per_sequence"][s]["dPSNR_all"])
                    check_close(f"{tag}/{comp_key}/{s}/dNr0", mean_fin(dn), gobj["per_sequence"][s]["dPSNR_nr0"])
                    _check(sum(1 for v in da if v > 0) == gobj["per_sequence"][s]["wins_all"], f"wins_all mismatch {tag}/{comp_key}/{s}")
                check_close(
                    f"{tag}/{comp_key}/mean_all",
                    mean_fin([gobj["per_sequence"][s]["dPSNR_all"] for s in EXPECTED_SCORED_COUNTS]),
                    gobj["mean_dPSNR_all"],
                )
                check_close(
                    f"{tag}/{comp_key}/mean_nr0",
                    mean_fin([gobj["per_sequence"][s]["dPSNR_nr0"] for s in EXPECTED_SCORED_COUNTS]),
                    gobj["mean_dPSNR_nr0"],
                )

        for tag, d in summary["stale_stress"].items():
            for mname, mobj in d.items():
                for s, rs in s_grp[(tag, mname)].items():
                    check_close(
                        f"stale/{tag}/{mname}/{s}/PSNR",
                        mean_fin([parse_float(x["PSNR"]) for x in rs]),
                        mobj["per_sequence"][s]["PSNR"],
                    )

        for sw in summary["time_sweep"]:
            if not sw["feasible"]:
                continue
            k = (sw["kind"], round(float(sw["B"]), 4), round(float(sw["k_y"]), 4),
                 round(float(sw["k_s"]), 4), round(float(sw["phi_xy"]), 4))
            for s, sobj in sw["per_seq"].items():
                rs = sw_grp[k][s]
                check_close(f"sweep/{k}/{s}/gain_all", mean_fin([parse_float(x["gain_all"]) for x in rs]), sobj["gain_all"])
                check_close(f"sweep/{k}/{s}/gain_nr0", mean_fin([parse_float(x["gain_nr0"]) for x in rs]), sobj["gain_nr0"])
                _check(sum(int(x["over_pvs"]) for x in rs) == sobj["over_pvs"] == 0, f"sweep over_pvs mismatch {k}/{s}")

        for item in summary["tier_b"]["k5_nonrigid_warp"]:
            rs = k5_grp[(round(float(item["amp"]), 4), item["seq"])]
            for col in ("raster_uniform", "raster_pvs_spatial", "raster_pvs",
                        "hopping_uniform", "hopping_pvs_spatial", "hopping_pvs", "hopping_mode2_upper"):
                check_close(f"k5/{item['amp']}/{item['seq']}/{col}", mean_fin([parse_float(x[col]) for x in rs]), item[col])

        for item in summary["tier_b"]["k8_raster_perturbations"]:
            rs = k8_grp[(item["label"], item["seq"])]
            check_close(f"k8/{item['label']}/{item['seq']}/pvs", mean_fin([parse_float(x["pvs_psnr"]) for x in rs]), item["pvs_psnr"])
            check_close(f"k8/{item['label']}/{item['seq']}/unif", mean_fin([parse_float(x["unif_psnr"]) for x in rs]), item["unif_psnr"])
            check_close(f"k8/{item['label']}/{item['seq']}/gain", mean_fin([parse_float(x["gain"]) for x in rs]), item["gain"])

        for seq_obj in summary["tier_b"]["k4_injected_events"]:
            s = seq_obj["seq"]
            for cobj in seq_obj["combos"]:
                rs = k4_grp[(s, round(float(cobj["height_frac"]), 4), round(float(cobj["fwhm"]), 4))]
                _check(sum(int(x["n_bumps"]) for x in rs) == cobj["n_bumps"], f"k4 n_bumps mismatch {s}")
                _check(sum(int(x["n_crossed"]) for x in rs) == cobj["n_crossed"], f"k4 n_crossed mismatch {s}")
                _check(sum(int(x["n_flagged"]) for x in rs) == cobj["n_flagged"], f"k4 n_flagged mismatch {s}")

        for item in summary["tier_b"]["k2_adaptive_hop"]:
            rs = k2_grp[(round(float(item["base_h"]), 4), round(float(item["phi_z"]), 4), item["seq"])]
            _check(sum(int(x["pvs_crashes"]) for x in rs) == item["pvs_crashes"], f"k2 pvs_crashes mismatch {item['seq']}")
            _check(sum(int(x["unif_crashes"]) for x in rs) == item["unif_crashes"], f"k2 unif_crashes mismatch {item['seq']}")
            check_close(f"k2/{item['base_h']}/{item['phi_z']}/{item['seq']}/pvs",
                        mean_fin([parse_float(x["pvs_psnr"]) for x in rs]), item["pvs_psnr"])
            check_close(f"k2/{item['base_h']}/{item['phi_z']}/{item['seq']}/unif",
                        mean_fin([parse_float(x["unif_psnr"]) for x in rs]), item["unif_psnr"])

        for kind in ("raster", "hopping"):
            sub = [x for x in k7_rows if x["kind"] == kind]
            k7j = summary["tier_b"]["k7_latency_single_core"][kind]
            _check(len(sub) == k7j["n_frames"], f"k7 n_frames mismatch {kind}")
            check_close(
                f"k7/{kind}/plan_med",
                median_fin([parse_float(x["plan_s"]) for x in sub]),
                k7j["plan_median_s"],
            )
            if "decision_median_of_frame_medians" in k7j:
                check_close(
                    f"k7/{kind}/dec_med_of_meds",
                    median_fin([parse_float(x["dec_med"]) for x in sub]),
                    k7j["decision_median_of_frame_medians"],
                )

    return {
        "loso_rows": len(rows),
        "stale_rows": len(srows),
        "sweep_rows": len(sw_rows),
        "tierb_rows": len(k5_rows) + len(k8_rows) + len(k4_rows) + len(k2_rows) + len(k7_rows),
        "checked_seq_cells": checked_cells,
        "loso_grouped": grouped,
        "k2_rows": k2_rows,
        "k8_rows": k8_rows,
        "k4_rows": k4_rows,
        "k7_rows": k7_rows,
        "physical_seconds_table": phys_table,
    }


def verify_k3() -> dict:
    # 1. Always load and verify raw per-case K=3 .csv.gz log directly
    rows = read_gz_rows(RES / "k3_10recipes_per_case.csv.gz")
    expected_total = 5900 * len(EXPECTED_K3_REGIMES) * len(EXPECTED_K3_FILLERS)
    _check(len(rows) == expected_total, f"Expected {expected_total} K=3 rows, got {len(rows)}")

    by_rf: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        by_rf.setdefault((r["regime"], r["filler"]), []).append(r)

    regimes = sorted({r["regime"] for r in rows})
    fillers = sorted({r["filler"] for r in rows})
    _check(regimes == EXPECTED_K3_REGIMES, f"Unexpected K=3 regimes: {regimes}")
    _check(fillers == EXPECTED_K3_FILLERS, f"Unexpected K=3 fillers: {fillers}")
    for reg in regimes:
        for m in fillers:
            rs = by_rf[(reg, m)]
            _check(len(rs) == 5900, f"Expected 5900 rows for {reg}/{m}, got {len(rs)}")
            rc_counts: dict[str, int] = {}
            for x in rs:
                rc_counts[x["recipe"]] = rc_counts.get(x["recipe"], 0) + 1
            _check(sorted(rc_counts.keys()) == EXPECTED_K3_RECIPES, f"Unexpected K=3 recipes for {reg}/{m}")
            for rc in EXPECTED_K3_RECIPES:
                _check(rc_counts[rc] == 590, f"Expected 590 rows for {reg}/{m}/{rc}, got {rc_counts[rc]}")

    # 2. Optional fail-loud cross-check against derived k3_10recipes_summary.json if present
    k3_path = RES / "k3_10recipes_summary.json"
    if k3_path.exists():
        k3 = json.loads(k3_path.read_text())
        _check(k3["scar_sha256"] == SCAR_SHA256, "k3 summary scar_sha256 mismatch")
        _check(k3["evaluate_sha256"] == EVAL_SHA256, "k3 summary evaluate_sha256 mismatch")
        _check(k3["n_images"] == 590 and k3["n_recipes"] == 10 and k3["n_cases_per_filler"] == 5900, "k3 summary dimensions mismatch")
        for reg, robj_all in k3["regimes"].items():
            for m, fobj in robj_all.items():
                rs = by_rf[(reg, m)]
                for col in ("PSNR", "nr0_PSNR", "SSIM", "nr0_SSIM", "coverage_90", "nr0_coverage_90",
                            "uncertainty_vs_error_Pearson", "spectrum_error"):
                    check_close(f"k3/{reg}/{m}/pooled/{col}", mean_fin([parse_float(x[col]) for x in rs]), fobj["pooled"][col])
                _check(sum(int(x["n_clipped_px"]) for x in rs) == fobj["pooled"]["clipped_px_total"], f"k3 clipped_px_total mismatch {reg}/{m}")
                for rc, robj in fobj["per_recipe"].items():
                    sub = [x for x in rs if x["recipe"] == rc]
                    _check(len(sub) == 590, f"k3 recipe count mismatch {reg}/{m}/{rc}")
                    for col in ("PSNR", "nr0_PSNR", "SSIM", "coverage_90"):
                        check_close(f"k3/{reg}/{m}/{rc}/{col}", mean_fin([parse_float(x[col]) for x in sub]), robj[col])
                bands = {
                    "low_0_20": [x for x in rs if float(x["coverage"]) < 0.20],
                    "mid_20_55": [x for x in rs if 0.20 <= float(x["coverage"]) < 0.55],
                    "high_55_100": [x for x in rs if float(x["coverage"]) >= 0.55],
                }
                for bname, sub in bands.items():
                    _check(len(sub) == fobj["per_coverage_band"][bname]["n"], f"k3 band count mismatch {reg}/{m}/{bname}")
                    check_close(
                        f"k3/{reg}/{m}/{bname}/PSNR",
                        mean_fin([parse_float(x["PSNR"]) for x in sub]),
                        fobj["per_coverage_band"][bname]["PSNR"],
                    )
    # 3. Load and verify the two Ayar et al. (2025) Partial-CNN team re-implementation logs (ported from fb0f080)
    for fname, exp_sha in AYAR_RAW_SHA256.items():
        p = AYAR_RES / fname
        _check(p.exists(), f"Missing ported Ayar raw log: {p}")
        _check(sha256_file(p) == exp_sha, f"SHA-256 mismatch for {fname}")
    ayar_paper = read_gz_rows(AYAR_RES / "ayar_faithful_per_case_paper.csv.gz")
    ayar_10rec = read_gz_rows(AYAR_RES / "ayar_faithful_per_case_10recipe.csv.gz")
    ayar_pl = read_gz_rows(AYAR_RES / "ayar_faithful_paperlike_per_case_paper.csv.gz")
    verify_known_pixel_identity(rows, "K3_pvs_hw")
    verify_known_pixel_identity(ayar_paper, "K3_ayar_paper")
    verify_known_pixel_identity(ayar_10rec, "K3_ayar_10recipe")
    for part, exp_f in ((ayar_paper, "ayar2025_pcnn_paper"), (ayar_10rec, "ayar2025_pcnn_10recipe")):
        _check(len(part) == 11800, f"Expected 11800 rows for {exp_f}, got {len(part)}")
        _check({r["filler"] for r in part} == {exp_f}, f"Unexpected fillers in {exp_f} CSV")
        for r in part:
            by_rf.setdefault((r["regime"], r["filler"]), []).append(r)
        for reg in EXPECTED_K3_REGIMES:
            rs = by_rf[(reg, exp_f)]
            bm = {x["image"]: x for x in by_rf[(reg, "biharmonic")]}
            _check({x["image"] for x in rs} == set(bm.keys()), f"{reg}/{exp_f}: stems differ from biharmonic")
            for x in rs:
                b = bm[x["image"]]
                _check(
                    abs(parse_float(x["missing_fraction"]) - parse_float(b["missing_fraction"])) < 1e-9
                    and x["fold"] == b["fold"]
                    and x["recipe"] == b["recipe"],
                    f"{reg}/{exp_f}/{x['image']}: case/mask/fold mismatch vs biharmonic",
                )

    pl_by: dict[str, list[dict]] = {}
    for r in ayar_pl:
        pl_by.setdefault(r["filler"], []).append(r)
    for pf in ("ayar2025_pcnn_paper", "ayar2025_pcnn_10recipe", "biharmonic", "linear"):
        _check(pf in pl_by and len(pl_by[pf]) == 590, f"Paper-like {pf}: missing or != 590 rows")
        verify_known_pixel_identity(pl_by[pf], f"paperlike/{pf}")

    # 4. Load and verify equal-augmentation author-network arm A1 (side_102_aug/aug_flips, cc7c5ac)
    ev_a1 = (AUG_FLIPS_RES / "evaluate_stdout_aug_flips.txt").read_text(encoding="utf-8")
    a1_ev_blocks = [b for b in ev_a1.split("=== ") if b.strip()]
    _check(len(a1_ev_blocks) == 5, f"Expected 5 evaluate blocks in evaluate_stdout_aug_flips.txt, got {len(a1_ev_blocks)}")
    for b in a1_ev_blocks:
        exp_n = 590 if b.startswith("paperlike_") else 5900
        _check(f"Evaluated {exp_n} image(s)" in b and ", skipped" not in b, f"A1 evaluate stdout block error: {b[:60]!r}")

    a1_10r = read_gz_rows(AUG_FLIPS_RES / "aug_flips_per_case_10recipe.csv.gz")
    _check(len(a1_10r) == 5900, f"Expected 5900 rows for {A1_FILLER}, got {len(a1_10r)}")
    _check({r["filler"] for r in a1_10r} == {A1_FILLER}, f"Unexpected fillers in A1 10-recipe CSV")
    _check({r["regime"] for r in a1_10r} == {"ungated"}, f"Unexpected regimes in A1 10-recipe CSV")
    verify_known_pixel_identity(a1_10r, f"K3_{A1_FILLER}")
    bm_u = {x["image"]: x for x in by_rf[("ungated", "biharmonic")]}
    _check({x["image"] for x in a1_10r} == set(bm_u.keys()), f"ungated/{A1_FILLER}: stems differ from biharmonic")
    for x in a1_10r:
        mf = parse_float(x["missing_fraction"])
        cov = parse_float(x["coverage"])
        _check(abs(mf - cov) <= 1e-4, f"A1 10-recipe {x['image']}: missing_fraction {mf} != coverage {cov} (tol 1e-4)")
        b = bm_u[x["image"]]
        _check(
            abs(mf - parse_float(b["missing_fraction"])) < 1e-9
            and x["fold"] == b["fold"]
            and x["recipe"] == b["recipe"],
            f"ungated/{A1_FILLER}/{x['image']}: case/mask/fold mismatch vs biharmonic",
        )
        by_rf.setdefault(("ungated", A1_FILLER), []).append(x)

    a1_pl = read_gz_rows(AUG_FLIPS_RES / "aug_flips_paperlike_per_case.csv.gz")
    _check(len(a1_pl) == 1770, f"Expected 1770 rows in A1 paper-like CSV, got {len(a1_pl)}")
    a1_pl_by: dict[str, list[dict]] = {}
    for r in a1_pl:
        a1_pl_by.setdefault(r["filler"], []).append(r)
    old_pl_bih = {x["image"]: x for x in pl_by["biharmonic"]}
    for f_anc in ("biharmonic", "linear"):
        _check(f_anc in a1_pl_by and len(a1_pl_by[f_anc]) == 590, f"A1 paper-like anchor {f_anc} != 590 rows")
        old_m = {x["image"]: x for x in pl_by[f_anc]}
        for x in a1_pl_by[f_anc]:
            o = old_m[x["image"]]
            _check(
                abs(parse_float(x["missing_fraction"]) - parse_float(o["missing_fraction"])) <= 1e-4,
                f"A1 paper-like anchor {f_anc}/{x['image']}: missing_fraction mismatch vs coverage",
            )
            for col in ("PSNR", "full_PSNR", "SSIM"):
                _check(
                    f"{parse_float(x[col]):.6g}" == f"{parse_float(o[col]):.6g}",
                    f"A1 paper-like anchor {f_anc}/{x['image']}/{col} mismatch",
                )
    _check(A1_FILLER in a1_pl_by and len(a1_pl_by[A1_FILLER]) == 590, f"Paper-like {A1_FILLER}: missing or != 590 rows")
    for x in a1_pl_by[A1_FILLER]:
        mf = parse_float(x["missing_fraction"])
        ref_mf = parse_float(old_pl_bih[x["image"]]["missing_fraction"])
        _check(0.30 <= mf <= 0.35 and abs(mf - ref_mf) <= 1e-4, f"A1 paper-like {x['image']}: missing_fraction {mf} != coverage {ref_mf}")
    verify_known_pixel_identity(a1_pl_by[A1_FILLER], f"paperlike/{A1_FILLER}")
    pl_by[A1_FILLER] = a1_pl_by[A1_FILLER]

    # Verify A1 per-fold training logs match A0 init_hash and optimizer step counts
    a1_steps: list[int] = []
    for k in (0, 1, 2):
        a0_recs = [json.loads(ln) for ln in (AYAR_RES / "logs" / f"train_paper_fold_{k}.jsonl").read_text().splitlines() if ln.strip()]
        a1_recs = [json.loads(ln) for ln in (AUG_FLIPS_RES / "logs" / f"train_paper_fold_{k}.jsonl").read_text().splitlines() if ln.strip()]
        h0, h1 = a0_recs[0], a1_recs[0]
        s0 = next(x for x in a0_recs if "saved" in x)["final"]["steps_completed"]
        s1 = next(x for x in a1_recs if "saved" in x)["final"]["steps_completed"]
        _check(h1.get("aug") == "flips" and h1["test_images_seen"] == 0, f"A1 fold {k}: aug/test_images_seen check failed")
        _check(h1["init_hash"] == h0["init_hash"], f"A1 fold {k}: init_hash mismatch vs A0")
        _check(s1 == s0, f"A1 fold {k}: steps_completed {s1} != A0 {s0}")
        a1_steps.append(s1)

    # 5. Load and verify partial A2 arm (side_102_aug/aug_rot8, 4970ba9: folds 1 & 2 only, 6 of 18 sequences)
    for k, exp_10, exp_pl in ((1, 3030, 303), (2, 1440, 144)):
        ev_a2 = (AUG_ROT8_RES / f"evaluate_stdout_aug_rot8_fold{k}.txt").read_text(encoding="utf-8")
        a2_blocks = [b for b in ev_a2.split("=== ") if b.strip()]
        _check(len(a2_blocks) == 5, f"Expected 5 evaluate blocks in A2 fold {k} stdout, got {len(a2_blocks)}")
        for b in a2_blocks:
            exp_n = exp_pl if b.startswith("paperlike_") else exp_10
            _check(f"Evaluated {exp_n} image(s)" in b and ", skipped" not in b, f"A2 fold {k} stdout block error: {b[:60]!r}")

    a2_10r = (
        read_gz_rows(AUG_ROT8_RES / "aug_rot8_per_case_10recipe_fold1.csv.gz")
        + read_gz_rows(AUG_ROT8_RES / "aug_rot8_per_case_10recipe_fold2.csv.gz")
    )
    _check(len(a2_10r) == 4470, f"Expected 4470 rows for partial {A2_FILLER}, got {len(a2_10r)}")
    _check({r["filler"] for r in a2_10r} == {A2_FILLER}, f"Unexpected fillers in A2 10-recipe CSV")
    _check({r["regime"] for r in a2_10r} == {"ungated"}, f"Unexpected regimes in A2 10-recipe CSV")
    _check({r["fold"] for r in a2_10r} == {"1", "2"}, f"Unexpected folds in A2 10-recipe CSV")
    verify_known_pixel_identity(a2_10r, f"K3_{A2_FILLER}")
    for x in a2_10r:
        mf = parse_float(x["missing_fraction"])
        cov = parse_float(x["coverage"])
        _check(abs(mf - cov) <= 1e-4, f"A2 10-recipe {x['image']}: missing_fraction {mf} != coverage {cov} (tol 1e-4)")
        b = bm_u[x["image"]]
        _check(
            abs(mf - parse_float(b["missing_fraction"])) < 1e-9
            and x["fold"] == b["fold"]
            and x["recipe"] == b["recipe"],
            f"ungated/{A2_FILLER}/{x['image']}: case/mask/fold mismatch vs biharmonic",
        )
        by_rf.setdefault(("ungated", A2_FILLER), []).append(x)

    a2_pl = (
        read_gz_rows(AUG_ROT8_RES / "aug_rot8_paperlike_per_case_fold1.csv.gz")
        + read_gz_rows(AUG_ROT8_RES / "aug_rot8_paperlike_per_case_fold2.csv.gz")
    )
    _check(len(a2_pl) == 1341, f"Expected 1341 rows in A2 paper-like CSVs, got {len(a2_pl)}")
    a2_pl_by: dict[str, list[dict]] = {}
    for r in a2_pl:
        a2_pl_by.setdefault(r["filler"], []).append(r)
    for f_anc in ("biharmonic", "linear"):
        _check(f_anc in a2_pl_by and len(a2_pl_by[f_anc]) == 447, f"A2 paper-like anchor {f_anc} != 447 rows")
        old_m = {x["image"]: x for x in pl_by[f_anc]}
        for x in a2_pl_by[f_anc]:
            o = old_m[x["image"]]
            _check(
                abs(parse_float(x["missing_fraction"]) - parse_float(o["missing_fraction"])) <= 1e-4,
                f"A2 paper-like anchor {f_anc}/{x['image']}: missing_fraction mismatch vs coverage",
            )
            for col in ("PSNR", "full_PSNR", "SSIM"):
                _check(
                    f"{parse_float(x[col]):.6g}" == f"{parse_float(o[col]):.6g}",
                    f"A2 paper-like anchor {f_anc}/{x['image']}/{col} mismatch",
                )
    _check(A2_FILLER in a2_pl_by and len(a2_pl_by[A2_FILLER]) == 447, f"Paper-like {A2_FILLER}: missing or != 447 rows")
    for x in a2_pl_by[A2_FILLER]:
        mf = parse_float(x["missing_fraction"])
        ref_mf = parse_float(old_pl_bih[x["image"]]["missing_fraction"])
        _check(0.30 <= mf <= 0.35 and abs(mf - ref_mf) <= 1e-4, f"A2 paper-like {x['image']}: missing_fraction {mf} != coverage {ref_mf}")
    verify_known_pixel_identity(a2_pl_by[A2_FILLER], f"paperlike/{A2_FILLER}")
    pl_by[A2_FILLER] = a2_pl_by[A2_FILLER]

    a2_steps: list[int] = []
    for k in (1, 2):
        a0_recs = [json.loads(ln) for ln in (AYAR_RES / "logs" / f"train_paper_fold_{k}.jsonl").read_text().splitlines() if ln.strip()]
        a2_recs = [json.loads(ln) for ln in (AUG_ROT8_RES / "logs" / f"train_paper_fold_{k}.jsonl").read_text().splitlines() if ln.strip()]
        h0, h2 = a0_recs[0], a2_recs[0]
        s0 = next(x for x in a0_recs if "saved" in x)["final"]["steps_completed"]
        s2 = next(x for x in a2_recs if "saved" in x)["final"]["steps_completed"]
        _check(h2.get("aug") == "rot8" and h2["test_images_seen"] == 0, f"A2 fold {k}: aug/test_images_seen check failed")
        _check(h2["init_hash"] == h0["init_hash"], f"A2 fold {k}: init_hash mismatch vs A0")
        _check(s2 == s0, f"A2 fold {k}: steps_completed {s2} != A0 {s0}")
        a2_steps.append(s2)

    all_fillers = sorted(fillers + ["ayar2025_pcnn_paper", A1_FILLER, A2_FILLER, "ayar2025_pcnn_10recipe"])
    return {
        "k3_rows": len(rows) + len(ayar_paper) + len(ayar_10rec) + len(a1_10r) + len(a2_10r),
        "regimes": regimes,
        "fillers": all_fillers,
        "by_rf": by_rf,
        "paperlike_by": pl_by,
        "a1_steps": a1_steps,
        "a2_steps": a2_steps,
    }


def verify_routed_factorial() -> dict:
    """Load and verify ported routed + factorial + flip-trained routed-A1 raw .csv.gz logs strictly from raw data."""
    for fname, exp_sha in ROUTED_RAW_SHA256.items():
        p = ROUTED_RES / fname
        _check(p.exists(), f"Missing ported routed/factorial raw log: {p}")
        _check(sha256_file(p) == exp_sha, f"SHA-256 mismatch for routed log {fname}")
    fac_prim = read_gz_rows(ROUTED_RES / "primary_per_frame.csv.gz")
    org_def = read_gz_rows(ROUTED_RES / "org_default_per_frame.csv.gz")
    rt_prim = read_gz_rows(ROUTED_RES / "routed_primary_per_frame.csv.gz")
    fac_stale = read_gz_rows(ROUTED_RES / "stale_per_frame.csv.gz")
    rt_stale = read_gz_rows(ROUTED_RES / "routed_stale_per_frame.csv.gz")
    ra1_prim = read_gz_rows(ROUTED_A1_RES / "routed_a1_primary_per_frame.csv.gz")
    ra1_stale = read_gz_rows(ROUTED_A1_RES / "routed_a1_stale_per_frame.csv.gz")
    _check(len(fac_prim) == 8602, f"Expected 8602 factorial primary rows, got {len(fac_prim)}")
    _check(len(org_def) == 2346, f"Expected 2346 org_default rows, got {len(org_def)}")
    _check(len(rt_prim) == 782, f"Expected 782 routed primary rows, got {len(rt_prim)}")
    _check(len(fac_stale) == 2754, f"Expected 2754 factorial stale rows, got {len(fac_stale)}")
    _check(len(rt_stale) == 306, f"Expected 306 routed stale rows, got {len(rt_stale)}")
    _check(len(ra1_prim) == 1564, f"Expected 1564 routed-A1 primary rows, got {len(ra1_prim)}")
    _check(len(ra1_stale) == 612, f"Expected 612 routed-A1 stale rows, got {len(ra1_stale)}")

    # Coverage check (<= 1e-4) and over_budget=0 on every scored routed-A1 row (primary + stale)
    for label, rlist in (("routed_a1_primary", ra1_prim), ("routed_a1_stale", ra1_stale)):
        verify_known_pixel_identity(rlist, label)
        _check(sum(int(x["over_budget"]) for x in rlist) == 0, f"{label}: over_budget != 0")
        for r in rlist:
            mf = parse_float(r["missing_fraction"])
            mc = parse_float(r["mask_coverage"])
            _check(abs(mf - mc) <= 1e-4, f"{label}/{r['budget_tag']}/{r['arm']}/{r['sequence']}/t={r['frame_index']}: missing_fraction {mf} != mask_coverage {mc}")

    # Verify control A0 rows in routed_a1 reproduce 025362f exactly and A1 rows match masks exactly
    ra1_prim_a1 = [r for r in ra1_prim if r["arm"] == ROUTED_ARM]
    ra1_prim_ctrl = [r for r in ra1_prim if r["arm"] == PREV_ROUTED_ARM]
    ra1_stale_a1 = [r for r in ra1_stale if r["arm"] == ROUTED_ARM]
    ra1_stale_ctrl = [r for r in ra1_stale if r["arm"] == PREV_ROUTED_ARM]
    _check(len(ra1_prim_a1) == 782 and len(ra1_prim_ctrl) == 782, "routed-A1 primary arm split mismatch")
    _check(len(ra1_stale_a1) == 306 and len(ra1_stale_ctrl) == 306, "routed-A1 stale arm split mismatch")
    for label, ref_rows, ctrl_rows, a1_rows in (
        ("primary", rt_prim, ra1_prim_ctrl, ra1_prim_a1),
        ("stale", rt_stale, ra1_stale_ctrl, ra1_stale_a1),
    ):
        ref_map = {(r["budget_tag"], r["sequence"], int(r["frame_index"])): r for r in ref_rows}
        ctrl_map = {(r["budget_tag"], r["sequence"], int(r["frame_index"])): r for r in ctrl_rows}
        a1_map = {(r["budget_tag"], r["sequence"], int(r["frame_index"])): r for r in a1_rows}
        _check(set(ref_map) == set(ctrl_map) == set(a1_map), f"routed-A1 {label} key set mismatch")
        for k, rr in ref_map.items():
            cr, ar = ctrl_map[k], a1_map[k]
            for col in ("PSNR", "full_PSNR", "SSIM", "missing_fraction"):
                _check(abs(parse_float(cr[col]) - parse_float(rr[col])) <= 1e-12, f"routed-A1 {label} control mismatch {k}/{col}")
            _check(abs(parse_float(ar["missing_fraction"]) - parse_float(rr["missing_fraction"])) <= 1e-9, f"routed-A1 {label} mask mismatch {k}")

    all_prim = fac_prim + rt_prim + ra1_prim_a1
    all_stale = fac_stale + rt_stale + ra1_stale_a1

    # Verify promoted D2 4-flip TTA candidate raw logs (routed_next) strictly from raw .csv.gz
    rn_prim = read_gz_rows(ROUTED_NEXT_RES / "routed_next_primary_per_frame.csv.gz")
    rn_stale = read_gz_rows(ROUTED_NEXT_RES / "routed_next_stale_per_frame.csv.gz")
    _check(len(rn_prim) == 1564, f"Expected 1564 routed_next primary rows, got {len(rn_prim)}")
    _check(len(rn_stale) == 612, f"Expected 612 routed_next stale rows, got {len(rn_stale)}")
    for label, rlist in (("routed_next_primary", rn_prim), ("routed_next_stale", rn_stale)):
        verify_known_pixel_identity(rlist, label)
        _check(sum(int(x["over_budget"]) for x in rlist) == 0, f"{label}: over_budget != 0")
        for r in rlist:
            mf = parse_float(r["missing_fraction"])
            mc = parse_float(r["mask_coverage"])
            _check(abs(mf - mc) <= 1e-4, f"{label}/{r['budget_tag']}/{r['arm']}/{r['sequence']}/t={r['frame_index']}: missing_fraction {mf} != mask_coverage {mc}")
    rn_prim_var = [r for r in rn_prim if r["arm"] == TTA_ROUTED_ARM]
    rn_prim_ctrl = [r for r in rn_prim if r["arm"] == ROUTED_ARM]
    rn_stale_var = [r for r in rn_stale if r["arm"] == TTA_ROUTED_ARM]
    rn_stale_ctrl = [r for r in rn_stale if r["arm"] == ROUTED_ARM]
    _check(len(rn_prim_var) == 782 and len(rn_prim_ctrl) == 782, "routed_next primary arm split mismatch")
    _check(len(rn_stale_var) == 306 and len(rn_stale_ctrl) == 306, "routed_next stale arm split mismatch")
    for label, ref_rows, ctrl_rows, var_rows in (
        ("primary", ra1_prim_a1, rn_prim_ctrl, rn_prim_var),
        ("stale", ra1_stale_a1, rn_stale_ctrl, rn_stale_var),
    ):
        ref_map = {(r["budget_tag"], r["sequence"], int(r["frame_index"])): r for r in ref_rows}
        ctrl_map = {(r["budget_tag"], r["sequence"], int(r["frame_index"])): r for r in ctrl_rows}
        var_map = {(r["budget_tag"], r["sequence"], int(r["frame_index"])): r for r in var_rows}
        _check(set(ref_map) == set(ctrl_map) == set(var_map), f"routed_next {label} key set mismatch")
        for k, rr in ref_map.items():
            cr, vr = ctrl_map[k], var_map[k]
            for col in ("PSNR", "full_PSNR", "SSIM", "missing_fraction"):
                _check(abs(parse_float(cr[col]) - parse_float(rr[col])) <= 1e-12, f"routed_next {label} control mismatch {k}/{col}")
            _check(abs(parse_float(vr["missing_fraction"]) - parse_float(rr["missing_fraction"])) <= 1e-9, f"routed_next {label} mask mismatch {k}")
    for btag, check_lo in (("B50", True), ("B25", False)):
        vp = [r for r in rn_prim_var if r["budget_tag"] == btag]
        cp = [r for r in rn_prim_ctrl if r["budget_tag"] == btag]
        st_f = _routed_boot_pair(vp, cp, "full_PSNR")
        st_m = _routed_boot_pair(vp, cp, "PSNR")
        if check_lo:
            _check(st_f["lo_eq"] > 0.0 and st_m["lo_eq"] > 0.0, f"routed_next {btag} KEEP bar failed")
        else:
            _check(st_f["hi_eq"] >= 0.0 and st_m["hi_eq"] >= 0.0, f"routed_next {btag} no-loss bar failed")
    all_prim = all_prim + rn_prim_var
    all_stale = all_stale + rn_stale_var

    # Submitted method (next6: 2/3 A1 + 1/3 A0 4-flip + damped obs-row residual) strictly from raw .csv.gz
    n6_prim = read_gz_rows(ROUTED_NEXT6_RES / "routed_next6_primary_per_frame.csv.gz")
    n6_stale = read_gz_rows(ROUTED_NEXT6_RES / "routed_next6_stale_per_frame.csv.gz")
    _check(len(n6_prim) == 1564, f"Expected 1564 routed_next6 primary rows, got {len(n6_prim)}")
    _check(len(n6_stale) == 612, f"Expected 612 routed_next6 stale rows, got {len(n6_stale)}")
    for label, rlist in (("routed_next6_primary", n6_prim), ("routed_next6_stale", n6_stale)):
        verify_known_pixel_identity(rlist, label)
        _check(sum(int(x["over_budget"]) for x in rlist) == 0, f"{label}: over_budget != 0")
        for r in rlist:
            _check(abs(parse_float(r["missing_fraction"]) - parse_float(r["mask_coverage"])) <= 1e-4,
                   f"{label}/{r['budget_tag']}/{r['arm']}/{r['sequence']}/t={r['frame_index']}: coverage mismatch")
    n6_prim_var = [r for r in n6_prim if r["arm"] == NEXT6_ROUTED_ARM]
    n6_prim_ctrl = [r for r in n6_prim if r["arm"] == TTA_ROUTED_ARM]
    n6_stale_var = [r for r in n6_stale if r["arm"] == NEXT6_ROUTED_ARM]
    n6_stale_ctrl = [r for r in n6_stale if r["arm"] == TTA_ROUTED_ARM]
    _check(len(n6_prim_var) == 782 and len(n6_prim_ctrl) == 782, "routed_next6 primary arm split mismatch")
    _check(len(n6_stale_var) == 306 and len(n6_stale_ctrl) == 306, "routed_next6 stale arm split mismatch")
    for label, ref_rows, ctrl_rows, var_rows in (
        ("primary", rn_prim_var, n6_prim_ctrl, n6_prim_var),
        ("stale", rn_stale_var, n6_stale_ctrl, n6_stale_var),
    ):
        ref_map = {(r["budget_tag"], r["sequence"], int(r["frame_index"])): r for r in ref_rows}
        ctrl_map = {(r["budget_tag"], r["sequence"], int(r["frame_index"])): r for r in ctrl_rows}
        var_map = {(r["budget_tag"], r["sequence"], int(r["frame_index"])): r for r in var_rows}
        _check(set(ref_map) == set(ctrl_map) == set(var_map), f"routed_next6 {label} key set mismatch")
        for k, rr in ref_map.items():
            cr, vr = ctrl_map[k], var_map[k]
            for col in ("PSNR", "full_PSNR", "SSIM", "missing_fraction"):
                _check(abs(parse_float(cr[col]) - parse_float(rr[col])) <= 1e-12, f"routed_next6 {label} control mismatch {k}/{col}")
            _check(abs(parse_float(vr["missing_fraction"]) - parse_float(rr["missing_fraction"])) <= 1e-9, f"routed_next6 {label} mask mismatch {k}")
    for btag, check_lo in (("B50", True), ("B25", False)):
        vp = [r for r in n6_prim_var if r["budget_tag"] == btag]
        cp = [r for r in n6_prim_ctrl if r["budget_tag"] == btag]
        st_f = _routed_boot_pair(vp, cp, "full_PSNR")
        st_m = _routed_boot_pair(vp, cp, "PSNR")
        if check_lo:
            _check(st_f["lo_eq"] > 0.0 and st_m["lo_eq"] > 0.0, f"routed_next6 {btag} KEEP bar failed")
        else:
            _check(st_f["hi_eq"] >= 0.0 and st_m["hi_eq"] >= 0.0, f"routed_next6 {btag} no-loss bar failed")
    all_prim = all_prim + n6_prim_var
    all_stale = all_stale + n6_stale_var
    verify_known_pixel_identity(all_prim, "routed_primary")
    verify_known_pixel_identity(all_stale, "routed_stale")
    verify_known_pixel_identity(org_def, "org_default")
    _check(sum(int(x["over_budget"]) for x in all_prim) == 0, "Routed/factorial primary over_budget != 0")
    _check(sum(int(x["over_budget"]) for x in all_stale) == 0, "Routed/factorial stale over_budget != 0")

    by_ba: dict[tuple[str, str], list[dict]] = {}
    for r in all_prim:
        by_ba.setdefault((r["budget_tag"], r["arm"]), []).append(r)
    stale_ba: dict[tuple[str, str], list[dict]] = {}
    for r in all_stale:
        stale_ba.setdefault((r["budget_tag"], r["arm"]), []).append(r)
    org_ba: dict[tuple[str, str], list[dict]] = {}
    for r in org_def:
        org_ba.setdefault((r["budget_tag"], r["arm"]), []).append(r)
    return {
        "n_prim": len(all_prim),
        "n_stale": len(all_stale),
        "by_ba": by_ba,
        "stale_ba": stale_ba,
        "org_ba": org_ba,
    }


def _quantile_lin(sorted_vals: list[float], p: float) -> float:
    pos = p * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    return sorted_vals[lo] * (1.0 - (pos - lo)) + sorted_vals[hi] * (pos - lo)


def _routed_boot_pair(rows_a: list[dict], rows_b: list[dict], col: str) -> dict:
    b_map = {(r["sequence"], int(r["frame_index"])): parse_float(r[col]) for r in rows_b}
    _check(len(b_map) == len(rows_a), f"Unpaired routed bootstrap lengths: {len(rows_a)} vs {len(rows_b)}")
    per_seq: dict[str, list[float]] = {s: [] for s in SCORED_SEQS}
    wins_f = 0
    for r in rows_a:
        d = parse_float(r[col]) - b_map[(r["sequence"], int(r["frame_index"]))]
        per_seq[r["sequence"]].append(d)
        if d > 0.0:
            wins_f += 1
    s_means = [mean_fin(per_seq[s]) for s in SCORED_SEQS]
    s_sums = [sum(per_seq[s]) for s in SCORED_SEQS]
    s_cnts = [len(per_seq[s]) for s in SCORED_SEQS]
    rng = random.Random(ROUTED_BOOT_SEED)
    b_eq, b_pl = [], []
    for _ in range(ROUTED_N_BOOT):
        se = sn = 0.0
        sd = 0
        for _ in range(4):
            idx = rng.randrange(4)
            se += s_means[idx]
            sn += s_sums[idx]
            sd += s_cnts[idx]
        b_eq.append(se / 4.0)
        b_pl.append(sn / sd)
    b_eq.sort()
    b_pl.sort()
    return {
        "pt_eq": mean_fin(s_means),
        "lo_eq": _quantile_lin(b_eq, 0.025),
        "hi_eq": _quantile_lin(b_eq, 0.975),
        "pt_pool": sum(s_sums) / sum(s_cnts),
        "lo_pool": _quantile_lin(b_pl, 0.025),
        "hi_pool": _quantile_lin(b_pl, 0.975),
        "seqs_pos": sum(1 for x in s_means if x > 0.0),
        "wins_frames": wins_f,
    }


def _cluster_boot_nseq(rows_a: list[dict], rows_b: list[dict], col: str, expected_n_seqs: int = 18, n_boot: int = 2000, seed: int = 202605) -> tuple[float, float, float]:
    """Paired cluster bootstrap 95% CI matching replay_ayar_faithful / replay_aug_rot8."""
    b_by = {r["image"]: r for r in rows_b}
    _check(all(r["image"] in b_by for r in rows_a), "unpaired cluster-boot rows")
    sums: dict[str, float] = {}
    cnts: dict[str, int] = {}
    for r in rows_a:
        a, b = parse_float(r[col]), parse_float(b_by[r["image"]][col])
        if math.isfinite(a) and math.isfinite(b):
            sums[r["sequence"]] = sums.get(r["sequence"], 0.0) + (a - b)
            cnts[r["sequence"]] = cnts.get(r["sequence"], 0) + 1
    seqs = sorted(sums)
    _check(len(seqs) == expected_n_seqs, f"expected {expected_n_seqs} sequences, got {len(seqs)}")
    s = [sums[q] for q in seqs]
    c = [cnts[q] for q in seqs]
    pt = sum(s) / sum(c)
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        sd = 0.0
        sc = 0
        for _ in range(expected_n_seqs):
            i = rng.randrange(expected_n_seqs)
            sd += s[i]
            sc += c[i]
        boots.append(sd / sc)
    boots.sort()
    return pt, _quantile_lin(boots, 0.025), _quantile_lin(boots, 0.975)


def _cluster_boot_18seq(rows_a: list[dict], rows_b: list[dict], col: str, n_boot: int = 2000, seed: int = 202605) -> tuple[float, float, float]:
    _check(len(rows_a) == len(rows_b), "unpaired 18-seq lengths")
    return _cluster_boot_nseq(rows_a, rows_b, col, expected_n_seqs=18, n_boot=n_boot, seed=seed)


def verify_judge_facing_docs(loso_info: dict, k3_info: dict, routed_info: dict) -> int:
    """Assert every judge-facing table cell, headline number, and DRAFT banner in README.md,
    spikes/1.2-epfl-inpainting/README.md, pvs_hw/RESULTS.md, SUMMARY_2PAGE.md, and
    VIDEO_SCRIPT_120S.md directly against raw .csv.gz logs. Exits non-zero on any mismatch."""
    grouped = loso_info["loso_grouped"]
    by_rf = k3_info["by_rf"]
    pt = loso_info["physical_seconds_table"]
    fac_ba = routed_info["by_ba"]
    fac_stale_ba = routed_info["stale_ba"]
    n_asserts = 0
    # Every token asserted below is recomputed from raw logs (or is a fixed protocol constant); the root README
    # number scan at the end of this function only accepts numbers that occur in one of these tokens.
    recomputed_tokens: set = set()

    def _fac_m4(btag: str, arm: str, col: str) -> float:
        rs = fac_ba[(btag, arm)]
        return mean_fin([mean_fin([parse_float(x[col]) for x in rs if x["sequence"] == s]) for s in SCORED_SEQS])

    def _fac_pool(btag: str, arm: str, col: str) -> float:
        return mean_fin([parse_float(x[col]) for x in fac_ba[(btag, arm)]])

    def _fac_stale3(btag: str, arm: str, col: str) -> float:
        rs = fac_stale_ba[(btag, arm)]
        return mean_fin([mean_fin([parse_float(x[col]) for x in rs if x["sequence"] == s]) for s in EXPECTED_STALE_COUNTS])

    def _mean4(tag: str, m: str, col: str) -> float:
        return mean_fin([mean_fin([parse_float(x[col]) for x in grouped[(tag, m)][s]]) for s in SCORED_SEQS])

    def _pooled391(tag: str, m: str, col: str) -> float:
        return mean_fin([parse_float(x[col]) for s in SCORED_SEQS for x in grouped[(tag, m)][s]])

    def _steep4(tag: str, m: str) -> float:
        vals = []
        for s in SCORED_SEQS:
            rs = grouped[(tag, m)][s]
            num = sum(parse_float(x["cov_steep"]) * int(float(x["n_steep"])) for x in rs)
            den = sum(int(float(x["n_steep"])) for x in rs)
            vals.append(num / max(den, 1))
        return mean_fin(vals)

    def _gmax_pct(tag: str, m: str) -> float:
        return max(parse_float(x["max_norm"]) for s in SCORED_SEQS for x in grouped[(tag, m)][s]) * 100.0

    def _paired(tag: str, ma: str, mb: str) -> float:
        per_s = []
        for s in SCORED_SEQS:
            ar = sorted(grouped[(tag, ma)][s], key=lambda x: int(x["frame_index"]))
            br = sorted(grouped[(tag, mb)][s], key=lambda x: int(x["frame_index"]))
            per_s.append(mean_fin([parse_float(a["PSNR"]) - parse_float(b["PSNR"]) for a, b in zip(ar, br)]))
        return mean_fin(per_s)

    def _strip_md(s: str) -> str:
        return s.strip().replace("**", "").replace("`", "").replace("*", "").strip()

    def _assert_token_in(doc_name: str, text: str, token: str) -> None:
        nonlocal n_asserts
        recomputed_tokens.add(token)
        if token in ("DRAFT — NOT YET DUAL-GATED", "<repo link>") and token not in text and doc_name in (
            "README.md", "docs/results.md", "SUMMARY_2PAGE.md", "VIDEO_SCRIPT_120S.md", "FORM_BLURB.md", "CONTROLLER_EXPLAINED.md"
        ):
            # A submission export made with tools/make_export.sh --finalize-url drops the DRAFT banner and fills the
            # repo link in exactly these docs. Accept that only when the form blurb carries the filled repo URL.
            _check("<repo link>" not in form_blurb and "https://github.com/" in form_blurb,
                   f"Judge-facing doc mismatch in {doc_name}: {token!r} missing and the docs are not a finalized export")
            if token == "<repo link>":
                _check("https://github.com/" in text, f"{doc_name}: finalized export without the repo URL")
            n_asserts += 1
            return
        if token not in text:
            raise AssertionError(f"Judge-facing doc mismatch in {doc_name}: expected raw-log token {token!r} not found")
        n_asserts += 1

    # 1. Verify EVERY cell of spikes/1.2-epfl-inpainting/README.md Routed Headline Table, Table 1 & Table 2.1
    sr_path = SPIKE / "README.md"
    sr_text = sr_path.read_text()

    m0 = re.search(
        r"<!-- BEGIN AUTO-GENERATED ROUTED-HEADLINE TABLE -->\n(.*?)\n<!-- END AUTO-GENERATED ROUTED-HEADLINE TABLE -->",
        sr_text, re.DOTALL,
    )
    _check(m0 is not None, "Missing AUTO-GENERATED ROUTED-HEADLINE TABLE markers in spikes/1.2-epfl-inpainting/README.md")
    t0_lines = [ln for ln in m0.group(1).splitlines() if ln.startswith("|")][2:]
    _check(len(t0_lines) == 22, f"Expected 22 rows in spikes/README.md Routed Headline table, got {len(t0_lines)}")
    cur_btag = None
    for ln in t0_lines:
        parts = [_strip_md(p) for p in ln.strip().strip("|").split("|")]
        if parts[0]:
            cur_btag = "B50" if "50%" in parts[0] else ("B25" if "25%" in parts[0] else None)
        _check(cur_btag in ("B50", "B25"), f"Routed table row missing budget: {parts[0]!r}")
        arm_k = parts[1].split()[0]
        rs_a = fac_ba[(cur_btag, arm_k)]
        check_close(f"SR_RT/{cur_btag}/{arm_k}/PSNR", float(parts[2]), round(_fac_m4(cur_btag, arm_k, "PSNR"), 3), tol=1e-6)
        check_close(f"SR_RT/{cur_btag}/{arm_k}/pool391", float(parts[3]), round(_fac_pool(cur_btag, arm_k, "PSNR"), 3), tol=1e-6)
        check_close(f"SR_RT/{cur_btag}/{arm_k}/full_PSNR", float(parts[4]), round(_fac_m4(cur_btag, arm_k, "full_PSNR"), 3), tol=1e-6)
        check_close(f"SR_RT/{cur_btag}/{arm_k}/SSIM", float(parts[5]), round(_fac_m4(cur_btag, arm_k, "SSIM"), 4), tol=1e-6)
        if arm_k != "pvs_shipped":
            st = _routed_boot_pair(rs_a, fac_ba[(cur_btag, "pvs_shipped")], "PSNR")
            exp_eq = f"{st['pt_eq']:+.3f} [{st['lo_eq']:+.3f}, {st['hi_eq']:+.3f}] ({st['seqs_pos']}/4)"
            exp_pl = f"{st['pt_pool']:+.3f} [{st['lo_pool']:+.3f}, {st['hi_pool']:+.3f}]"
            _check(parts[6] == exp_eq, f"SR_RT/{cur_btag}/{arm_k}/d4 mismatch: got {parts[6]!r}, exp {exp_eq!r}")
            _check(parts[7] == exp_pl, f"SR_RT/{cur_btag}/{arm_k}/dpool mismatch: got {parts[7]!r}, exp {exp_pl!r}")
        check_close(f"SR_RT/{cur_btag}/{arm_k}/fill_ms", float(parts[8]), round(median_fin([parse_float(x["fill_ms"]) for x in rs_a]), 1), tol=1e-6)
        check_close(f"SR_RT/{cur_btag}/{arm_k}/meas_max_diff", float(parts[9]), 0.0, tol=1e-9)
        recomputed_tokens.update(parts)  # every numeric cell of this row was checked against raw logs above
        n_asserts += 8

    m0_cfg = re.search(
        r"<!-- BEGIN AUTO-GENERATED ROUTED-CONFIG TABLE -->\n(.*?)\n<!-- END AUTO-GENERATED ROUTED-CONFIG TABLE -->",
        sr_text, re.DOTALL,
    )
    _check(m0_cfg is not None, "Missing AUTO-GENERATED ROUTED-CONFIG TABLE markers in spikes/1.2-epfl-inpainting/README.md")
    cfg_lines = [ln for ln in m0_cfg.group(1).splitlines() if ln.startswith("|")]
    _check(len(cfg_lines) == 13, "Expected 11 data rows in ROUTED-CONFIG TABLE")
    _check(
        "Initialisation" in cfg_lines[0] and "Training Augmentation" in cfg_lines[0] and "Source (`file:line`)" in cfg_lines[0],
        "ROUTED-CONFIG TABLE missing Initialisation / Training Augmentation / Source columns",
    )
    n_asserts += 2

    m_k3_cfg = re.search(
        r"<!-- BEGIN AUTO-GENERATED K3-CONFIG TABLE -->\n(.*?)\n<!-- END AUTO-GENERATED K3-CONFIG TABLE -->",
        sr_text, re.DOTALL,
    )
    _check(m_k3_cfg is not None, "Missing AUTO-GENERATED K3-CONFIG TABLE markers in spikes/1.2-epfl-inpainting/README.md")
    k3_cfg_lines = [ln for ln in m_k3_cfg.group(1).splitlines() if ln.startswith("|")]
    _check(len(k3_cfg_lines) == 9, f"Expected 7 data rows in K3-CONFIG TABLE, got {len(k3_cfg_lines) - 2}")
    _check(
        "Data & Masks" in k3_cfg_lines[0] and "Initialisation" in k3_cfg_lines[0]
        and "Training Augmentation" in k3_cfg_lines[0] and "Steps, Budget & Stop Rule" in k3_cfg_lines[0]
        and "Source (`file:line`)" in k3_cfg_lines[0],
        "K3-CONFIG TABLE missing Data & Masks / Initialisation / Training Augmentation / Steps / Source columns",
    )
    n_asserts += 2

    m_pl = re.search(
        r"<!-- BEGIN AUTO-GENERATED PAPERLIKE TABLE -->\n(.*?)\n<!-- END AUTO-GENERATED PAPERLIKE TABLE -->",
        sr_text, re.DOTALL,
    )
    _check(m_pl is not None, "Missing AUTO-GENERATED PAPERLIKE TABLE markers in spikes/1.2-epfl-inpainting/README.md")
    pl_lines = [ln for ln in m_pl.group(1).splitlines() if ln.startswith("|")][2:]
    _check(len(pl_lines) == 6, f"Expected 6 rows in spikes/README.md PAPERLIKE TABLE, got {len(pl_lines)}")
    pl_by = k3_info["paperlike_by"]
    for ln in pl_lines:
        parts = [_strip_md(p) for p in ln.strip().strip("|").split("|")]
        pf = parts[0].split()[0]
        prs = pl_by[pf]
        check_close(f"SR_PL/{pf}/full_PSNR", float(parts[1]), round(mean_fin([parse_float(x["full_PSNR"]) for x in prs]), 3), tol=1e-6)
        check_close(f"SR_PL/{pf}/PSNR", float(parts[2]), round(mean_fin([parse_float(x["PSNR"]) for x in prs]), 3), tol=1e-6)
        check_close(f"SR_PL/{pf}/SSIM", float(parts[3]), round(mean_fin([parse_float(x["SSIM"]) for x in prs]), 4), tol=1e-6)
        mfs = [parse_float(x["missing_fraction"]) for x in prs]
        _check(parts[4] == f"{min(mfs):.3f}-{max(mfs):.3f}", f"SR_PL/{pf}/mf range mismatch: {parts[4]!r}")
        check_close(f"SR_PL/{pf}/meas_max_diff", float(parts[9]), 0.0, tol=1e-9)
        recomputed_tokens.update(parts)  # every numeric cell of this row was checked against raw logs above
        n_asserts += 5

    m1 = re.search(
        r"<!-- BEGIN AUTO-GENERATED TIER-A TABLE -->\n(.*?)\n<!-- END AUTO-GENERATED TIER-A TABLE -->",
        sr_text, re.DOTALL,
    )
    _check(m1 is not None, "Missing AUTO-GENERATED TIER-A TABLE markers in spikes/1.2-epfl-inpainting/README.md")
    t1_lines = [ln for ln in m1.group(1).splitlines() if ln.startswith("|")][2:]
    prof_map = {
        "Line-skipping cost model 50%": "raster_B50",
        "Line-skipping cost model 25%": "raster_B25",
        "Hopping SICM 50%": "hopping_B50",
        "Hopping SICM 25%": "hopping_B25",
    }
    cur_tag = None
    _check(len(t1_lines) == 22, f"Expected 22 rows in spikes/README.md Table 1, got {len(t1_lines)}")
    for ln in t1_lines:
        parts = [_strip_md(p) for p in ln.strip().strip("|").split("|")]
        if parts[0]:
            cur_tag = prof_map[parts[0]]
        _check(cur_tag is not None, "Table 1 row missing profile group")
        m_key = parts[1].split()[0]
        psnr_doc = float(parts[2])
        nr0_doc = float(parts[3])
        full_doc = float(parts[4])
        ssim_doc = float(parts[5])
        p95_s, gmax_s = [x.strip().rstrip("%") for x in parts[6].split("/")]
        p95_doc, gmax_doc = float(p95_s), float(gmax_s)
        cov_doc = float(parts[7])
        steep_doc = float(parts[8])
        meas_doc = float(parts[9])
        bar_doc = parts[10]

        ov_raw = _mean4(cur_tag, m_key, "coverage_90")
        st_raw = _steep4(cur_tag, m_key)
        check_close(f"SR_T1/{cur_tag}/{m_key}/PSNR", psnr_doc, round(_mean4(cur_tag, m_key, "PSNR"), 2), tol=1e-6)
        check_close(f"SR_T1/{cur_tag}/{m_key}/nr0", nr0_doc, round(_mean4(cur_tag, m_key, "nr0_PSNR"), 2), tol=1e-6)
        check_close(f"SR_T1/{cur_tag}/{m_key}/full_PSNR", full_doc, round(_mean4(cur_tag, m_key, "full_PSNR"), 2), tol=1e-6)
        check_close(f"SR_T1/{cur_tag}/{m_key}/SSIM", ssim_doc, round(_mean4(cur_tag, m_key, "SSIM"), 4), tol=1e-6)
        check_close(f"SR_T1/{cur_tag}/{m_key}/SteepP95", p95_doc, round(_mean4(cur_tag, m_key, "steep_p95_norm") * 100, 2), tol=1e-6)
        check_close(f"SR_T1/{cur_tag}/{m_key}/GlobalMax", gmax_doc, round(_gmax_pct(cur_tag, m_key), 1), tol=1e-6)
        check_close(f"SR_T1/{cur_tag}/{m_key}/cov90", cov_doc, round(ov_raw, 3), tol=1e-6)
        check_close(f"SR_T1/{cur_tag}/{m_key}/steep_cov90", steep_doc, round(st_raw, 3), tol=1e-6)
        check_close(f"SR_T1/{cur_tag}/{m_key}/meas_max_diff", meas_doc, 0.0, tol=1e-9)
        exp_bar = f"{'PASS' if 0.89 <= ov_raw <= 0.91 else 'FAIL'} / {'PASS' if st_raw >= 0.85 else 'FAIL'}"
        _check(bar_doc == exp_bar, f"SR_T1/{cur_tag}/{m_key}/bar: got {bar_doc!r}, exp {exp_bar!r}")
        n_asserts += 10

    # Verify EVERY cell of spikes/1.2-epfl-inpainting/README.md Table 2.1 (K=3 10-recipe: 9 ungated [incl. partial A2] + 7 gated = 16 rows)
    m2 = re.search(
        r"<!-- BEGIN AUTO-GENERATED K3-10RECIPES TABLE -->\n(.*?)\n<!-- END AUTO-GENERATED K3-10RECIPES TABLE -->",
        sr_text, re.DOTALL,
    )
    _check(m2 is not None, "Missing AUTO-GENERATED K3-10RECIPES TABLE markers in spikes/1.2-epfl-inpainting/README.md")
    t2_lines = [ln for ln in m2.group(1).splitlines() if ln.startswith("|")][2:]
    _check(len(t2_lines) == 16, f"Expected 16 rows in spikes/README.md Table 2.1, got {len(t2_lines)}")
    for ln in t2_lines:
        parts = [_strip_md(p) for p in ln.strip().strip("|").split("|")]
        reg = parts[0]
        filler = parts[1].split()[0]
        rs = by_rf[(reg, filler)]
        check_close(f"SR_T2/{reg}/{filler}/PSNR", float(parts[2]), round(mean_fin([parse_float(x["PSNR"]) for x in rs]), 3), tol=1e-6)
        check_close(f"SR_T2/{reg}/{filler}/nr0", float(parts[3]), round(mean_fin([parse_float(x["nr0_PSNR"]) for x in rs]), 3), tol=1e-6)
        check_close(f"SR_T2/{reg}/{filler}/full_PSNR", float(parts[4]), round(mean_fin([parse_float(x["full_PSNR"]) for x in rs]), 3), tol=1e-6)
        check_close(f"SR_T2/{reg}/{filler}/SSIM", float(parts[5]), round(mean_fin([parse_float(x["SSIM"]) for x in rs]), 4), tol=1e-6)
        check_close(f"SR_T2/{reg}/{filler}/Spec", float(parts[6]), round(mean_fin([parse_float(x["spectrum_error"]) for x in rs]), 4), tol=1e-6)
        if filler == A2_FILLER:
            _check(parts[7] == "n/a" and parts[8] == "n/a", f"SR_T2/{reg}/{filler}/cov90,u_r expected n/a for partial 2/3 folds")
        else:
            check_close(f"SR_T2/{reg}/{filler}/cov90", float(parts[7]), round(mean_fin([parse_float(x["coverage_90"]) for x in rs]), 3), tol=1e-6)
            check_close(f"SR_T2/{reg}/{filler}/u_r", float(parts[8]), round(mean_fin([parse_float(x["uncertainty_vs_error_Pearson"]) for x in rs]), 3), tol=1e-6)
        _check(int(parts[9].replace(",", "")) == sum(int(x["n_clipped_px"]) for x in rs), f"SR_T2/{reg}/{filler}/clipped mismatch")
        check_close(f"SR_T2/{reg}/{filler}/meas_max_diff", float(parts[10]), 0.0, tol=1e-9)
        exp_prov = "4970ba9" if filler == A2_FILLER else ("cc7c5ac" if filler == A1_FILLER else ("fb0f080" if filler.startswith("ayar2025_pcnn_") else "a8f8bbb"))
        _check(exp_prov in parts[11] and ".csv.gz" in parts[11], f"SR_T2/{reg}/{filler}/provenance missing: {parts[11]!r}")
        recomputed_tokens.update(parts[2:9])  # numeric cells checked against raw logs above
        n_asserts += 10

    # 2. Verify key judge-facing tokens & DRAFT banner in all 6 judge docs
    root_readme = (REPO / "README.md").read_text()
    # The full tables and disclosures moved from the root README to docs/results.md; the root README keeps
    # the summary Table 1 (checked cell by cell below) and every number in it is scanned against raw logs.
    results_doc = (REPO / "docs" / "results.md").read_text()
    results_md = (HERE / "RESULTS.md").read_text()
    summary_2p = (SPIKE / "submission_pack" / "SUMMARY_2PAGE.md").read_text()
    video_script = (SPIKE / "submission_pack" / "VIDEO_SCRIPT_120S.md").read_text()
    form_blurb = (SPIKE / "submission_pack" / "FORM_BLURB.md").read_text()

    # Verify EVERY cell of pvs_hw/RESULTS.md §0.2 (headline arm vs each baseline) against raw .csv.gz logs
    m02 = re.search(r"\n### 0\.2 [^\n]*\n\n(.*?)\n\n", results_md, re.DOTALL)
    _check(m02 is not None, "Missing pvs_hw/RESULTS.md §0.2 table")
    _check(f"(`{HEADLINE_ARM}`," in results_md[m02.start():m02.start(1)], "RESULTS.md §0.2 heading does not name the headline arm")
    t02_lines = [ln for ln in m02.group(1).splitlines() if ln.startswith("|")][2:]
    exp02 = {
        "B50": [PREV_ROUTED_ARM, "pvs_shipped", "uniform__ayar_paper", "uniform__ayar_10recipe", "pvs_rows__biharmonic",
                "uniform__biharmonic", "uniform__bridge", "pvs_rows__ayar_paper", "pvs_rows__ayar_10recipe", "org_default__ayar_paper"],
        "B25": [PREV_ROUTED_ARM, "pvs_shipped", "uniform__ayar_10recipe", "pvs_rows__biharmonic", "uniform__biharmonic",
                "uniform__bridge", "pvs_rows__ayar_paper", "pvs_rows__ayar_10recipe", "org_default__ayar_paper"],
    }
    got02 = [(_strip_md(ln.strip().strip("|").split("|")[0]), _strip_md(ln.strip().strip("|").split("|")[1]).split()[1]) for ln in t02_lines]
    _check(got02 == [(b, a) for b in ("B50", "B25") for a in exp02[b]], f"RESULTS.md §0.2 row set/order mismatch: {got02}")
    org_ba = routed_info["org_ba"]
    for ln in t02_lines:
        parts = [_strip_md(p) for p in ln.strip().strip("|").split("|")]
        _check(len(parts) == 8, f"RESULTS.md §0.2 row has {len(parts)} cells: {ln!r}")
        btag, base = parts[0], parts[1].split()[1]
        base_rs = org_ba[(btag, base)] if base.startswith("org_default__") else fac_ba[(btag, base)]
        head_rs = fac_ba[(btag, HEADLINE_ARM)]
        sp = _routed_boot_pair(head_rs, base_rs, "PSNR")
        sf = _routed_boot_pair(head_rs, base_rs, "full_PSNR")
        verd = "win" if sp["lo_eq"] > 0.0 else ("loss" if sp["hi_eq"] < 0.0 else "tie")
        exp_cells = [
            f"{sp['pt_eq']:+.3f} [{sp['lo_eq']:+.3f}, {sp['hi_eq']:+.3f}]",
            verd,
            f"{sp['seqs_pos']}/4",
            f"{sp['wins_frames']}/391",
            f"{sp['pt_pool']:+.3f} [{sp['lo_pool']:+.3f}, {sp['hi_pool']:+.3f}]",
            f"{sf['pt_eq']:+.3f} [{sf['lo_eq']:+.3f}, {sf['hi_eq']:+.3f}]",
        ]
        for i, exp in enumerate(exp_cells):
            _check(parts[2 + i] == exp, f"RESULTS.md §0.2 {btag}/{base} col {2 + i} mismatch: got {parts[2 + i]!r}, exp {exp!r}")
            n_asserts += 1

    r50_p =f"{_mean4('raster_B50', 'pvs', 'PSNR'):.2f}"
    r50_pool = f"{_pooled391('raster_B50', 'pvs', 'PSNR'):.2f}"
    r50_du = f"{_paired('raster_B50', 'pvs', 'uniform'):+.2f}"
    r50_dr = f"{_paired('raster_B50', 'pvs', 'uniform_rotating_fused'):+.2f}"
    r50_ds = f"{_paired('raster_B50', 'pvs', 'slads_erd'):+.2f}"
    r25_p = f"{_mean4('raster_B25', 'pvs', 'PSNR'):.2f}"
    h50_p = f"{_mean4('hopping_B50', 'pvs', 'PSNR'):.2f}"
    h50_s = f"{_mean4('hopping_B50', 'slads_erd', 'PSNR'):.2f}"
    h25_p = f"{_mean4('hopping_B25', 'pvs', 'PSNR'):.2f}"
    h25_s = f"{_mean4('hopping_B25', 'slads_erd', 'PSNR'):.2f}"
    h50_s_st = f"{_steep4('hopping_B50', 'slads_erd'):.3f}"
    h25_s_st = f"{_steep4('hopping_B25', 'slads_erd'):.3f}"
    h25_p_ov = f"{_mean4('hopping_B25', 'pvs', 'coverage_90'):.3f}"
    h25_p_st = f"{_steep4('hopping_B25', 'pvs'):.3f}"
    gmax_r50 = f"{_gmax_pct('raster_B50', 'pvs'):.1f}%"
    gmax_h50 = f"{_gmax_pct('hopping_B50', 'pvs'):.1f}%"
    bih_u = f"{mean_fin([parse_float(x['PSNR']) for x in by_rf[('ungated', 'biharmonic')]]):.3f}"
    bih_uf = f"{mean_fin([parse_float(x['full_PSNR']) for x in by_rf[('ungated', 'biharmonic')]]):.3f}"
    dru_u = f"{mean_fin([parse_float(x['PSNR']) for x in by_rf[('ungated', 'drunet_ft')]]):.3f}"
    dru_uf = f"{mean_fin([parse_float(x['full_PSNR']) for x in by_rf[('ungated', 'drunet_ft')]]):.3f}"
    pc_u = f"{mean_fin([parse_float(x['PSNR']) for x in by_rf[('ungated', 'pconv_k3')]]):.3f}"
    pc_uf = f"{mean_fin([parse_float(x['full_PSNR']) for x in by_rf[('ungated', 'pconv_k3')]]):.3f}"
    ayp_u = f"{mean_fin([parse_float(x['PSNR']) for x in by_rf[('ungated', 'ayar2025_pcnn_paper')]]):.3f}"
    ayp_uf = f"{mean_fin([parse_float(x['full_PSNR']) for x in by_rf[('ungated', 'ayar2025_pcnn_paper')]]):.3f}"
    a1_u = f"{mean_fin([parse_float(x['PSNR']) for x in by_rf[('ungated', A1_FILLER)]]):.3f}"
    a1_uf = f"{mean_fin([parse_float(x['full_PSNR']) for x in by_rf[('ungated', A1_FILLER)]]):.3f}"
    ay10_u = f"{mean_fin([parse_float(x['PSNR']) for x in by_rf[('ungated', 'ayar2025_pcnn_10recipe')]]):.3f}"
    ay10_uf = f"{mean_fin([parse_float(x['full_PSNR']) for x in by_rf[('ungated', 'ayar2025_pcnn_10recipe')]]):.3f}"
    r50_pf = f"{_mean4('raster_B50', 'pvs', 'full_PSNR'):.2f}"
    r25_pf = f"{_mean4('raster_B25', 'pvs', 'full_PSNR'):.2f}"
    h50_pf = f"{_mean4('hopping_B50', 'pvs', 'full_PSNR'):.2f}"
    h50_sf = f"{_mean4('hopping_B50', 'slads_erd', 'full_PSNR'):.2f}"
    h25_pf = f"{_mean4('hopping_B25', 'pvs', 'full_PSNR'):.2f}"
    h25_sf = f"{_mean4('hopping_B25', 'slads_erd', 'full_PSNR'):.2f}"
    pl_ayp_f = f"{mean_fin([parse_float(x['full_PSNR']) for x in pl_by['ayar2025_pcnn_paper']]):.3f}"
    pl_ayp_m = f"{mean_fin([parse_float(x['PSNR']) for x in pl_by['ayar2025_pcnn_paper']]):.3f}"
    pl_a1_f = f"{mean_fin([parse_float(x['full_PSNR']) for x in pl_by[A1_FILLER]]):.3f}"
    pl_a1_m = f"{mean_fin([parse_float(x['PSNR']) for x in pl_by[A1_FILLER]]):.3f}"
    pl_ay10_f = f"{mean_fin([parse_float(x['full_PSNR']) for x in pl_by['ayar2025_pcnn_10recipe']]):.3f}"
    pl_bih_f = f"{mean_fin([parse_float(x['full_PSNR']) for x in pl_by['biharmonic']]):.3f}"
    pl_bih_m = f"{mean_fin([parse_float(x['PSNR']) for x in pl_by['biharmonic']]):.3f}"
    pl_lin_f = f"{mean_fin([parse_float(x['full_PSNR']) for x in pl_by['linear']]):.3f}"
    pl_lin_m = f"{mean_fin([parse_float(x['PSNR']) for x in pl_by['linear']]):.3f}"
    a1_10r_bih = _cluster_boot_18seq(by_rf[("ungated", A1_FILLER)], by_rf[("ungated", "biharmonic")], "PSNR")
    a1_10r_a0 = _cluster_boot_18seq(by_rf[("ungated", A1_FILLER)], by_rf[("ungated", "ayar2025_pcnn_paper")], "PSNR")
    a1_pl_bih = _cluster_boot_18seq(pl_by[A1_FILLER], pl_by["biharmonic"], "full_PSNR")
    a1_pl_lin = _cluster_boot_18seq(pl_by[A1_FILLER], pl_by["linear"], "full_PSNR")
    a1_pl_a0 = _cluster_boot_18seq(pl_by[A1_FILLER], pl_by["ayar2025_pcnn_paper"], "full_PSNR")
    a1_core_tokens = (
        a1_u, a1_uf, pl_a1_f, pl_a1_m,
        f"{a1_10r_bih[0]:+.3f}", f"{a1_10r_a0[0]:+.3f}",
        f"{a1_pl_bih[0]:+.3f}", f"{a1_pl_a0[0]:+.3f}",
        f"[{a1_pl_a0[1]:+.3f}, {a1_pl_a0[2]:+.3f}]",
        f"{pl_a1_f} dB` whole-image",
        f"{pl_a1_m} dB` missing",
        "Ayar et al. 2025 network, trained with the same random flips as `pconv_k3` and `drunet_ft`; development, K=3",
    )
    a2_u = f"{mean_fin([parse_float(x['PSNR']) for x in by_rf[('ungated', A2_FILLER)]]):.3f}"
    a2_uf = f"{mean_fin([parse_float(x['full_PSNR']) for x in by_rf[('ungated', A2_FILLER)]]):.3f}"
    pl_a2_f = f"{mean_fin([parse_float(x['full_PSNR']) for x in pl_by[A2_FILLER]]):.3f}"
    pl_a2_m = f"{mean_fin([parse_float(x['PSNR']) for x in pl_by[A2_FILLER]]):.3f}"
    a2_10r_a0 = _cluster_boot_nseq(by_rf[("ungated", A2_FILLER)], by_rf[("ungated", "ayar2025_pcnn_paper")], "PSNR", expected_n_seqs=6)
    a2_pl_a0 = _cluster_boot_nseq(pl_by[A2_FILLER], pl_by["ayar2025_pcnn_paper"], "full_PSNR", expected_n_seqs=6)
    # Label of the partial rot8 row: the generated pvs_hw/RESULTS.md (hash-pinned) and the spike README keep A2_LABEL;
    # docs/results.md states the same facts (2 of 3 folds run, fold 0 not run) as A2_LABEL_DOCS.
    A2_LABEL = "A2 author + rot8, row mask drawn after rotation, 2 of 3 folds (6 of 18 sequences), partial, fold 0 running after the freeze"
    A2_LABEL_DOCS = "A2: Ayar et al. (2025) network + 8-way rotation, row mask drawn after rotation, 2 of 3 folds (6 of 18 sequences), partial; fold 0 not run"
    a2_core_tokens = (
        A2_FILLER,
        A2_LABEL,
        a2_u, a2_uf, pl_a2_f, pl_a2_m,
        f"{a2_10r_a0[0]:+.3f}", f"[{a2_10r_a0[1]:+.3f}, {a2_10r_a0[2]:+.3f}]",
        f"{a2_pl_a0[0]:+.3f}", f"[{a2_pl_a0[1]:+.3f}, {a2_pl_a0[2]:+.3f}]",
        "4970ba9",
    )

    fix50_lo = min(r["frame_s"] for r in pt if abs(r["budget_frac"] - 0.5) < 1e-9 and "fixed" in r["strategy"])
    fix50_hi = max(r["frame_s"] for r in pt if abs(r["budget_frac"] - 0.5) < 1e-9 and "fixed" in r["strategy"])
    ada50_lo = min(r["frame_s"] for r in pt if abs(r["budget_frac"] - 0.5) < 1e-9 and "adaptive" in r["strategy"])
    ada50_hi = max(r["frame_s"] for r in pt if abs(r["budget_frac"] - 0.5) < 1e-9 and "adaptive" in r["strategy"])
    fix_tok = f"{fix50_lo:.1f}–{fix50_hi:.1f} s"
    ada_tok = f"{ada50_lo:.1f}–{ada50_hi:.1f} s"

    # Routed headline tokens computed strictly from raw routed_a1 / routed / primary / stale .csv.gz logs
    rt_b50_m = f"{_fac_m4('B50', HEADLINE_ARM, 'PSNR'):.3f}"
    rt_b50_pl = f"{_fac_pool('B50', HEADLINE_ARM, 'PSNR'):.3f}"
    rt_b50_f = f"{_fac_m4('B50', HEADLINE_ARM, 'full_PSNR'):.3f}"
    rt_b25_m = f"{_fac_m4('B25', HEADLINE_ARM, 'PSNR'):.3f}"
    rt_b25_pl = f"{_fac_pool('B25', HEADLINE_ARM, 'PSNR'):.3f}"
    rt_b25_f = f"{_fac_m4('B25', HEADLINE_ARM, 'full_PSNR'):.3f}"
    rt_b50_st = f"{_fac_stale3('B50', HEADLINE_ARM, 'PSNR'):.3f}"
    rt_b25_st = f"{_fac_stale3('B25', HEADLINE_ARM, 'PSNR'):.3f}"
    prev_b50_m = f"{_fac_m4('B50', PREV_ROUTED_ARM, 'PSNR'):.3f}"
    prev_b25_m = f"{_fac_m4('B25', PREV_ROUTED_ARM, 'PSNR'):.3f}"
    st_b50_prev = _routed_boot_pair(fac_ba[("B50", HEADLINE_ARM)], fac_ba[("B50", PREV_ROUTED_ARM)], "PSNR")
    st_b25_prev = _routed_boot_pair(fac_ba[("B25", HEADLINE_ARM)], fac_ba[("B25", PREV_ROUTED_ARM)], "PSNR")
    st_b50_pvs = _routed_boot_pair(fac_ba[("B50", HEADLINE_ARM)], fac_ba[("B50", "pvs_shipped")], "PSNR")
    st_b50_uay = _routed_boot_pair(fac_ba[("B50", HEADLINE_ARM)], fac_ba[("B50", "uniform__ayar_paper")], "PSNR")
    st_b50_uay_f = _routed_boot_pair(fac_ba[("B50", HEADLINE_ARM)], fac_ba[("B50", "uniform__ayar_paper")], "full_PSNR")
    st_b50_bih = _routed_boot_pair(fac_ba[("B50", HEADLINE_ARM)], fac_ba[("B50", "pvs_rows__biharmonic")], "PSNR")
    st_b50_ubih = _routed_boot_pair(fac_ba[("B50", HEADLINE_ARM)], fac_ba[("B50", "uniform__biharmonic")], "PSNR")
    st_b50_ubrg = _routed_boot_pair(fac_ba[("B50", HEADLINE_ARM)], fac_ba[("B50", "uniform__bridge")], "PSNR")
    st_b25_pvs = _routed_boot_pair(fac_ba[("B25", HEADLINE_ARM)], fac_ba[("B25", "pvs_shipped")], "PSNR")
    st_b25_bih = _routed_boot_pair(fac_ba[("B25", HEADLINE_ARM)], fac_ba[("B25", "pvs_rows__biharmonic")], "PSNR")
    st_b25_ubih = _routed_boot_pair(fac_ba[("B25", HEADLINE_ARM)], fac_ba[("B25", "uniform__biharmonic")], "PSNR")
    st_b25_ubrg = _routed_boot_pair(fac_ba[("B25", HEADLINE_ARM)], fac_ba[("B25", "uniform__bridge")], "PSNR")
    st_b25_u10 = _routed_boot_pair(fac_ba[("B25", HEADLINE_ARM)], fac_ba[("B25", "uniform__ayar_10recipe")], "PSNR")
    st_b25_u10_f = _routed_boot_pair(fac_ba[("B25", HEADLINE_ARM)], fac_ba[("B25", "uniform__ayar_10recipe")], "full_PSNR")
    org_ba = routed_info["org_ba"]
    stale_ba = routed_info["stale_ba"]
    st_b50_org = _routed_boot_pair(fac_ba[("B50", HEADLINE_ARM)], org_ba[("B50", "org_default__ayar_paper")], "PSNR")
    org_b50_m = f"{mean_fin([mean_fin([parse_float(x['PSNR']) for x in org_ba[('B50', 'org_default__ayar_paper')] if x['sequence'] == s]) for s in SCORED_SEQS]):.3f}"
    org_b50_f = f"{mean_fin([mean_fin([parse_float(x['full_PSNR']) for x in org_ba[('B50', 'org_default__ayar_paper')] if x['sequence'] == s]) for s in SCORED_SEQS]):.3f}"
    st_b25_org = _routed_boot_pair(fac_ba[("B25", HEADLINE_ARM)], org_ba[("B25", "org_default__ayar_paper")], "PSNR")
    st_b25_org_f = _routed_boot_pair(fac_ba[("B25", HEADLINE_ARM)], org_ba[("B25", "org_default__ayar_paper")], "full_PSNR")
    org_b25_t = mean_fin([parse_float(r["time_total"]) for r in org_ba[("B25", "org_default__ayar_paper")]])
    org_b25_over = (org_b25_t / 50.0 - 1.0) * 100.0
    rt_b50_ssim = f"{_fac_m4('B50', HEADLINE_ARM, 'SSIM'):.4f}"
    rt_b50_fill_ms = f"{median_fin([parse_float(x['fill_ms']) for x in fac_ba[('B50', HEADLINE_ARM)]]):.1f}"
    rt_b25_fill_ms = f"{median_fin([parse_float(x['fill_ms']) for x in fac_ba[('B25', HEADLINE_ARM)]]):.1f}"
    fix50_pvs = [r["frame_s"] for r in pt if abs(r["budget_frac"] - 0.5) < 1e-9 and "PVS Hopping (fixed" in r["strategy"]][0]
    fix50_pvs_tok = f"{fix50_pvs:.1f} s"
    # Tier B raw-log aggregates for judge-facing doc parity
    k7_r = [parse_float(x["dec_med"]) for x in loso_info["k7_rows"] if x["kind"] == "raster"]
    k7_h = [parse_float(x["dec_med"]) for x in loso_info["k7_rows"] if x["kind"] == "hopping"]
    lat_line_ms = f"{median_fin(k7_r):.3f}"
    lat_hop_us = f"{median_fin(k7_h):.2f}"
    def _k8_gain(lbl: str) -> str:
        sub = [x for x in loso_info["k8_rows"] if x["label"] == lbl]
        return f"{mean_fin([mean_fin([parse_float(x['gain']) for x in sub if x['sequence'] == s]) for s in SCORED_SEQS]):+.2f}"
    k8_scar_g = _k8_gain("edge_scars_drops")
    k8_creep1_g = _k8_gain("creep002_noise03")
    k8_creep2_g = _k8_gain("creep005_noise10")
    k4_sub = [x for x in loso_info["k4_rows"] if abs(parse_float(x["height_frac"]) - 0.10) < 1e-6 and abs(parse_float(x["fwhm"]) - 12.0) < 1e-6]
    k4_fl = sum(int(x["n_flagged"]) for x in k4_sub)
    k4_cr = sum(int(x["n_crossed"]) for x in k4_sub)
    k4_pct = f"{100.0 * k4_fl / k4_cr:.1f}"
    k2_sub = [x for x in loso_info["k2_rows"] if abs(parse_float(x["base_h"]) - (-1.0)) < 1e-6 and abs(parse_float(x["phi_z"]) - 0.6) < 1e-6]
    k2_fix_g = f"{mean_fin([mean_fin([parse_float(x['pvs_psnr']) - parse_float(x['unif_psnr']) for x in k2_sub if x['sequence'] == s]) for s in SCORED_SEQS]):+.2f}"
    # Median-gain sample (seq_2020_06_04 t=1..15 at B50, rank 8 of 15 = t=12) from raw per-frame CSVs
    _h_s04 = {int(r["frame_index"]): r for r in fac_ba[("B50", HEADLINE_ARM)] if r["sequence"] == "seq_2020_06_04"}
    _u_s04 = {int(r["frame_index"]): r for r in fac_ba[("B50", "uniform__ayar_paper")] if r["sequence"] == "seq_2020_06_04"}
    _med_rank = sorted((parse_float(_h_s04[t]["PSNR"]) - parse_float(_u_s04[t]["PSNR"]), t) for t in range(1, 16))
    _med_gain, _med_t = _med_rank[len(_med_rank) // 2]
    med_ours_m = f"{parse_float(_h_s04[_med_t]['PSNR']):.2f}"
    med_ours_f = f"{parse_float(_h_s04[_med_t]['full_PSNR']):.2f}"
    med_ours_rows = f"{(1.0 - parse_float(_h_s04[_med_t]['missing_fraction'])) * 100.0:.1f}%"
    med_host_m = f"{parse_float(_u_s04[_med_t]['PSNR']):.2f}"
    med_host_f = f"{parse_float(_u_s04[_med_t]['full_PSNR']):.2f}"
    med_gain_s = f"{_med_gain:.2f}"
    # Logged acquisition budgets (time_total and kept row shares) directly from raw per-frame CSVs
    def _mean_col(rows_list: list[dict], col: str) -> float:
        return mean_fin([parse_float(r[col]) for r in rows_list])
    ours_b50_t = f"{_mean_col(fac_ba[('B50', HEADLINE_ARM)], 'time_total'):.2f}"
    ours_b50_rows = f"{(1.0 - _mean_col(fac_ba[('B50', HEADLINE_ARM)], 'missing_fraction')) * 100.0:.1f}%"
    unif_b50_t = f"{_mean_col(fac_ba[('B50', 'uniform__ayar_paper')], 'time_total'):.2f}"
    unif_b50_rows = f"{(1.0 - _mean_col(fac_ba[('B50', 'uniform__ayar_paper')], 'missing_fraction')) * 100.0:.1f}%"
    org_b50_t_val = _mean_col(org_ba[("B50", "org_default__ayar_paper")], "time_total")
    org_b50_t_tok = f"{org_b50_t_val:.2f}"
    org_b50_over_tok = f"+{(org_b50_t_val / 100.0 - 1.0) * 100.0:.1f}%"
    ours_b25_t = f"{_mean_col(fac_ba[('B25', HEADLINE_ARM)], 'time_total'):.2f}"
    ours_b25_rows = f"{(1.0 - _mean_col(fac_ba[('B25', HEADLINE_ARM)], 'missing_fraction')) * 100.0:.1f}%"
    unif_b25_t = f"{_mean_col(fac_ba[('B25', 'uniform__biharmonic')], 'time_total'):.2f}"
    unif_b25_rows = f"{(1.0 - _mean_col(fac_ba[('B25', 'uniform__biharmonic')], 'missing_fraction')) * 100.0:.1f}%"

    # Stale B50 per-sequence win counts directly from raw stale logs (A1 & A0 vs pvs_shipped and uniform__ayar_paper)
    def _stale_seq(btag: str, arm: str, seq: str) -> float:
        return mean_fin([parse_float(r["PSNR"]) for r in stale_ba[(btag, arm)] if r["sequence"] == seq])

    stale_b50_wins_a1_pvs = sum(1 for s in EXPECTED_STALE_COUNTS if _stale_seq("B50", HEADLINE_ARM, s) > _stale_seq("B50", "pvs_shipped", s))
    stale_b50_wins_a1_uay = sum(1 for s in EXPECTED_STALE_COUNTS if _stale_seq("B50", HEADLINE_ARM, s) > _stale_seq("B50", "uniform__ayar_paper", s))
    stale_b50_wins_a0_uay = sum(1 for s in EXPECTED_STALE_COUNTS if _stale_seq("B50", PREV_ROUTED_ARM, s) > _stale_seq("B50", "uniform__ayar_paper", s))
    _check(stale_b50_wins_a1_pvs == 3, f"Expected 3/3 stale B50 wins vs pvs_shipped, got {stale_b50_wins_a1_pvs}")
    _check(stale_b50_wins_a1_uay == 3 and stale_b50_wins_a0_uay == 2,
           f"Expected 3/3 (headline) and 2/3 (A0) stale B50 wins vs uniform__ayar_paper, got A1={stale_b50_wins_a1_uay}, A0={stale_b50_wins_a0_uay}")
    stale_s2_a1_d = f"{_stale_seq('B50', HEADLINE_ARM, 'seq_gwy_0xx_2') - _stale_seq('B50', 'uniform__ayar_paper', 'seq_gwy_0xx_2'):+.3f}"
    stale_s2_a0_d = f"{_stale_seq('B50', PREV_ROUTED_ARM, 'seq_gwy_0xx_2') - _stale_seq('B50', 'uniform__ayar_paper', 'seq_gwy_0xx_2'):+.3f}"
    n_asserts += 2

    rt_b50_dprev = f"{st_b50_prev['pt_eq']:+.3f}"
    rt_b50_dprev_ci = f"[{st_b50_prev['lo_eq']:+.3f}, {st_b50_prev['hi_eq']:+.3f}]"
    rt_b25_dprev = f"{st_b25_prev['pt_eq']:+.3f}"
    rt_b25_dprev_ci = f"[{st_b25_prev['lo_eq']:+.3f}, {st_b25_prev['hi_eq']:+.3f}]"
    rt_b50_dpvs = f"{st_b50_pvs['pt_eq']:+.3f}"
    rt_b50_ci = f"[{st_b50_pvs['lo_eq']:+.3f}, {st_b50_pvs['hi_eq']:+.3f}]"
    rt_b50_duay = f"{st_b50_uay['pt_eq']:+.3f}"
    rt_b50_duay_ci = f"[{st_b50_uay['lo_eq']:+.3f}, {st_b50_uay['hi_eq']:+.3f}]"
    rt_b50_dbih = f"{st_b50_bih['pt_eq']:+.3f}"
    rt_b25_dpvs = f"{st_b25_pvs['pt_eq']:+.3f}"
    rt_b25_ci = f"[{st_b25_pvs['lo_eq']:+.3f}, {st_b25_pvs['hi_eq']:+.3f}]"
    rt_b25_pool_d = f"{st_b25_pvs['pt_pool']:+.3f}"
    rt_b25_pool_ci = f"[{st_b25_pvs['lo_pool']:+.3f}, {st_b25_pvs['hi_pool']:+.3f}]"
    rt_b25_dbih = f"{st_b25_bih['pt_eq']:+.3f}"
    rt_b25_du10 = f"{st_b25_u10['pt_eq']:+.3f}"
    rt_b25_du10_ci = f"[{st_b25_u10['lo_eq']:+.3f}, {st_b25_u10['hi_eq']:+.3f}]"
    rt_b25_du10_f = f"{st_b25_u10_f['pt_eq']:+.3f}"
    rt_b25_du10_f_ci = f"[{st_b25_u10_f['lo_eq']:+.3f}, {st_b25_u10_f['hi_eq']:+.3f}]"
    rt_b25_dorg = f"{st_b25_org['pt_eq']:+.3f}"
    rt_b25_dorg_ci = f"[{st_b25_org['lo_eq']:+.3f}, {st_b25_org['hi_eq']:+.3f}]"
    rt_b25_dorg_f = f"{st_b25_org_f['pt_eq']:+.3f}"
    rt_b25_dorg_f_ci = f"[{st_b25_org_f['lo_eq']:+.3f}, {st_b25_org_f['hi_eq']:+.3f}]"
    org_b25_t_tok = f"{org_b25_t:.2f}"
    org_b25_over_tok = f"+{org_b25_over:.1f}%"

    # Verify every cell of the two docs/results.md line-skipping tables (50% and 25%) directly against raw logs.
    # Rows use plain method names; this map is the one docs/results.md prints in its code block.
    RESULTS_DOC_ARMS = {
        "Adaptive rows + routed weighted ensemble (headline)": HEADLINE_ARM,
        "Adaptive rows + routed no-flip network": PREV_ROUTED_ARM,
        "Adaptive rows + spatial filler (baseline)": "pvs_shipped",
        "Adaptive rows + biharmonic fill": "pvs_rows__biharmonic",
        "Adaptive rows + Ayar et al. (2025) paper-mask network (unrouted)": "pvs_rows__ayar_paper",
        "Adaptive rows + Ayar et al. (2025) 10-recipe network": "pvs_rows__ayar_10recipe",
        "Closed-loop adaptive rows + Ayar et al. (2025) paper-mask network": "pvs_closedloop__ayar_paper",
        "Uniform rows + Ayar et al. (2025) paper-mask network": "uniform__ayar_paper",
        "Uniform rows + Ayar et al. (2025) paper-mask network (unrouted; 31 of 42 gaps have width 4 > 3)": "uniform__ayar_paper",
        "Uniform rows + Ayar et al. (2025) 10-recipe network": "uniform__ayar_10recipe",
        "Uniform rows + biharmonic fill": "uniform__biharmonic",
        "Uniform rows + spatial bridge": "uniform__bridge",
    }
    for arm_k in set(RESULTS_DOC_ARMS.values()):
        _check(f"-> {arm_k}" in results_doc, f"docs/results.md arm map does not list {arm_k}")
    n_rm_rows = 0
    for cur_rb, head in (("B50", "### 50% scan-time budget (100.0 of 200 line-times)"), ("B25", "### 25% scan-time budget (50.0 of 200 line-times)")):
        rm_tbl = re.search(re.escape(head) + r"\n\n\| Method \|[^\n]*\n\|[-:| ]+\|\n((?:\|[^\n]*\n)+)", results_doc)
        _check(rm_tbl is not None, f"Missing {cur_rb} line-skipping table in docs/results.md")
        rm_rows = rm_tbl.group(1).splitlines()
        _check(len(rm_rows) == 11, f"Expected 11 rows in docs/results.md {cur_rb} table, got {len(rm_rows)}")
        for ln in rm_rows:
            parts = [_strip_md(p) for p in ln.strip().strip("|").split("|")]
            _check(len(parts) == 6 and parts[0] in RESULTS_DOC_ARMS, f"docs/results.md {cur_rb} row not recognised: {ln[:90]!r}")
            arm_k = RESULTS_DOC_ARMS[parts[0]]
            rs_a = fac_ba[(cur_rb, arm_k)]
            check_close(f"RM_RT/{cur_rb}/{arm_k}/PSNR", float(parts[1]), round(_fac_m4(cur_rb, arm_k, "PSNR"), 3), tol=1e-6)
            check_close(f"RM_RT/{cur_rb}/{arm_k}/full_PSNR", float(parts[2]), round(_fac_m4(cur_rb, arm_k, "full_PSNR"), 3), tol=1e-6)
            if arm_k != "pvs_shipped":
                st = _routed_boot_pair(rs_a, fac_ba[(cur_rb, "pvs_shipped")], "PSNR")
                exp_eq = f"{st['pt_eq']:+.3f} [{st['lo_eq']:+.3f}, {st['hi_eq']:+.3f}] ({st['seqs_pos']} of 4)"
                exp_pl = f"{st['pt_pool']:+.3f} [{st['lo_pool']:+.3f}, {st['hi_pool']:+.3f}]"
                _check(parts[3] == exp_eq, f"RM_RT/{cur_rb}/{arm_k}/d4 mismatch: got {parts[3]!r}, exp {exp_eq!r}")
                _check(parts[4] == exp_pl, f"RM_RT/{cur_rb}/{arm_k}/dpool mismatch: got {parts[4]!r}, exp {exp_pl!r}")
            else:
                _check(parts[3] == "0.000 (baseline)" and parts[4] == "0.000 (baseline)", f"RM_RT/{cur_rb}/pvs_shipped baseline cells: {parts[3:5]}")
            check_close(f"RM_RT/{cur_rb}/{arm_k}/fill_ms", float(parts[5]), round(median_fin([parse_float(x["fill_ms"]) for x in rs_a]), 1), tol=1e-6)
            recomputed_tokens.update(parts[1:5])
            n_rm_rows += 1
            n_asserts += 5
    _check(n_rm_rows == 22, f"docs/results.md line-skipping tables have {n_rm_rows} rows, expected 22")

    routed_a1_disclosure = (
        "the Ayar et al. (2025) Partial-CNN component uses flip-trained weights (the same flips as `pconv_k3` and `drunet_ft`), "
        "which I chose after comparing both versions on these same 4 development sequences under a pre-registered bar; "
        "the no-flip version is shown beside it."
    )
    routed_core_tokens = (
        HEADLINE_ARM, PREV_ROUTED_ARM,
        rt_b50_m, rt_b50_pl, rt_b50_f, rt_b25_m, rt_b25_pl, rt_b25_f,
        prev_b50_m, prev_b25_m,
        rt_b50_dprev, rt_b50_dprev_ci, rt_b25_dprev, rt_b25_dprev_ci,
        rt_b50_dpvs, rt_b50_ci, rt_b50_duay, rt_b50_duay_ci, rt_b50_dbih,
        rt_b25_dpvs, rt_b25_ci, rt_b25_pool_d, rt_b25_pool_ci, rt_b25_dbih,
        rt_b25_du10, rt_b25_du10_ci, rt_b25_du10_f, rt_b25_du10_f_ci,
        rt_b25_dorg, rt_b25_dorg_ci, rt_b25_dorg_f, rt_b25_dorg_f_ci,
        org_b25_t_tok, org_b25_over_tok,
        rt_b50_st, rt_b25_st, f"{stale_b50_wins_a1_uay}/3", stale_s2_a1_d, stale_s2_a0_d,
        "44.444", "256", routed_a1_disclosure,
    )

    # Tokens the old root README carried now live in README.md + docs/results.md (plain-language rewrite).
    # Wording-only tokens (verbatim config rows, the selection sentence, labels, provenance hashes) stay
    # asserted in spikes/README.md and pvs_hw/RESULTS.md; numeric tokens must appear in README.md or docs/results.md.
    root_docs_text = root_readme + "\n" + results_doc
    ROOT_DOC_WORDING_TOKENS = {
        routed_a1_disclosure, A2_LABEL, "DRAFT — NOT YET DUAL-GATED", "ayar2025_pcnn_paper_rot8", "4970ba9",
        "Ayar et al. 2025 network, trained with the same random flips as `pconv_k3` and `drunet_ft`; development, K=3",
    }

    def _assert_root_doc_token(tok: str) -> None:
        nonlocal n_asserts
        if tok in ROOT_DOC_WORDING_TOKENS:
            recomputed_tokens.add(tok)
            return
        if "`" in tok:
            m_num = re.match(r"[+-]?\d+\.\d+", tok)
            _check(m_num is not None, f"unexpected formatted token {tok!r}")
            tok = m_num.group(0)
        if re.fullmatch(r"\d+/\d+", tok):
            recomputed_tokens.add(tok)
            _check(tok in root_docs_text or tok.replace("/", " of ") in root_docs_text,
                   f"README.md + docs/results.md: {tok!r} not found")
            n_asserts += 1
            return
        _assert_token_in("README.md + docs/results.md", root_docs_text, tok)

    for tok in (r50_p, r50_pf, r50_pool, r50_du, r50_dr, r50_ds, r25_p, r25_pf, h50_p, h50_pf, h50_s, h50_sf,
                h25_p, h25_pf, h25_s, h25_sf, h50_s_st, h25_s_st, h25_p_ov, h25_p_st, gmax_r50, gmax_h50,
                bih_u, bih_uf, dru_u, dru_uf, pc_u, pc_uf, ayp_u, ayp_uf, ay10_u, ay10_uf,
                pl_ayp_f, pl_ayp_m, pl_ay10_f, pl_bih_f, pl_lin_f,
                f"{rt_b50_m} dB` missing", f"{rt_b25_m} dB` missing",
                "38.751", "development", "DRAFT — NOT YET DUAL-GATED", k2_fix_g) + routed_core_tokens + a1_core_tokens + a2_core_tokens:
        _assert_root_doc_token(tok)
    for tok in (pl_ayp_f, pl_ayp_m, pl_ay10_f, pl_bih_f, pl_lin_f,
                f"{rt_b50_m} dB` missing", f"{rt_b25_m} dB` missing",
                "development") + routed_core_tokens + a1_core_tokens + a2_core_tokens:
        _assert_token_in("spikes/README.md", sr_text, tok)
    for tok in (bih_u, bih_uf, ayp_u, ayp_uf, ay10_u, ay10_uf, pl_ayp_f, pl_ayp_m, pl_ay10_f, pl_bih_f, pl_lin_f,
                f"{rt_b50_m} dB missing-pixel PSNR", f"{rt_b25_m} dB missing-pixel PSNR",
                "development") + routed_core_tokens + a1_core_tokens + a2_core_tokens:
        _assert_token_in("pvs_hw/RESULTS.md", results_md, tok)
    for tok in (
        "DRAFT — NOT YET DUAL-GATED", "development", "<repo link>",
        "68 offline literature lookups",
        "63.0%", lat_line_ms, rt_b50_fill_ms,
        rt_b50_m, rt_b50_f, rt_b25_m, rt_b25_f,
        rt_b50_dpvs, rt_b50_ci, rt_b50_duay, rt_b50_duay_ci,
        f"{st_b50_uay_f['pt_eq']:+.3f}",
        rt_b50_dbih, f"[{st_b50_bih['lo_eq']:+.3f}, {st_b50_bih['hi_eq']:+.3f}]",
        f"{st_b50_ubih['pt_eq']:+.3f}", f"[{st_b50_ubih['lo_eq']:+.3f}, {st_b50_ubih['hi_eq']:+.3f}]",
        rt_b25_dbih, f"[{st_b25_bih['lo_eq']:+.3f}, {st_b25_bih['hi_eq']:+.3f}]",
        rt_b25_du10, rt_b25_du10_ci,
        f"{st_b25_ubih['pt_eq']:+.3f}", f"[{st_b25_ubih['lo_eq']:+.3f}, {st_b25_ubih['hi_eq']:+.3f}]",
        f"{st_b25_ubrg['pt_eq']:+.3f}", f"[{st_b25_ubrg['lo_eq']:+.3f}, {st_b25_ubrg['hi_eq']:+.3f}]",
        pl_a1_m, f"{a1_pl_bih[0]:+.3f}", f"{_fac_m4('B25', 'pvs_rows__ayar_paper', 'PSNR'):.3f}",
        f"{_mean4('raster_B50', 'pvs', 'coverage_90'):.3f}", f"{_steep4('raster_B50', 'pvs'):.3f}",
        f"{_mean4('raster_B25', 'pvs', 'coverage_90'):.3f}", f"{_steep4('raster_B25', 'pvs'):.3f}",
        k8_scar_g, f"{k4_pct}%",
        med_ours_m, med_ours_f, med_ours_rows, med_host_m, med_host_f, f"+{med_gain_s}",
        unif_b50_t, unif_b50_rows,
        # rows-scanned shares sit in Table 1's "Rows (%)" column without the % sign
        *(f"| {r.rstrip('%')} |" for r in (ours_b50_rows, ours_b25_rows, unif_b25_rows)),
        "fig1_system_diagram.png", "fig2_real_sample_comparison.png", "fig3_headline_comparison.png",
    ):
        _assert_token_in("SUMMARY_2PAGE.md", summary_2p, tok)
    # Numbers the readable-102 rewrite removed from SUMMARY_2PAGE.md / FORM_BLURB.md stay asserted where they are still stated.
    for tok in (lat_hop_us, r50_ds, rt_b25_fill_ms, rt_b50_pl, rt_b25_pl, prev_b50_m,
                f"{st_b50_ubrg['pt_eq']:+.3f}", f"[{st_b50_ubrg['lo_eq']:+.3f}, {st_b50_ubrg['hi_eq']:+.3f}]",
                pl_a1_f, pl_bih_f, pl_lin_f, f"{a1_pl_lin[0]:+.3f}", k8_creep1_g, k8_creep2_g,
                f"{_fac_m4('B25', 'pvs_rows__ayar_paper', 'PSNR'):.3f}"):
        _assert_root_doc_token(tok)
    for tok in (pl_bih_m, pl_lin_m):
        _assert_token_in("spikes/README.md", sr_text, tok)
    _assert_token_in("pvs_hw/RESULTS.md", results_md, f"[{st_b50_uay_f['lo_eq']:+.3f}, {st_b50_uay_f['hi_eq']:+.3f}]")
    video_tokens = (
        "DRAFT — NOT YET DUAL-GATED", "development", "<repo link>",
        "63.0", lat_line_ms, rt_b50_fill_ms,
        med_ours_m, med_ours_f, med_host_m, med_host_f, med_gain_s,
        ours_b50_rows.rstrip("%"),
        ours_b25_rows.rstrip("%"),
        rt_b50_m, rt_b50_f, rt_b50_duay.lstrip("+"), f"{st_b50_uay_f['pt_eq']:.3f}",
        rt_b25_m, rt_b25_f, f"{st_b25_ubih['pt_eq']:.3f}",
        bih_u, pl_a1_m, pl_a1_f,
        f"{_mean4('raster_B50', 'pvs', 'coverage_90'):.3f}", f"{_steep4('raster_B50', 'pvs'):.3f}",
        k4_pct,
    )
    # The voice script spells numbers as spoken words ("sixty-three point zero"); a value counts as stated when
    # its digits or its spoken form appear. Values the voice no longer says stay allowed on screen (they are
    # recomputed from raw logs above), but at least the spoken set below must be stated in the script.
    spoken_required = {"63.0", lat_line_ms, med_gain_s, rt_b50_m, rt_b50_duay.lstrip("+"), f"{st_b25_ubih['pt_eq']:.3f}",
                       pl_a1_m, f"{_mean4('raster_B50', 'pvs', 'coverage_90'):.3f}", f"{_steep4('raster_B50', 'pvs'):.3f}", k4_pct}
    for tok in video_tokens:
        if not re.fullmatch(r"\d+(\.\d+)?", tok):
            _assert_token_in("VIDEO_SCRIPT_120S.md", video_script, tok)
        elif tok in spoken_required:
            _check(tok in video_script or _spoken_number(tok) in video_script,
                   f"VIDEO_SCRIPT_120S.md states neither {tok!r} nor {_spoken_number(tok)!r}")
            n_asserts += 1

    # Every number shown in the 120 s video (VIDEO_ONSCREEN_120S.txt; "code_" lines are commands/names)
    # must equal a video-script value recomputed above, or a structural count recomputed here.
    video_vals = {t.strip().lstrip("+").rstrip("%") for t in video_tokens}
    video_vals |= {f"{_mean4('raster_B50', 'pvs', 'coverage_90'):.3f}", f"{_steep4('raster_B50', 'pvs'):.3f}", pl_a1_f}
    # 25% slide: tie with the uniform 10-recipe network (point and 95% 4-sequence interval, recomputed from the logs)
    _st_u10 = _routed_boot_pair(fac_ba[("B25", HEADLINE_ARM)], fac_ba[("B25", "uniform__ayar_10recipe")], "PSNR")
    _check(_st_u10["lo_eq"] <= 0.0 <= _st_u10["hi_eq"], "25% uniform 10-recipe gain no longer a tie; fix the video's s3b_b25_gain2 line")
    video_vals |= {f"{abs(_st_u10[k]):.3f}" for k in ("pt_eq", "lo_eq", "hi_eq")}
    video_vals.add("95")  # level of the 95% 4-sequence bootstrap interval stated on that line
    n_replay_cmds = len(re.findall(r"`python3 -I -O spikes/1\.2-epfl-inpainting/[^`]+\.py[^`]*`", root_readme))
    _check(n_replay_cmds == 10, f"README.md lists {n_replay_cmds} replay commands, expected 10")
    budget_tags = sorted({b for (b, _a) in fac_ba})
    _check(budget_tags == ["B25", "B50"], f"headline budget tags {budget_tags}")
    n_head_frames = len(fac_ba[("B50", HEADLINE_ARM)])
    n_head_seqs = len({r["sequence"] for r in fac_ba[("B50", HEADLINE_ARM)]})
    structural = {"50": "B50 budget tag", "25": "B25 budget tag", "90": "coverage_90 interval level",
                  str(n_head_frames): "headline frames", str(n_head_seqs): "headline sequences", str(n_replay_cmds): "README replay commands"}
    # Citation year of the baseline paper: must match the repository's own reference (Ayar et al., 2025).
    ayar_years = set(re.findall(r"Ayar et al\.,? \(?(\d{4})", (SPIKE / "README.md").read_text(encoding="utf-8")))
    _check(ayar_years == {"2025"}, f"spike README.md cites Ayar et al. with years {sorted(ayar_years)}, expected ['2025']")
    structural["2025"] = "citation year of Ayar et al. (2025), from spike README.md"
    # Error-map colour scale: make_video_120s.py maps colours from 0 to the on-screen s3_scale_hi value.
    video_src = (SPIKE / "submission_pack" / "make_video_120s.py").read_text(encoding="utf-8")
    _check('ERR_SCALE_KEY = "s3_scale_hi"' in video_src and "err / self.err_max" in video_src,
           "make_video_120s.py no longer maps error-map colours from the on-screen s3_scale_hi value")
    scale_vals = {k: v for k, v in (ln.split("|", 1) for ln in (SPIKE / "submission_pack" / "VIDEO_ONSCREEN_120S.txt").read_text(encoding="utf-8").splitlines()
                                    if ln.startswith(("s3_scale_lo|", "s3_scale_hi|")))}
    _check(scale_vals.get("s3_scale_lo") == "0" and len(scale_vals) == 2, f"error-map scale lines {scale_vals}")
    structural["0"] = "error-map colour-scale start (s3_scale_lo)"
    structural[scale_vals["s3_scale_hi"]] = "error-map colour-scale top, % of height range (renderer reads it)"
    onscreen = (SPIKE / "submission_pack" / "VIDEO_ONSCREEN_120S.txt").read_text(encoding="utf-8")
    n_onscreen_nums = 0
    for ln in onscreen.splitlines():
        if not ln or ln.startswith("#") or ln.startswith("code_"):
            continue
        for num in re.findall(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])", ln.split("|", 1)[1]):
            _check(num in video_vals or num in structural, f"VIDEO_ONSCREEN_120S.txt number {num!r} is not a replay-asserted value: {ln!r}")
            n_onscreen_nums += 1
    _check(n_onscreen_nums >= 25, f"only {n_onscreen_nums} on-screen numbers checked")
    n_asserts += n_onscreen_nums
    for tok in (
        "DRAFT — NOT YET DUAL-GATED", "development", "<repo link>",
        "63.0%", lat_line_ms, rt_b50_fill_ms,
        rt_b50_m, rt_b50_duay,
        rt_b25_m, f"{st_b25_ubih['pt_eq']:+.3f}",
        f"{_mean4('raster_B50', 'pvs', 'coverage_90'):.3f}", f"{_steep4('raster_B50', 'pvs'):.3f}",
    ):
        _assert_token_in("FORM_BLURB.md", form_blurb, tok)

    # Assert no draft banner on any supporting sub-report (removed at ship freeze)
    for rel_sub in (
        "RESULTS.md",
        "side_102_pvs_vs_ayar/RESULTS.md",
        "side_102_pvs_vs_ayar/RESULTS_ROUTED_A1.md",
        "side_102_pvs_vs_ayar/routed_next/RESULTS_ROUTED_NEXT.md",
        "side_102b/RESULTS_AYAR_FAITHFUL.md",
        "drunet_fwsp_k3/RESULTS_K3.md",
        "k3_drunet_uq/RESULTS.md",
        "fairness_k3_pconv/RESULTS.md",
        "predict_to_omit/RESULTS.md",
        "fairness_drift_control/RESULTS.md",
    ):
        sub_txt = (SPIKE / rel_sub).read_text()
        # draft banners were removed at the 18 Dec 2026 ship freeze; fail if one comes back
        _check("DUAL-GATED" not in "\n".join(sub_txt.splitlines()[:5]), f"{rel_sub}: draft banner present in the first 5 lines")
        n_asserts += 1

    # Assert training-footing parity (initialisation & augmentation + file:line) directly against primary code and all 5 judge docs
    dru_src = (SPIKE / "drunet_fwsp_k3" / "colab_drunet_fwsp_k3.py").read_text().splitlines()
    pc_src = (SPIKE / "fairness_k3_pconv" / "run_k3_pconv.py").read_text().splitlines()
    pcc_src = (HERE / "train_pconv_k3_cuda.py").read_text().splitlines()
    pcol_src = (SPIKE / "train_pconv_colab.py").read_text().splitlines()
    aym_src = (SPIKE / "side_102b" / "ayar_faithful" / "model_ayar_faithful.py").read_text().splitlines()
    ayt_src = (SPIKE / "side_102b" / "ayar_faithful" / "train_ayar_faithful.py").read_text().splitlines()
    rt_src = (SPIKE / "side_102_pvs_vs_ayar" / "run_routed_pvs_ayar.py").read_text().splitlines()
    _check("drunet_gray.pth" in dru_src[58] and "default=128" in dru_src[171] and "default=6" in dru_src[173], "colab_drunet_fwsp_k3.py init/crop/masks mismatch")
    _check("0.5" in dru_src[412] and "flip(-1)" in dru_src[413] and "0.5" in dru_src[414] and "flip(-2)" in dru_src[415], "colab_drunet_fwsp_k3.py flips mismatch")
    _check("[160, 192]" in pc_src[49] and "102" in pc_src[48] and "fresh random init" in pc_src[53] and "augment=True" in pc_src[185], "run_k3_pconv.py mismatch")
    _check("18" in pc_src[172] and "9" in pc_src[172] and "5" in pc_src[172], "run_k3_pconv.py 5/9/18 masks mismatch")
    _check("[160, 192]" in pcc_src[38] and "102" in pcc_src[37] and "fresh random init" in pcc_src[42] and "augment=True" in pcc_src[109], "train_pconv_k3_cuda.py mismatch")
    _check("random.random() < 0.5" in pcol_src[209] and "random.random() < 0.5" in pcol_src[215], "train_pconv_colab.py flips mismatch")
    _check("xavier_uniform_" in aym_src[57] and "zeros_" in aym_src[59], "model_ayar_faithful.py init mismatch")
    _check("no augmentation" in ayt_src[20] and "CROP_200x300 = (192, 288)" in ayt_src[56], "train_ayar_faithful.py aug/crop mismatch")
    _check("0.30" in ayt_src[69] and "0.35" in ayt_src[69] and "max_run: int = 3" in ayt_src[70] and "default=102" in ayt_src[501], "train_ayar_faithful.py row mask/seed mismatch")
    ayt_full = "\n".join(ayt_src)
    _check('"--aug"' in ayt_full and "torch.flip" in ayt_full and '"--steps-per-fold"' in ayt_full, "train_ayar_faithful.py missing --aug flips / --steps-per-fold code")
    _check("MAX_RUN = 3" in rt_src[56], "run_routed_pvs_ayar.py MAX_RUN mismatch")
    n_asserts += 11

    # Assert exact sync between spikes/README.md K3-CONFIG TABLE / ROUTED-CONFIG TABLE / PAPERLIKE TABLE and pvs_hw/RESULTS.md §0.3, §5.3 & §5.4
    _check(m0_cfg.group(1) in results_md, "pvs_hw/RESULTS.md §0.3 ROUTED-CONFIG TABLE out of sync with spikes/README.md")
    _check(m_k3_cfg.group(1) in results_md, "pvs_hw/RESULTS.md §5.3 K3-CONFIG TABLE out of sync with spikes/README.md")
    _check(m_pl.group(1) in results_md, "pvs_hw/RESULTS.md §5.4 PAPERLIKE TABLE out of sync with spikes/README.md")
    n_asserts += 3

    a1_steps_str = " / ".join(str(x) for x in k3_info["a1_steps"])
    # Assert every numeric/config token in the parity tables & training-footing disclosures across all 5 judge docs
    # rows of the summary's Table 1 (and Figure 3), in order
    SUMMARY_T1_ROWS = (
        ("B50", HEADLINE_ARM), ("B50", "pvs_rows__biharmonic"), ("B50", "pvs_shipped"),
        ("B50", "uniform__ayar_paper"), ("B50", "uniform__biharmonic"),
        ("B25", HEADLINE_ARM), ("B25", "pvs_rows__biharmonic"), ("B25", "pvs_shipped"), ("B25", "uniform__ayar_10recipe"),
        ("B25", "uniform__biharmonic"), ("B25", "uniform__bridge"),
    )
    parity_required_per_doc = {
        "docs/results.md": [
            " / ".join(f"{x:,}" for x in k3_info["a1_steps"]) + " steps",
        ],
        "spikes/README.md": [
            "Pretrained `drunet_gray.pth`",
            "No flips; random `192x288` crop on `200x300` (full if ÷8); fresh 30–35% row mask (`<=3` consec) redrawn/step (1,500 s/fold, no plateau 0/3 folds)",
            "No flips; random `192x288` crop on `200x300` (full if ÷8); 10 fixed official-recipe masks/img (no redraw) (hard 300 s/fold stop)",
            "Random h-flip (`p=0.5`) + v-flip (`p=0.5`) per batch; random `128x128` crop; 6 fixed precomputed row-skipping masks/img (no redraw)",
            "Random h-flip (`p=0.5`) + v-flip (`p=0.5`) per sample; random `160x192` crop (reflect-pad if smaller); 5/9/18 fixed precomputed row/band/run masks/img (no redraw)",
            "**No flips** (paper states no augmentation); full frame if ÷8, random `192x288` crop only on `200x300`; **fresh 30–35% random row mask (`<=3` consec) redrawn/step**",
            "**Random h-flip (`p=0.5`) + v-flip (`p=0.5`) per sample** (same flips as `pconv_k3` and `drunet_ft`); full frame if ÷8, random `192x288` crop only on `200x300`; **fresh 30–35% random row mask (`<=3` consec) redrawn/step**",
            "**No flips** (paper states no augmentation); full frame if ÷8, random `192x288` crop only on `200x300`; **10 fixed official-recipe masks/img** (no redraw)",
            f"Steps {a1_steps_str}",
            "colab_drunet_fwsp_k3.py:59,136-137,172,174,212,231-235,250-255,411-416,514",
            "run_k3_pconv.py:50,54,173-190",
            "model_ayar_faithful.py:56-60",
            "train_ayar_faithful.py:21,57,70-92,172-178,475",
            "side_102_aug/aug_flips/logs/train_paper_fold_{0,1,2}.jsonl",
            "(no flips; random `192x288` crop only for `200x300` frames)",
        ],
        "pvs_hw/RESULTS.md": [
            "Pretrained `drunet_gray.pth`",
            "Random h-flip (`p=0.5`) + v-flip (`p=0.5`) per batch; random `128x128` crop; 6 fixed precomputed row-skipping masks/img (no redraw)",
            "Random h-flip (`p=0.5`) + v-flip (`p=0.5`) per sample; random `160x192` crop (reflect-pad if smaller); 5/9/18 fixed precomputed row/band/run masks/img (no redraw)",
            "**No flips** (paper states no augmentation); full frame if ÷8, random `192x288` crop only on `200x300`; **fresh 30–35% random row mask (`<=3` consec) redrawn/step**",
            "**Random h-flip (`p=0.5`) + v-flip (`p=0.5`) per sample** (same flips as `pconv_k3` and `drunet_ft`); full frame if ÷8, random `192x288` crop only on `200x300`; **fresh 30–35% random row mask (`<=3` consec) redrawn/step**",
            "**No flips** (paper states no augmentation); full frame if ÷8, random `192x288` crop only on `200x300`; **10 fixed official-recipe masks/img** (no redraw)",
            f"Steps {a1_steps_str}",
            "random `192x288` crop only for `200x300` frames; see §5.3",
        ],
        "SUMMARY_2PAGE.md": [
            f"{fn(b, a, col):.3f}"
            for fn, col in ((_fac_m4, "PSNR"), (_fac_m4, "full_PSNR"))
            for b, a in SUMMARY_T1_ROWS
        ] + [
            # each baseline row's routed gain cells: point, 95% 4-sequence interval, sequences won
            f"| {st['pt_eq']:+.3f} | [{st['lo_eq']:+.3f}, {st['hi_eq']:+.3f}] | {st['seqs_pos']}/4"
            for b, a in SUMMARY_T1_ROWS if a != HEADLINE_ARM
            for st in (_routed_boot_pair(fac_ba[(b, HEADLINE_ARM)], fac_ba[(b, a)], "PSNR"),)
        ] + [
            # frame-pooled gain over the adaptive spatial filler at 25% (crosses zero), stated in the Table 1 caption
            "+{pt_pool:.3f} dB, [{lo_pool:+.3f}, {hi_pool:+.3f}]".format(
                **_routed_boot_pair(fac_ba[("B25", HEADLINE_ARM)], fac_ba[("B25", "pvs_shipped")], "PSNR")),
        ],
    }
    # pooled 391-frame scores left the summary's Table 1 ("pooled scores are in the README"); still asserted there
    parity_required_per_doc["spikes/README.md"] += [f"{_fac_pool(b, a, 'PSNR'):.3f}" for b, a in SUMMARY_T1_ROWS]
    doc_map = {
        "docs/results.md": results_doc,
        "spikes/README.md": sr_text,
        "pvs_hw/RESULTS.md": results_md,
        "SUMMARY_2PAGE.md": summary_2p,
    }
    for dname, toks in parity_required_per_doc.items():
        for tok in toks:
            _assert_token_in(dname, doc_map[dname], tok)

    # Assert forbidden stale tokens do NOT appear in judge-facing docs (incl. M6e multi-look "held-out"/"unseen" & unequal-wrapper B25 +10.583)
    unseen_re = re.compile(r"\bunseen\b", re.IGNORECASE)
    for name, txt in (("README.md", root_readme), ("docs/results.md", results_doc), ("spikes/README.md", sr_text), ("pvs_hw/RESULTS.md", results_md), ("SUMMARY_2PAGE.md", summary_2p), ("VIDEO_SCRIPT_120S.md", video_script), ("FORM_BLURB.md", form_blurb)):
        for bad in ("205–218 s", "255–259 s", "positive on all 4 sequences)", "~43 dB` on 815", "on their 815-image dataset",
                    "wins all 5 non-row", "pconv_k3` wins all 3", "45 held-out", "3 held-out", "+10.583"):
            if bad in txt:
                raise AssertionError(f"Stale/false token {bad!r} still present in {name}")
            n_asserts += 1
        m_u = unseen_re.search(txt)
        if m_u is not None:
            raise AssertionError(f"Forbidden multi-look token {m_u.group(0)!r} still present in {name}")
        n_asserts += 1

    # Root README Table 1: print_table1.py recomputes it from the raw per-frame logs. The README's
    # "Expected output" block must equal that stdout exactly, and every cell of the README's Markdown
    # Table 1 must equal the matching stdout row (rows %, missing, whole, gain, interval, sequences won).
    import subprocess
    pt1 = subprocess.run([sys.executable, "-I", str(SPIKE / "print_table1.py")], capture_output=True, text=True, check=False)
    _check(pt1.returncode == 0, f"print_table1.py failed: {pt1.stderr[-300:]!r}")
    pt1_out = pt1.stdout.rstrip("\n")
    _check(("```text\n" + pt1_out + "\n```") in root_readme, "README.md expected-output block differs from print_table1.py stdout")
    row_re = re.compile(r"^  (.+?)\s{2,}(\d+\.\d)\s+(\d+\.\d{3})\s+(\d+\.\d{3})\s+(reference|([+-]\d+\.\d{3}) dB \[([+-]\d+\.\d{3}), ([+-]\d+\.\d{3})\] \((\d)/4\))$")
    pt1_rows = [m for m in (row_re.match(ln) for ln in pt1_out.splitlines()) if m]
    _check(len(pt1_rows) == 11, f"print_table1.py printed {len(pt1_rows)} method rows, expected 11")
    md_t1 = re.search(r"\| Method \(development, 4 sequences, 391 frames\) \|[^\n]*\n\|[-:| ]+\|\n((?:\|[^\n]*\n)+)", root_readme)
    _check(md_t1 is not None, "README.md Table 1 (Markdown) not found")
    md_rows = [[_strip_md(c) for c in ln.strip().strip("|").split("|")] for ln in md_t1.group(1).splitlines()]
    md_rows = [r for r in md_rows if len(r) == 5 and r[1]]
    _check(len(md_rows) == 11, f"README.md Table 1 has {len(md_rows)} method rows, expected 11")
    for r, m in zip(md_rows, pt1_rows):
        _check(r[0] == m.group(1).strip(), f"README.md Table 1 row label {r[0]!r} != print_table1 {m.group(1).strip()!r}")
        _check((r[1], r[2], r[3]) == (m.group(2), m.group(3), m.group(4)), f"README.md Table 1 row {r[0]!r}: {r[1:4]} != {m.group(2, 3, 4)}")
        if m.group(5) == "reference":
            _check(r[4] == "Reference", f"README.md Table 1 row {r[0]!r}: gain cell {r[4]!r}, expected Reference")
        else:
            gm = re.fullmatch(r"([+-]\d+\.\d{3}) \[([+-]\d+\.\d{3}), ([+-]\d+\.\d{3})\] \((\d) of 4(?:, tie)?\)", r[4])
            _check(gm is not None and gm.groups() == m.group(6, 7, 8, 9), f"README.md Table 1 row {r[0]!r}: gain cell {r[4]!r} != {m.group(5)!r}")
            _check(("tie" in r[4]) == (float(m.group(7)) <= 0.0 <= float(m.group(8))), f"README.md Table 1 row {r[0]!r}: tie label does not match the interval")
        recomputed_tokens.update(g for g in m.groups()[1:] if g)
        n_asserts += 6
    # Root README Bond "Worked example": the quoted search, its lookup number and the first paper returned must match a
    # row of docs/valency/bond-calls.md; the change must match the docs/valency-ledger.md row; the result line is rebuilt
    # from the print_table1.py rows checked above (headline vs uniform rows + Ayar et al. (2025) network at 50%).
    we = re.search(r"\n\*\*Worked example\*\* \(lookup (\d+) of (\d+)\):\n\n1\. \*\*Search:\*\* \"([^\"\n]+)\"\.\n"
                   r"2\. \*\*Paper returned \(first result\):\*\* ([^\n]+)\n3\. \*\*What I changed:\*\* ([^\n]+)\n"
                   r"4\. \*\*What it produced:\*\* ([^\n]+)\n", root_readme)
    _check(we is not None, "README.md Worked example block not found")
    bond_text = (REPO / "docs" / "valency" / "bond-calls.md").read_text(encoding="utf-8")
    ledger_text = (REPO / "docs" / "valency-ledger.md").read_text(encoding="utf-8")
    we_row = re.search(r"(?m)^\| " + re.escape(we.group(1)) + r" \| [^|]+ \| `semantic_search_papers` \| " + re.escape(we.group(3))
                       + r" \| \[41078001\]\(https://pubmed\.ncbi\.nlm\.nih\.gov/41078001/\) \u2014 ([^<|]+?)\. \((\d{4})\)<br>", bond_text)
    _check(we_row is not None, f"bond-calls.md has no lookup {we.group(1)} with query {we.group(3)!r} whose first result is PMID 41078001")
    we_n_bond = len(re.findall(r"(?m)^\| \d+ \| 2026-", bond_text))
    _check(we.group(2) == str(we_n_bond), f"Worked example says {we.group(2)} lookups, call log has {we_n_bond}")
    _check(we.group(4) == f"Ayar et al. ({we_row.group(2)}), *{we_row.group(1)}*, Small Methods.", f"Worked example paper line {we.group(4)!r} differs from the call log")
    _check(re.search(r"\*\*Ayar et al\. \(" + we_row.group(2) + r"\)\*\*[^\n]*Small Methods[^\n]*PMID 41078001\) \| Defined the mask-renormalized partial-convolution "
                     r"architecture and 3-row maximum training gap[^\n]*defines the 1D row-skipping baseline for matched-budget comparisons\.", ledger_text) is not None,
           "docs/valency-ledger.md Ayar et al. row no longer records the baseline and the 3-row training gap")
    _check(we.group(5) == ("I re-implemented its partial-convolution network from scratch (trained on gaps of at most 3 rows) and made uniform row "
                           "skipping filled by that network my main baseline at the same scan-time budget. The paper lists per-frame adaptive skipping as open work."),
           f"Worked example change line differs: {we.group(5)!r}")
    we_head, we_base = pt1_rows[0], pt1_rows[3]
    _check(we_head.group(1).strip() == "Adaptive scanner + routed network ensemble" and we_base.group(1).strip() == "Uniform row skipping + Ayar et al. (2025) network",
           "print_table1.py row order changed")
    we_res = (f"at 50% scan time, my adaptive scanner and routed ensemble reach {we_head.group(3)} dB missing-pixel PSNR against {we_base.group(3)} dB "
              f"for this baseline, a gain of {we_base.group(6)} dB (95% interval [{we_base.group(7)}, {we_base.group(8)}] dB; {we_base.group(9)} of 4 sequences).")
    _check(we.group(6) == we_res, f"Worked example result line differs from raw logs; expected {we_res!r}")
    n_asserts += 6

    # Further README values, recomputed here from the same raw logs
    org_b25_rs = org_ba[("B25", "org_default__ayar_paper")]
    seq_long = "seq_2020_06_09_11"
    hb25 = {int(x["frame_index"]): parse_float(x["PSNR"]) for x in fac_ba[("B25", HEADLINE_ARM)] if x["sequence"] == seq_long}
    pb25 = {int(x["frame_index"]): parse_float(x["PSNR"]) for x in fac_ba[("B25", "pvs_shipped")] if x["sequence"] == seq_long}
    _check(len(hb25) == 270 and hb25.keys() == pb25.keys(), "longest-sequence frames do not pair")
    recomputed_tokens.update({
        f"{_fac_pool('B50', HEADLINE_ARM, 'full_PSNR'):.3f}", f"{_fac_pool('B25', HEADLINE_ARM, 'full_PSNR'):.3f}",
        f"{_fac_m4('B50', 'pvs_rows__ayar_paper', 'PSNR') - _fac_m4('B50', 'uniform__ayar_paper', 'PSNR'):+.3f}",
        f"{_fac_stale3('B50', 'uniform__ayar_paper', 'PSNR'):.3f}",
        f"{mean_fin([mean_fin([parse_float(x['PSNR']) for x in org_b25_rs if x['sequence'] == s]) for s in SCORED_SEQS]):.3f}",
        f"{mean_fin([mean_fin([parse_float(x['full_PSNR']) for x in org_b25_rs if x['sequence'] == s]) for s in SCORED_SEQS]):.3f}",
        f"{mean_fin([hb25[k] - pb25[k] for k in hb25]):+.3f}",
    })

    # Root README "Beyond accuracy" bullets: each bullet is rebuilt here from the raw per-frame logs and must
    # appear verbatim in the README, so a changed digit anywhere in a bullet fails.
    def _ba_m4(btag: str, arm: str, col: str) -> list[float]:
        return [mean_fin([parse_float(x[col]) for x in fac_ba[(btag, arm)] if x["sequence"] == s]) for s in SCORED_SEQS]
    bih_arm, uni_arm = "pvs_rows__biharmonic", "uniform__ayar_paper"
    bih_m4, uni_m4 = _ba_m4("B50", bih_arm, "PSNR"), _ba_m4("B50", uni_arm, "PSNR")
    bih_fr = {(x["sequence"], x["frame_index"]): parse_float(x["PSNR"]) for x in fac_ba[("B50", bih_arm)]}
    uni_fr = {(x["sequence"], x["frame_index"]): parse_float(x["PSNR"]) for x in fac_ba[("B50", uni_arm)]}
    _check(len(bih_fr) == 391 and bih_fr.keys() == uni_fr.keys(), "Beyond-accuracy frames do not pair (expected 391)")
    rows_pct = {a: 100.0 * (1.0 - mean_fin([parse_float(x["missing_fraction"]) for x in fac_ba[("B50", a)]])) for a in (bih_arm, uni_arm)}
    ba_b1 = (f"- **No network needed to beat the network baseline:** at 50% scan time, my adaptive scanner with biharmonic fill alone "
             f"(no neural network) reaches {mean_fin(bih_m4):.3f} dB missing-pixel PSNR, against {mean_fin(uni_m4):.3f} dB for uniform row "
             f"skipping with my scratch-trained Ayar et al. (2025) network ({mean_fin(bih_m4) - mean_fin(uni_m4):+.3f} dB; higher on "
             f"{sum(a > b for a, b in zip(bih_m4, uni_m4))} of {len(SCORED_SEQS)} sequences and on "
             f"{sum(bih_fr[k] > uni_fr[k] for k in bih_fr)} of {len(bih_fr)} frames). Both use the same {len(bih_fr)} frames, the same "
             f"scan-time cap and the same scorer, and the adaptive scanner measures fewer rows ({rows_pct[bih_arm]:.1f}% vs "
             f"{rows_pct[uni_arm]:.1f}%). Its worst single frame is lower ({min(bih_fr.values()):.2f} vs {min(uni_fr.values()):.2f} dB).")
    tm: dict = {}
    for btag in ("B50", "B25"):
        for arm in (HEADLINE_ARM, bih_arm, "pvs_shipped", uni_arm):
            rs = fac_ba[(btag, arm)]
            _check(len(rs) == 391, f"{btag} {arm}: {len(rs)} frames, expected 391")
            tt = [parse_float(x["time_total"]) for x in rs]
            tm[(btag, arm)] = (mean_fin(tt), max(tt), sum(v > parse_float(x["time_budget"]) for v, x in zip(tt, rs)), parse_float(rs[0]["time_budget"]))
        _check(tm[(btag, HEADLINE_ARM)] == tm[(btag, bih_arm)] == tm[(btag, "pvs_shipped")], f"{btag}: adaptive arms differ in scan time")
    h50, u50, h25, u25 = tm[("B50", HEADLINE_ARM)], tm[("B50", uni_arm)], tm[("B25", HEADLINE_ARM)], tm[("B25", uni_arm)]
    ba_b2 = (f"- **Never over the time cap:** at 50% scan time the adaptive scanner uses on average {h50[0]:.2f} of {h50[3]:.0f} line-times "
             f"(maximum {h50[1]:.2f}; {h50[2]} of 391 frames over the cap), against {u50[0]:.2f} for uniform row skipping; at 25% it uses "
             f"{h25[0]:.2f} against {u25[0]:.2f} of {h25[3]:.0f} line-times (maximum {h25[1]:.2f}; {h25[2]} of 391 frames over). "
             f"Line-times come from the assumed scan-time model.")
    _check(h50[3] == u50[3] == 100.0 and h25[3] == u25[3] == 50.0 and u50[2] == u25[2] == 0, "Beyond-accuracy time caps or uniform overshoots changed")
    k7_raster = [x for x in read_gz_rows(RES / "tierb_k7_latency_per_frame.csv.gz") if x["kind"] == "raster"]
    _check(len(k7_raster) > 0 and {x["decision_unit"] for x in k7_raster} == {"ms/line"}, "raster latency rows missing or not in ms/line")
    ba_b3 = (f"- **Fast line decisions:** the row planner chooses each next line in {median_fin([parse_float(x['dec_med']) for x in k7_raster]):.3f} ms "
             f"(median over {len(k7_raster)} frames of each frame's median decision time, on one CPU core).")
    for ba_b in (ba_b1, ba_b2, ba_b3):
        _check(("\n" + ba_b + "\n") in root_readme, f"README.md Beyond-accuracy bullet differs from raw logs; expected:\n{ba_b}")
        recomputed_tokens.add(ba_b)
        n_asserts += 1

    # Root README Bond section: the lookup count must equal the rows of the call log docs/valency/bond-calls.md.
    bond_log = (REPO / "docs" / "valency" / "bond-calls.md").read_text(encoding="utf-8")
    n_bond = len(re.findall(r"(?m)^\| \d+ \| 2026-", bond_log))
    _check(f"- **Calls recorded:** {n_bond} (" in bond_log, f"bond-calls.md header count differs from its {n_bond} table rows")
    for bond_tok in (f"I made {n_bond} literature lookups with Valency MCP Bond", f"All {n_bond} lookups with time, tool, query and returned papers",
                     f"returned by a Valency MCP Bond lookup during development ({n_bond} offline lookups"):
        _check(bond_tok in root_readme or bond_tok in (REPO / "docs" / "valency-ledger.md").read_text(encoding="utf-8"),
               f"Bond lookup count {n_bond} not stated as {bond_tok!r}")
        n_asserts += 1
    bond_counts = re.findall(r"\b(\d+) (?:offline |literature )?lookups\b", root_readme + (REPO / "docs" / "valency-ledger.md").read_text(encoding="utf-8"))
    _check(len(bond_counts) == 4 and set(bond_counts) == {str(n_bond)}, f"Bond lookup counts {bond_counts} in README.md / valency-ledger.md differ from the {n_bond} logged calls")

    # Bond attribution: every paper the README Bond section or the Bond table of docs/valency-ledger.md credits to Bond
    # must be a PubMed ID that a result row of docs/valency/bond-calls.md returned, with the same year. Papers found
    # outside Bond belong under the ledger's "Other literature (not from Bond)" heading and must not be named in the section.
    ledger_all = (REPO / "docs" / "valency-ledger.md").read_text(encoding="utf-8")
    other_hd = "\n## Other literature (not from Bond)\n"
    _check(ledger_all.count(other_hd) == 1, "docs/valency-ledger.md: 'Other literature (not from Bond)' heading missing")
    ledger_bond, ledger_other = ledger_all.split(other_hd)
    bond_returned = {(m.group(1), m.group(2)) for m in re.finditer(r"\[(\d+)\]\(https://pubmed\.ncbi\.nlm\.nih\.gov/\1/\) \u2014 [^<|]*?\((\d{4})\)", bond_log)}
    bond_credit: dict = {}
    for row in re.findall(r"(?m)^\| 2026-[^\n]+$", ledger_bond):
        cm = re.search(r"\*\*([A-Z][A-Za-z\-]+)[ ,][^*]*?\((\d{4})\)\*\*", row)
        pm = re.search(r"\(PMID (\d+)\)", row)
        _check(cm is not None and pm is not None, f"ledger Bond row without a first author, year and PMID: {row[:120]!r}")
        _check((pm.group(1), cm.group(2)) in bond_returned, f"ledger credits {cm.group(1)} ({cm.group(2)}) PMID {pm.group(1)} to Bond, but no bond-calls.md result row returned it")
        bond_credit[(cm.group(1), cm.group(2))] = pm.group(1)
        n_asserts += 1
    _check(len(bond_credit) >= 3, f"only {len(bond_credit)} Bond-credited ledger rows found")
    other_names = {(m.group(1), m.group(2)) for m in re.finditer(r"\*\*([A-Z][A-Za-z\-]+)[ ,][^*]*?\((\d{4})\)\*\*", ledger_other)}
    bond_sec = re.search(r"\n## How Valency MCP \(Bond\) shaped this work\n(.*?)\n## ", root_readme, re.S)
    _check(bond_sec is not None, "README.md Bond section not found")
    sec_names = set(re.findall(r"\b([A-Z][A-Za-z\-]+) et al\. \((\d{4})\)", bond_sec.group(1)))
    _check(len(sec_names) >= 3, f"README.md Bond section names only {sorted(sec_names)}")
    for nm in sorted(sec_names):
        _check(nm in bond_credit and nm not in other_names, f"README.md Bond section names {nm[0]} et al. ({nm[1]}), which no Bond lookup in bond-calls.md returned")
        n_asserts += 1

    # Root README number scan: a token check only proves a number occurs somewhere, so a one-digit edit to a
    # repeated number would pass. Every 3-decimal number in the root README must therefore equal (up to sign)
    # a number inside a token recomputed above from raw logs; numbers with another source are listed here.
    # docs/results.md also quotes numbers that other replays verify (static 3-fold benchmarks, stress tests, the
    # scanner redesign, the full factorial). Each one is pinned here to a sub-report that states it, and that
    # sub-report must still state it; a changed digit gives a value outside this set and fails.
    RESULTS_DOC_SUBREPORT_NUMS = {  # number -> replay-verified sub-report (under spikes/1.2-epfl-inpainting/) that states it
        **{n: 'side_102_pvs_vs_ayar/RESULTS.md' for n in ('0.008', '0.024', '0.041', '0.877', '1.026', '1.318', '33.745', '33.908', '34.087', '35.036', '37.706', '37.912', '38.676', '39.500')},
        **{n: 'pvs_hw/RESULTS.md' for n in ('0.063', '0.079', '0.089', '0.117', '0.153', '0.343', '0.554', '0.571', '0.887', '0.894', '0.909', '1.135', '1.295', '1.333', '1.549', '10.927', '11.315', '11.484', '3.790', '35.158', '39.323', '42.984', '43.886', '43.894', '48.929', '48.973', '5.143', '6.569', '9.235', '9.525')},
        **{n: 'fairness_k3_pconv/RESULTS.md' for n in ('0.263', '0.328')},
        **{n: 'drunet_fwsp_k3/RESULTS_K3.md' for n in ('0.339', '0.342', '36.706', '37.290', '37.439', '37.652', '37.914')},
        **{n: 'side_102b/RESULTS_AYAR_FAITHFUL.md' for n in ('0.630',)},
    }
    for n_val, rel in RESULTS_DOC_SUBREPORT_NUMS.items():
        _check(re.search(r"(?<![\w.])[+\-\u2212]?" + re.escape(n_val) + r"(?![\w.])", (SPIKE / rel).read_text(encoding="utf-8")) is not None,
               f"{rel} no longer states {n_val}")
    num_re = re.compile(r"(?<![\w.])[+\-\u2212]?(\d+\.\d{3})(?![\w.])")
    allowed_nums = {m.group(1) for tok in recomputed_tokens for m in num_re.finditer(tok)}
    for scan_name, scan_txt in (("README.md", root_readme), ("docs/results.md", results_doc)):
        n_root_nums = 0
        for m in num_re.finditer(scan_txt):
            _check(m.group(1) in allowed_nums or (scan_name == "docs/results.md" and m.group(1) in RESULTS_DOC_SUBREPORT_NUMS),
                   f"{scan_name} number {m.group(0)!r} is not a replay-recomputed value "
                   f"(context: {scan_txt[max(0, m.start() - 60):m.end() + 20]!r})")
            n_root_nums += 1
        _check(n_root_nums >= 20, f"only {n_root_nums} 3-decimal numbers found in {scan_name}")
        n_asserts += n_root_nums

    # Assert multi-look Judge Package sub-reports, BLIND_LOOKS.md & THIRD_PARTY.md do NOT claim "held-out", "strictly untouched", or "unseen"
    subreport_forbidden_re = re.compile(r"\bheld[- ]out\b|\bstrictly untouched\b|\bunseen\b", re.IGNORECASE)
    for rel_path in (
        "THIRD_PARTY.md",
        "spikes/1.2-epfl-inpainting/RESULTS.md",
        "spikes/1.2-epfl-inpainting/predict_to_omit/RESULTS.md",
        "spikes/1.2-epfl-inpainting/k3_drunet_uq/RESULTS.md",
        "spikes/1.2-epfl-inpainting/fairness_drift_control/RESULTS.md",
        "spikes/1.2-epfl-inpainting/drunet_fwsp_k3/RESULTS_K3.md",
        "spikes/1.2-epfl-inpainting/valency_notes.md",
    ):
        txt = (REPO / rel_path).read_text()
        m = subreport_forbidden_re.search(txt)
        if m is not None:
            raise AssertionError(f"Forbidden multi-look token {m.group(0)!r} still present in {rel_path}")
        n_asserts += 1
    if unseen_re.search((REPO / "BLIND_LOOKS.md").read_text()) is not None:
        raise AssertionError("Forbidden token 'unseen' still present in BLIND_LOOKS.md")
    n_asserts += 1

    # Assert every "scored N times" look count and the side-branch line match BLIND_LOOKS.md section 7
    ledger_txt = (REPO / "BLIND_LOOKS.md").read_text()
    lc_bullets = [ln for ln in ledger_txt.splitlines() if ln.startswith("- **Local development look count on the 4 timestamped sequences (391 frames):**")]
    _check(len(lc_bullets) == 1, f"BLIND_LOOKS.md: expected 1 section-7 look-count bullet, found {len(lc_bullets)}")
    m_lc = re.search(r"\*\*(\d+) total local development looks\*\* in this branch's history", lc_bullets[0])
    _check(m_lc is not None, "BLIND_LOOKS.md: section-7 look count not found")
    ledger_looks = int(m_lc.group(1))
    ledger_rows = re.findall(r"^\| (\d+) \(local dev\) \|", ledger_txt, re.MULTILINE)
    rows_int = [int(x) for x in ledger_rows]
    _check(bool(rows_int) and rows_int == list(range(rows_int[0], ledger_looks + 1)), f"BLIND_LOOKS.md section-7 numbered rows {ledger_rows} do not end at look {ledger_looks}")
    side_part = lc_bullets[0].split("Other side branches also scored the same 4 + 3 sequences", 1)
    _check(len(side_part) == 2 and "DROP" in side_part[1], "BLIND_LOOKS.md: dropped side-branch sentence not found")
    ledger_side = len(set(re.findall(r"`(side-102-[a-z0-9-]+)`", side_part[1])))
    _check(ledger_side > 0, "BLIND_LOOKS.md: no side branches parsed")
    results_md_txt = (HERE / "RESULTS.md").read_text()
    for name, txt, n_expected in (
        ("README.md", (REPO / "README.md").read_text(), 2),
        ("docs/results.md", (REPO / "docs" / "results.md").read_text(), 2),
        ("spikes/README.md", (SPIKE / "README.md").read_text(), 3),
        ("pvs_hw/RESULTS.md", results_md_txt, 2),
    ):
        counts = [int(x) for x in re.findall(r"scored (\d+) times", txt)]
        _check(len(counts) == n_expected, f"{name}: expected {n_expected} 'scored N times' look counts, found {len(counts)}")
        _check(all(c == ledger_looks for c in counts), f"{name}: look counts {counts} != BLIND_LOOKS.md {ledger_looks}")
        n_asserts += 1
    side_line = (
        f"> **Side-branch scorings:** besides the {ledger_looks} looks on this branch, {ledger_side} side branches "
        "(all dropped, verdict `DROP`) also scored these 4 + 3 development sequences; they are listed in `BLIND_LOOKS.md` §7."
    )
    _check(results_md_txt.count(side_line) == 1, "pvs_hw/RESULTS.md: side-branch scorings line missing or out of sync with BLIND_LOOKS.md")
    n_asserts += 1
    for rel_md, look_no in (
        ("side_102_pvs_vs_ayar/routed_next/RESULTS_ROUTED_NEXT.md", 7),
        ("side_102_pvs_vs_ayar/routed_next6/RESULTS_ROUTED_NEXT6.md", 8),
    ):
        hdr = f"this scoring is recorded as development look {look_no} (not held out) in `BLIND_LOOKS.md` §7."
        md_txt = (SPIKE / rel_md).read_text()
        _check(md_txt.count(hdr) == 1 and "`0` `BLIND_LOOKS.md` rows" not in md_txt, f"{rel_md}: header look number out of sync with BLIND_LOOKS.md")
        _check(look_no <= ledger_looks, f"{rel_md}: look {look_no} > ledger count {ledger_looks}")
        n_asserts += 1

    # Assert WEIGHTS_SHA256SUMS pins all 6 committed A0/A1 checkpoints matching results_routed_a1/routed_a1_run_meta.json
    w_dir = SPIKE / "side_102_pvs_vs_ayar"
    w_sums_path = w_dir / "WEIGHTS_SHA256SUMS"
    _check(w_sums_path.exists(), f"Missing {w_sums_path}")
    w_map = {}
    for line in w_sums_path.read_text().splitlines():
        line = line.strip()
        if line:
            h, rel = line.split("  ", 1)
            w_map[rel] = h
            wf = w_dir / rel
            _check(wf.is_file(), f"Missing committed checkpoint file: {wf}")
            _check(sha256_file(wf) == h, f"SHA-256 mismatch on committed checkpoint {rel}")
    ra1_meta = json.loads((ROUTED_A1_RES / "routed_a1_run_meta.json").read_text())
    expected_w = {}
    for arm_key, pfx in (("A0", "a0"), ("A1", "a1")):
        for fold in (0, 1, 2):
            expected_w[f"{pfx}/ayar_faithful_paper_fold_{fold}.pt"] = ra1_meta["checkpoints"][arm_key][f"paper_fold_{fold}"]["file_sha256"]
    _check(w_map == expected_w, f"WEIGHTS_SHA256SUMS mismatch vs routed_a1_run_meta.json: got {w_map} vs {expected_w}")
    n_asserts += 12

    return n_asserts


def run_live_spot_check() -> str:
    """Live CPU execution spot-check on seq_2020_06_04 t=0..15 from committed replay_adaptive_pack.npz."""
    import time
    import numpy as np

    for p in (str(HERE), str(HERE.parent)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import hw_generator as hg
    import pvs
    from metrics_utils import compute_metrics
    from run_pvs_loso import make_profile

    t0 = time.perf_counter()
    pack_path = HERE.parent / "artifacts" / "replay_adaptive_pack.npz"
    if not pack_path.exists():
        raise FileNotFoundError(f"Missing committed pack for --live spot check: {pack_path}")
    pack = np.load(pack_path)
    frames = [pack["seq_2020_06_04"][i].astype(np.float64) for i in range(pack["seq_2020_06_04"].shape[0])]
    H, W = frames[0].shape

    # Optional cross-check of pinned fold params against pvs_loso_summary.json if present
    summary_path = RES / "pvs_loso_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        for tag, pinned_se in SEQ_0604_LOSO_SELECTION.items():
            ref_se = summary["loso_selection"][tag]["per_heldout_seq"]["seq_2020_06_04"]
            for k, v in pinned_se.items():
                if isinstance(v, list):
                    _check(len(v) == len(ref_se[k]), f"live fold param len mismatch {tag}/{k}")
                    for i, (a, b) in enumerate(zip(v, ref_se[k])):
                        check_close(f"live_se/{tag}/{k}[{i}]", float(a), float(b))
                elif isinstance(v, (int, float)):
                    check_close(f"live_se/{tag}/{k}", float(v), float(ref_se[k]))
                else:
                    _check(v == ref_se[k], f"live fold param mismatch {tag}/{k}: {v!r} vs {ref_se[k]!r}")

    loso_rows = read_gz_rows(RES / "loso_per_frame.csv.gz")
    csv_index: dict[tuple[str, str, int], dict] = {}
    for r in loso_rows:
        if r["sequence"] == "seq_2020_06_04":
            tag = f"{r['kind']}_B{int(round(float(r['budget_frac']) * 100))}"
            csv_index[(tag, r["method"], int(r["frame_index"]))] = r

    max_psnr_diff = 0.0
    max_cov_diff = 0.0
    n_checked = 0
    for kind, B in (("raster", 0.50), ("hopping", 0.50)):
        tag = f"{kind}_B{int(round(B * 100))}"
        prof = make_profile(kind, B)
        T = B * hg.dense_time(prof, (H, W))
        se = SEQ_0604_LOSO_SELECTION[tag]
        lam_map = {
            "uniform": se["lam_groups_uniform"],
            "uniform_rotating_fused": se["lam_groups_rot_fused"],
            "gp_kriging": se["lam_groups_gp_kriging"],
            "slads_erd": se["lam_groups_slads_erd"],
            "pvs": se["lam_prior"],
        }
        for mname in ("uniform", "uniform_rotating_fused", "gp_kriging", "slads_erd", "pvs"):
            gmask = pvs.uniform_grid(H, W, prof, T, se["uniform_family"]) if (kind == "hopping" and mname in ("uniform", "gp_kriging")) else None
            if mname == "uniform_rotating_fused":
                cfg = pvs.PVSConfig(kappa=se["kappa"], tau=se["tau_rot_fused"])
            elif mname == "pvs":
                cfg = pvs.PVSConfig(kappa=se["kappa"], tau=se["tau"])
            else:
                cfg = None
            outs = list(pvs.run_sequence(
                frames, kind, mname, prof, T, cfg=cfg, seed=2026,
                lam_offline=lam_map[mname], uniform_grid_mask=gmask,
                uniform_family=se["uniform_family"],
            ))
            for t, o in enumerate(outs):
                ref = csv_index[(tag, mname, t)]
                _check(int(o.record.time_total > T + 1e-9) == 0, f"Live budget overshoot {tag}/{mname}/t={t}")
                _check(o.record.crashes == 0, f"Live crash {tag}/{mname}/t={t}")
                obs_diff = float(np.max(np.abs(o.recon[~o.record.mask] - frames[t][~o.record.mask])))
                _check(obs_diff == 0.0, f"Live measured-pixel change {tag}/{mname}/t={t}: {obs_diff}")
                m = compute_metrics(frames[t], o.recon, o.record.mask, o.unc)
                dp = abs(float(m["PSNR"]) - parse_float(ref["PSNR"]))
                dfp = abs(float(m["full_PSNR"]) - parse_float(ref["full_PSNR"]))
                dc = abs(float(m["coverage_90"]) - parse_float(ref["coverage_90"]))
                if dp > max_psnr_diff:
                    max_psnr_diff = dp
                if dc > max_cov_diff:
                    max_cov_diff = dc
                _check(dp <= 5e-3, f"Live PSNR mismatch {tag}/{mname}/t={t}: live={m['PSNR']:.6f} vs csv={ref['PSNR']}")
                _check(dfp <= 5e-3, f"Live full_PSNR mismatch {tag}/{mname}/t={t}: live={m['full_PSNR']:.6f} vs csv={ref['full_PSNR']}")
                _check(dc <= 5e-3, f"Live cov90 mismatch {tag}/{mname}/t={t}: live={m['coverage_90']:.6f} vs csv={ref['coverage_90']}")
                n_checked += 1

    dt = time.perf_counter() - t0
    return (
        f"LIVE CPU SPOT-CHECK OK: {n_checked} frame-runs (seq_2020_06_04 t=0..15 x 2 profiles x 5 methods, 3-stratum UQ parity, 0.0 measured-px diff) "
        f"in {dt:.2f}s | max|dPSNR|={max_psnr_diff:.2e} dB, max|dcov90|={max_cov_diff:.2e}."
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--live", action="store_true", help="Also run live CPU pvs.run_sequence spot-check on seq_2020_06_04 t=0..15")
    args = ap.parse_args(argv)
    try:
        n_hashed = verify_hashes()
        verify_compliance()
        loso_info = verify_loso_and_tierb()
        k3_info = verify_k3()
        routed_info = verify_routed_factorial()
        n_doc = verify_judge_facing_docs(loso_info, k3_info, routed_info)
        live_msg = run_live_spot_check() if args.live else ""
    except Exception as exc:
        print(f"REPLAY FAILED: {exc}", file=sys.stderr)
        return 1

    print(
        f"REPLAY OK: {n_hashed} SHA-256 pinned files verified; C1-C6 (7/7) & K10 passed; "
        f"LOSO={loso_info['loso_rows']} rows ({loso_info['checked_seq_cells']} seq cells), "
        f"routed+factorial={routed_info['n_prim']}+{routed_info['n_stale']} rows, "
        f"stale={loso_info['stale_rows']} rows, sweep={loso_info['sweep_rows']} rows, "
        f"tierB={loso_info['tierb_rows']} rows, K=3={k3_info['k3_rows']} rows "
        f"({'/'.join(k3_info['regimes'])} x {', '.join(k3_info['fillers'])}), "
        f"judge-doc assertions={n_doc} all matched within tol={TOL:.0e}."
    )
    if live_msg:
        print(live_msg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
