#!/usr/bin/env python3
"""Pure-stdlib replay of the K=3 equal-footing PConv-UNet-Unc control (fairness audit fix #6, Challenge 1.2).

Run: env -i /usr/bin/python3 replay_fairness_k3_pconv.py        (no numpy, no network; Python >= 3.8)

1. Checks the SHA-256 of SHA256SUMS itself (pinned below) and of every file it lists, including the committed
   inputs read from ../drunet_fwsp_k3 and ../k3_drunet_uq and the replay modules imported from there.
2. Case set: 590 images x 5 recipes for the PConv point rows and for both PConv uncertainty rows; fold and
   sequence equal to k3_split_manifest.json; no sequence in two folds; every fold's training sequences
   (from its training log) are disjoint from its test sequences; identical fresh-init state hash in all folds;
   PSNR == 10*log10(range^2/MSE) per case.
3. Parity anchors: the aggregate code below reproduces the committed k3_results.json (drunet_ft, stage1) and
   k3_drunet_uq_results.json (dru_mix, dru_het) within 1e-12; the Stage-1 parity and the NaN-poisoning record
   in the results JSON must be within limits (|dPSNR| <= 1e-9 dB; 30 cases, max diff 0.0, finite).
4. Recomputes every aggregate and every 5,000-resample cluster-bootstrap CI and compares with
   k3_pconv_results.json (relative tolerance 1e-9).
Exit 0 when everything matches, exit 1 on any hash, case or number mismatch.
"""
from __future__ import annotations

import csv
import gzip
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
K3 = HERE.parent / "drunet_fwsp_k3"
DUQ = HERE.parent / "k3_drunet_uq"
for _p in (str(K3), str(DUQ)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.dont_write_bytecode = True
import replay_k3 as RK  # noqa: E402  (stdlib only; SHA-256 pinned through SHA256SUMS)
import replay_k3_drunet_uq as RD  # noqa: E402  (stdlib only; SHA-256 pinned through SHA256SUMS)

SHA256SUMS_SHA256 = "9955e957e06fa5723b1b36ca36b8c5e84ac257a85c34067fa23a412a2ff6a5ed"  # re-pinned after k3_drunet_uq/RESULTS.md development wording fix (behavior & numbers identical)
PC_METHOD = "pconv_k3"
PC_VARIANTS = ["pc_sig", "pc_het"]
DRU_REF = ["dru_mix", "dru_het"]
BASE_REF = ["kalman", "bih_het"]
UQ_ALL = PC_VARIANTS + DRU_REF + BASE_REF
POINT_ALL = [PC_METHOD, "drunet_ft", "stage1"]
POINT_PAIRS = [(PC_METHOD, "drunet_ft"), (PC_METHOD, "stage1")]
POINT_METRICS = (("psnr_missing", True), ("ssim_missing", True), ("spectrum_error", False))
UQ_PAIRS = [("pc_sig", "dru_mix"), ("pc_het", "dru_het"), ("pc_sig", "dru_het"), ("pc_het", "dru_mix"),
            ("pc_sig", "kalman"), ("pc_sig", "bih_het"), ("pc_het", "kalman"), ("pc_het", "bih_het")]
UQ_METRICS = (("crps", False), ("calerr", False), ("u_r", True), ("width90", False))
POINT_CSV = "k3_pconv_per_case_metrics.csv"
UQ_CSV = "k3_pconv_uq_per_case.csv.gz"
RES_JSON = "k3_pconv_results.json"
STAGE1_PARITY_TOL_DB = 1e-9
ANCHOR_TOL = 1e-12
REL_TOL = 1e-9


# ------------------------------------------------------------------ summaries (same definitions as the committed tables)
def point_summary(rs: list) -> dict:
    """Identical to replay_k3.aggregate's per-method summary (k3_results.json definitions)."""
    p = [r["psnr_missing"] for r in rs]
    nm = [r["mse_missing"] / r["data_range"] ** 2 for r in rs]
    return {
        "n_cases": len(rs),
        "psnr_missing_mean": RK.mean(p),
        "psnr_missing_median": RK.median(p),
        "psnr_of_mean_mse_missing": 10 * math.log10(1.0 / RK.mean(nm)),
        "psnr_full_mean": RK.mean(r["psnr_full"] for r in rs),
        "ssim_missing_mean": RK.mean(r["ssim_missing"] for r in rs),
        "ssim_full_mean": RK.mean(r["ssim_full"] for r in rs),
        "spectrum_error_mean": RK.mean(r["spectrum_error"] for r in rs),
    }


def uq_summary(rs: list) -> dict:
    """replay_k3_drunet_uq.uq_summary plus the median PSNR."""
    s = RD.uq_summary(rs)
    s["psnr_missing_median"] = RK.median([r["psnr_missing"] for r in rs])
    return s


def load_uq_gz(path: Path) -> list:
    return RD.load_uq_rows(path)


def _sorted_by(rows: list, key: str, names: list) -> dict:
    by = {n: sorted([r for r in rows if r[key] == n], key=lambda r: (r["gidx"], r["recipe"])) for n in names}
    keys = [(r["gidx"], r["recipe"]) for r in by[names[0]]]
    for n in names:
        assert [(r["gidx"], r["recipe"]) for r in by[n]] == keys, f"case set differs for {n}"
    return by


def aggregate(pc_point: list, committed_point: list, pc_uq: list, dru_uq: list, base_uq: list) -> dict:
    pt = _sorted_by(pc_point + [r for r in committed_point if r["method"] in ("drunet_ft", "stage1")], "method",
                    POINT_ALL)
    uq = _sorted_by(pc_uq + [r for r in dru_uq if r["variant"] in DRU_REF] +
                    [r for r in base_uq if r["variant"] in BASE_REF], "variant", UQ_ALL)
    out = {"point": {"pooled": {m: point_summary(pt[m]) for m in POINT_ALL}, "per_fold": {}, "per_recipe": {},
                     "pairs": {}},
           "uq": {"pooled": {v: uq_summary(uq[v]) for v in UQ_ALL}, "per_fold": {}, "per_recipe": {}, "pairs": {}}}
    for k in sorted({r["fold"] for r in pt[PC_METHOD]}):
        out["point"]["per_fold"][str(k)] = {m: point_summary([r for r in pt[m] if r["fold"] == k]) for m in POINT_ALL}
        out["uq"]["per_fold"][str(k)] = {v: uq_summary([r for r in uq[v] if r["fold"] == k]) for v in UQ_ALL}
    for rc in RK.RECIPES:
        out["point"]["per_recipe"][rc] = {m: point_summary([r for r in pt[m] if r["recipe"] == rc]) for m in POINT_ALL}
        out["uq"]["per_recipe"][rc] = {v: uq_summary([r for r in uq[v] if r["recipe"] == rc]) for v in UQ_ALL}
    img = [r["gidx"] for r in pt[PC_METHOD]]
    seq = [r["sequence"] for r in pt[PC_METHOD]]
    assert [(r["gidx"], r["recipe"]) for r in uq["pc_sig"]] == [(r["gidx"], r["recipe"]) for r in pt[PC_METHOD]]
    for a, b in POINT_PAIRS:
        out["point"]["pairs"][f"{a}_vs_{b}"] = {m: RK.paired(pt[a], pt[b], m, hib, img, seq) for m, hib in POINT_METRICS}
    for a, b in UQ_PAIRS:
        out["uq"]["pairs"][f"{a}_vs_{b}"] = {m: RK.paired(uq[a], uq[b], m, hib, img, seq) for m, hib in UQ_METRICS}
    return out


def anchors(committed_point: list, dru_uq: list) -> dict:
    """Max |difference| between this file's summaries of committed rows and the committed JSON aggregates."""
    k3 = json.loads((K3 / "k3_results.json").read_text())["aggregates"]["pooled"]
    duq = json.loads((DUQ / "k3_drunet_uq_results.json").read_text())["aggregates"]["pooled"]
    out = {}
    for m in ("drunet_ft", "stage1"):
        s = point_summary(sorted([r for r in committed_point if r["method"] == m], key=lambda r: (r["gidx"], r["recipe"])))
        out[f"k3_results.json:{m}"] = max(abs(s[k] - k3[m][k]) for k in k3[m])
    for v in DRU_REF:
        s = RD.uq_summary(sorted([r for r in dru_uq if r["variant"] == v], key=lambda r: (r["gidx"], r["recipe"])))
        out[f"k3_drunet_uq_results.json:{v}"] = max(abs(s[k] - duq[v][k]) for k in duq[v])
    return out


def load_point(path: Path) -> list:
    return RK.load_rows(path)


# ------------------------------------------------------------------ replay
def replay() -> int:
    fails = []
    sums = HERE / "SHA256SUMS"
    if RK.sha256(sums) != SHA256SUMS_SHA256:
        print("FAIL: SHA256SUMS itself was modified")
        return 1
    listed = set()
    for line in sums.read_text().splitlines():
        h, name = line.split("  ", 1)
        listed.add(name)
        if RK.sha256(HERE / name) != h:
            fails.append(f"hash mismatch: {name}")
    required = {POINT_CSV, UQ_CSV, RES_JSON, "PREREGISTRATION.md", "RESULTS.md", "run_k3_pconv.py",
                "logs/train_fold_0.json", "logs/train_fold_1.json", "logs/train_fold_2.json",
                "../drunet_fwsp_k3/replay_k3.py", "../drunet_fwsp_k3/k3_split_manifest.json",
                "../drunet_fwsp_k3/k3_per_case_metrics.csv", "../drunet_fwsp_k3/k3_uq_per_case.csv",
                "../drunet_fwsp_k3/k3_results.json", "../k3_drunet_uq/replay_k3_drunet_uq.py",
                "../k3_drunet_uq/k3_drunet_uq_per_case.csv.gz", "../k3_drunet_uq/k3_drunet_uq_results.json"}
    if required - listed:
        fails.append(f"SHA256SUMS does not list: {sorted(required - listed)}")
    if fails:
        print("\n".join("FAIL: " + f for f in fails))
        return 1
    print("hashes: SHA256SUMS and every file it lists match")
    if any(HERE.rglob("*.pt")):
        fails.append("a .pt weight file is present in this folder")

    man = json.loads((K3 / "k3_split_manifest.json").read_text())
    fold_of = {x["gidx"]: x["fold"] for x in man["items"]}
    seq_of = {x["gidx"]: x["sequence"] for x in man["items"]}
    seq_folds = {}
    for g, k in fold_of.items():
        seq_folds.setdefault(seq_of[g], set()).add(k)
    if len(seq_folds) != 18 or any(len(v) != 1 for v in seq_folds.values()):
        fails.append("manifest is not 18 sequences each in exactly one fold")

    pc_point = load_point(HERE / POINT_CSV)
    pc_uq = load_uq_gz(HERE / UQ_CSV)
    committed = load_point(K3 / "k3_per_case_metrics.csv")
    dru_uq = load_uq_gz(DUQ / "k3_drunet_uq_per_case.csv.gz")
    base_uq = RK.load_uq_rows(K3 / "k3_uq_per_case.csv")
    want = {(g, rc) for g in fold_of for rc in RK.RECIPES}
    if len(pc_point) != 2950 or {(r["gidx"], r["recipe"]) for r in pc_point} != want or \
            any(r["method"] != PC_METHOD for r in pc_point):
        fails.append("PConv point rows are not 590 images x 5 recipes")
    for v in PC_VARIANTS:
        got = [(r["gidx"], r["recipe"]) for r in pc_uq if r["variant"] == v]
        if len(got) != 2950 or set(got) != want:
            fails.append(f"PConv uncertainty rows {v} are not 590 images x 5 recipes")
    for r in pc_point + pc_uq:
        if r["fold"] != fold_of[r["gidx"]] or r["sequence"] != seq_of[r["gidx"]]:
            fails.append(f"fold/sequence of gidx {r['gidx']} differs from the manifest")
            break
    worst_psnr = max(abs(r["psnr_missing"] - 10 * math.log10(r["data_range"] ** 2 / r["mse_missing"])) for r in pc_point)
    if worst_psnr > 1e-9:
        fails.append(f"PSNR != 10 log10(range^2/MSE) (max diff {worst_psnr})")
    uq_point = {(r["gidx"], r["recipe"]): r for r in pc_uq if r["variant"] == "pc_sig"}
    if any(abs(r["psnr_missing"] - uq_point[(r["gidx"], r["recipe"])]["psnr_missing"]) > 0 for r in pc_point):
        fails.append("point CSV and uncertainty CSV disagree on PConv PSNR")
    print(f"case set: {len(pc_point)} point rows, {len(pc_uq)} uncertainty rows; folds and sequences match the manifest")

    res = json.loads((HERE / RES_JSON).read_text())
    hdr = res["header"]
    init_hashes = set()
    for k in range(3):
        tl = json.loads((HERE / "logs" / f"train_fold_{k}.json").read_text())
        tr_seq, te_seq = set(tl["train_sequences"]), {s for s, ks in seq_folds.items() if k in ks}
        if tr_seq & te_seq or tl["fold"] != k or tl["selection"] != "none (last checkpoint)":
            fails.append(f"fold {k}: training log shows overlap with test sequences or a selection step")
        if set(tl["train_gidx"]) != {g for g, kk in fold_of.items() if kk != k}:
            fails.append(f"fold {k}: training images are not exactly the other two folds")
        if tl["weights_sha256"] != hdr["fold_weights_sha256"][str(k)]:
            fails.append(f"fold {k}: weight hash in training log differs from results header")
        init_hashes.add(tl["init_state_hash"])
    if len(init_hashes) != 1:
        fails.append("fresh-init state hash differs between folds")
    if hdr["stage1_parity_max_abs_dpsnr_db"] > STAGE1_PARITY_TOL_DB:
        fails.append("Stage-1 parity outside 1e-9 dB")
    nt = hdr["nan_poisoning"]
    if not (nt["cases"] == 30 and nt["max_abs_diff"] == 0.0 and nt["all_outputs_finite"]):
        fails.append("NaN-poisoning record is not 30 cases with max diff 0 and finite outputs")
    anc = anchors(committed, dru_uq)
    for name, d in anc.items():
        if d > ANCHOR_TOL:
            fails.append(f"aggregate definition anchor {name} differs by {d}")
    fails += RD.close(anc, hdr["definition_anchors_max_abs_diff"], "anchors")
    print(f"parity anchors: Stage-1 max |dPSNR| {hdr['stage1_parity_max_abs_dpsnr_db']:.1e} dB; "
          f"committed aggregates reproduced, max diff {max(anc.values()):.1e}; NaN test {nt['cases']} cases, max diff {nt['max_abs_diff']}")

    fails += RD.close(aggregate(pc_point, committed, pc_uq, dru_uq, base_uq), res["aggregates"], "aggregates")
    print("aggregates and sequence/image cluster-bootstrap CIs recomputed")
    if fails:
        print("\n".join("FAIL: " + f for f in fails[:40]))
        return 1
    print("REPLAY OK: every hash, case and number matches")
    return 0


if __name__ == "__main__":
    sys.exit(replay())
