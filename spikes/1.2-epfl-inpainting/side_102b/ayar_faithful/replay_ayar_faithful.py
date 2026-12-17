#!/usr/bin/env python3
"""
replay_ayar_faithful.py - Pure-stdlib, -O-safe replay for the Ayar et al. (2025) Partial-CNN
team re-implementation rows on branch `pvs-hw-102-ayar-rows`.

Rebuilds every number in `side_102b/RESULTS_AYAR_FAITHFUL.md` strictly from raw committed files:
  - results/ayar_faithful_per_case_{paper,10recipe}.csv.gz  (row a & row b; 5,900 cases per filler/regime;
                                                            ported byte-identical from commit fb0f080)
  - results/ayar_faithful_paperlike_per_case_paper.csv.gz   (paper-like 30-35% row masks, 590 cases/filler;
                                                            ported byte-identical from commit fb0f080)
  - results/logs/*.jsonl                                    (per-fold training logs, overfit check)
  - ../../pvs_hw/results/k3_10recipes_per_case.csv.gz       (committed 5-filler K=3 CSV on pvs-hw-102, SHA-256 pinned)

Checks SHA-256 pins, exact case/mask/fold parity across all 5,900 cases, exact observed-pixel
invariance (|full_PSNR - (PSNR - 10*log10(missing_fraction))| < 1e-3 dB), and generates every
markdown block required verbatim in `side_102b/RESULTS_AYAR_FAITHFUL.md`.
Derived summary JSONs are optional; when present they must match their pinned SHA-256.
Exit 0 iff every check passes; exit 1 otherwise. `--emit` prints the generated blocks.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import random
import sys
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
SPIKE = HERE.parent.parent
AUG_DIR = SPIKE / "side_102_aug"
AUG_FLIPS_DIR = AUG_DIR / "aug_flips"
DOC = HERE.parent / "RESULTS_AYAR_FAITHFUL.md"
BASE_CSV = SPIKE / "pvs_hw" / "results" / "k3_10recipes_per_case.csv.gz"
BASE_CSV_SHA256 = "535f88759d7895979d9411d5825e5bc288faea912a9409ebbff313ffd5cf876d"  # a8f8bbb / cb5b308
SHA256SUMS_SHA256 = "2deb170c59e440aaa651686b9e4dedadcd53bf7834059035137d8cf8932452a8"  # fb0f080
AUG_SHA256SUMS_SHA256 = "27b8b2bf89eb3bfa2cf7057fcd1263d37ef7a5626cc399dce1f84ca5fed19d8a"  # cc7c5ac + 4970ba9
SPLIT = SPIKE / "drunet_fwsp_k3" / "k3_split_manifest.json"
SPLIT_SHA256 = "84d127c3614a97dc750887bfd98a08d37b79acc0af7464a8c7eb20464e980fb3"

# Derived training summaries written by train_ayar_faithful.py: optional (the replay reads only the
# per-fold .jsonl logs), but if present they must match the committed bytes from fb0f080.
DERIVED_SHA256 = {
    "logs/train_10recipe_summary.json": "e21c8e2b4cc327ad601a529877562e9edc115e8a7e9af6ec3b7f0b058a8b6b33",
    "logs/train_paper_summary.json": "d902e8b7055ad33f730cb06e58b36a781652bf94c169b068bbfb1fd839bba5d4",
}

NEW = ("ayar2025_pcnn_paper", "ayar2025_pcnn_10recipe")
A1_FILLER = "ayar2025_pcnn_paper_flips"
NEW_UNGATED = ("ayar2025_pcnn_paper", A1_FILLER, "ayar2025_pcnn_10recipe")
TAGS = {"paper": "ayar2025_pcnn_paper", "10recipe": "ayar2025_pcnn_10recipe"}
BASES = ("biharmonic", "linear", "kalman_rts", "drunet_ft", "pconv_k3")
WTL_BASES = ("biharmonic", "linear", "drunet_ft", "pconv_k3")
PAPERLIKE_BASES = ("biharmonic", "linear")
FILLER_DISPLAY = {
    "ayar2025_pcnn_paper": "`ayar2025_pcnn_paper` (row a, no flips)",
    A1_FILLER: "`ayar2025_pcnn_paper_flips` (author network, trained with the same random flips as our filler; development, K=3)",
    "ayar2025_pcnn_10recipe": "`ayar2025_pcnn_10recipe` (row b, no flips)",
}
PAPERLIKE_CFG = {
    "ayar2025_pcnn_paper": ("Zenodo 24306933 K=3; fresh 30-35% row masks (<=3 consec)/step", "Scratch (Glorot, seed 102)", "No flips; 192x288 crop on 200x300", "10449 / 12199 / 11937"),
    A1_FILLER: ("Zenodo 24306933 K=3; fresh 30-35% row masks (<=3 consec)/step", "Scratch (Glorot, seed 102, =A0 init)", "Random h/v flips (p=0.5); 192x288 crop on 200x300", "10449 / 12199 / 11937"),
    "ayar2025_pcnn_10recipe": ("Zenodo 24306933 K=3; 10 fixed scar.py masks/img", "Scratch (Glorot, seed 102)", "No flips; 192x288 crop on 200x300", "2714 / 2697 / 2617"),
    "biharmonic": ("Untrained starter", "n/a", "n/a", "0"),
    "linear": ("Untrained classical", "n/a", "n/a", "0"),
}
RECIPES = (
    "afm_scan", "undersampled_2x", "undersampled_4x", "aborted_scan", "detector_dust",
    "torn", "stem_mixed", "everything", "structured_lines", "pixel_dropouts",
)
ROW4 = ("afm_scan", "undersampled_2x", "undersampled_4x", "pixel_dropouts")


class ReplayError(Exception):
    pass


REQUIRED: list[str] = []


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise ReplayError(msg)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_gz(p: Path) -> list[dict]:
    with gzip.open(p, "rt", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def mean_finite(rows: list[dict], col: str) -> float:
    vals = [float(r[col]) for r in rows if math.isfinite(float(r[col]))]
    check(len(vals) > 0, f"no finite values in {col}")
    return sum(vals) / len(vals)


def verify_known_pixel_identity(rows: list[dict], label: str) -> None:
    """Assert full_PSNR = PSNR - 10*log10(missing_fraction) to < 1e-3 dB (proving 0 change on measured pixels)."""
    max_diff = 0.0
    for r in rows:
        p = float(r["PSNR"])
        fp = float(r["full_PSNR"])
        mf = float(r["missing_fraction"])
        if math.isfinite(p) and math.isfinite(fp) and mf > 0.0:
            diff = abs(fp - (p - 10.0 * math.log10(mf)))
            if diff > max_diff:
                max_diff = diff
        elif math.isinf(p):
            check(math.isinf(fp), f"{label}/{r['image']}: PSNR=inf but full_PSNR={fp}")
    check(max_diff < 1e-3, f"{label}: full_PSNR vs PSNR-10log10(mf) max diff {max_diff:.3e} >= 1e-3")


def cluster_boot(rows_a: list[dict], rows_b: list[dict], col: str, n_boot: int = 2000, seed: int = 202605):
    """Paired 18-sequence cluster bootstrap 95% CI for mean(A - B); rows paired by `image`."""
    b_by = {r["image"]: r for r in rows_b}
    check(len(b_by) == len(rows_a) and all(r["image"] in b_by for r in rows_a), "unpaired rows")
    sums: dict[str, float] = {}
    cnts: dict[str, int] = {}
    for r in rows_a:
        a, b = float(r[col]), float(b_by[r["image"]][col])
        if math.isfinite(a) and math.isfinite(b):
            sums[r["sequence"]] = sums.get(r["sequence"], 0.0) + (a - b)
            cnts[r["sequence"]] = cnts.get(r["sequence"], 0) + 1
    seqs = sorted(sums)
    check(len(seqs) == 18, f"expected 18 sequences, got {len(seqs)}")
    s = [sums[q] for q in seqs]
    c = [cnts[q] for q in seqs]
    point = sum(s) / sum(c)
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        sd = 0.0
        sc = 0
        for _ in range(18):
            i = rng.randrange(18)
            sd += s[i]
            sc += c[i]
        boots.append(sd / sc)
    boots.sort()

    def q(p):
        pos = p * (len(boots) - 1)
        lo, hi = int(math.floor(pos)), int(math.ceil(pos))
        return boots[lo] + (pos - lo) * (boots[hi] - boots[lo])

    return point, q(0.025), q(0.975)


def verdict(lo: float, hi: float) -> str:
    if lo > 0:
        return "win"
    if hi < 0:
        return "loss"
    return "tie"


def f3(x: float) -> str:
    return f"{x:.3f}"


def table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def primary_blocks(reg: str, rows_by: dict) -> dict[str, str]:
    blocks = {}
    new_list = NEW_UNGATED if reg == "ungated" else NEW
    fillers = new_list + BASES
    trs = []
    for f in fillers:
        rs = rows_by[f]
        check(len(rs) == 5900, f"{reg}/{f}: {len(rs)} rows, expected 5900")
        verify_known_pixel_identity(rs, f"{reg}/{f}")
        folds = [f3(mean_finite([r for r in rs if r["fold"] == str(k)], "PSNR")) for k in (0, 1, 2)]
        h0 = str(sum(int(r["hole_mask0_px"]) for r in rs)) if f in new_list else "n/a"
        trs.append([
            FILLER_DISPLAY.get(f, f"`{f}`"),
            f3(mean_finite(rs, "PSNR")),
            f3(mean_finite(rs, "nr0_PSNR")),
            f3(mean_finite(rs, "full_PSNR")),
            *folds,
            f"{mean_finite(rs, 'SSIM'):.4f}",
            f3(mean_finite([r for r in rs if r["recipe"] in ROW4], "PSNR")),
            f"{mean_finite(rs, 'coverage_90'):.3f}",
            h0,
        ])
    blocks[f"primary_{reg}"] = table(
        [
            "Filler", "Missing PSNR (dB)", "nr0 PSNR (dB)", "Whole-image PSNR (dB)",
            "Fold 0", "Fold 1", "Fold 2", "SSIM", "Row-4 PSNR", "cov90",
            "hole px with no network support",
        ],
        trs,
    )
    wr = []
    for f in new_list:
        comp_bases = WTL_BASES + (("ayar2025_pcnn_paper",) if f == A1_FILLER else ())
        for b in comp_bases:
            d, lo, hi = cluster_boot(rows_by[f], rows_by[b], "PSNR")
            fd = [
                mean_finite([r for r in rows_by[f] if r["fold"] == str(k)], "PSNR")
                - mean_finite([r for r in rows_by[b] if r["fold"] == str(k)], "PSNR")
                for k in (0, 1, 2)
            ]
            wr.append([
                f"`{f}`", f"`{b}`", f"{d:+.3f}", f"[{lo:+.3f}, {hi:+.3f}]",
                f"{sum(1 for x in fd if x > 0)}/3", verdict(lo, hi),
            ])
    blocks[f"wtl_{reg}"] = table(
        ["Row", "vs", "Delta PSNR (dB)", "95% CI (18-sequence bootstrap)", "Folds with Delta > 0", "Result"],
        wr,
    )
    pr = []
    for rc in RECIPES:
        pr.append(
            [f"`{rc}`"]
            + [f3(mean_finite([r for r in rows_by[f] if r["recipe"] == rc], "PSNR")) for f in new_list + BASES]
            + [str(sum(int(r["hole_mask0_px"]) for r in rows_by[f] if r["recipe"] == rc)) for f in new_list]
        )
    w4 = []
    for f in new_list:
        comp_bases = WTL_BASES + (("ayar2025_pcnn_paper",) if f == A1_FILLER else ())
        for b in comp_bases:
            ra = [r for r in rows_by[f] if r["recipe"] in ROW4]
            rb = [r for r in rows_by[b] if r["recipe"] in ROW4]
            d, lo, hi = cluster_boot(ra, rb, "PSNR")
            w4.append([f"`{f}`", f"`{b}`", f"{d:+.3f}", f"[{lo:+.3f}, {hi:+.3f}]", verdict(lo, hi)])
    if reg == "ungated":
        def rm(f, rc):
            return mean_finite([r for r in rows_by[f] if r["recipe"] == rc], "PSNR")

        lines = [
            f"- `{rc}`: row a {f3(rm('ayar2025_pcnn_paper', rc))} dB / A1 flips {f3(rm(A1_FILLER, rc))} dB "
            f"vs biharmonic {f3(rm('biharmonic', rc))} / linear {f3(rm('linear', rc))} / pconv_k3 {f3(rm('pconv_k3', rc))}"
            for rc in ("afm_scan", "undersampled_2x", "undersampled_4x", "pixel_dropouts")
        ]
        blocks["row_a_line_recipes"] = "\n".join(lines)
    blocks[f"wtl_row4_{reg}"] = table(
        ["Row", "vs", "Delta PSNR, 4 row recipes (dB)", "95% CI (18-sequence bootstrap)", "Result"],
        w4,
    )
    blocks[f"summary_{reg}"] = "\n".join(
        f"- {r[0]} vs {r[1]}: **{r[5]}**, {r[2]} dB (95 % interval {r[3]})" for r in wr
    )
    blocks[f"per_recipe_{reg}"] = table(
        ["Recipe"] + [f"`{f}`" for f in new_list + BASES] + [f"no-support px, `{f}`" for f in new_list],
        pr,
    )
    return blocks


def paperlike_blocks(rows: list[dict], a1_pl_rows: list[dict]) -> dict[str, str]:
    by: dict[str, list[dict]] = {}
    for r in rows:
        by.setdefault(r["filler"], []).append(r)
    a1_by: dict[str, list[dict]] = {}
    for r in a1_pl_rows:
        a1_by.setdefault(r["filler"], []).append(r)
    check(A1_FILLER in a1_by and len(a1_by[A1_FILLER]) == 590, f"paper-like {A1_FILLER}: missing or != 590 rows")
    # Verify A1 paperlike anchor parity and missing_fraction == coverage (within 1e-4) for all 1,770 rows
    old_bih = {r["image"]: r for r in by["biharmonic"]}
    for f_anc in ("biharmonic", "linear"):
        check(f_anc in a1_by and len(a1_by[f_anc]) == 590, f"A1 paper-like anchor {f_anc} count != 590")
        old_m = {r["image"]: r for r in by[f_anc]}
        for r in a1_by[f_anc]:
            o = old_m[r["image"]]
            check(
                abs(float(r["missing_fraction"]) - float(o["missing_fraction"])) <= 1e-4,
                f"A1 paper-like {f_anc}/{r['image']}: missing_fraction mismatch vs coverage",
            )
            for col in ("PSNR", "full_PSNR", "SSIM"):
                check(
                    f"{float(r[col]):.6g}" == f"{float(o[col]):.6g}",
                    f"A1 paper-like anchor {f_anc}/{r['image']}/{col} mismatch",
                )
    for r in a1_by[A1_FILLER]:
        mf = float(r["missing_fraction"])
        ref_mf = float(old_bih[r["image"]]["missing_fraction"])
        check(0.30 <= mf <= 0.35 and abs(mf - ref_mf) <= 1e-4, f"A1 paper-like {r['image']}: missing_fraction {mf} != coverage {ref_mf}")
    by[A1_FILLER] = a1_by[A1_FILLER]

    fl = NEW_UNGATED + PAPERLIKE_BASES
    for f in fl:
        check(f in by and len(by[f]) == 590, f"paper-like {f}: missing or != 590 rows")
        verify_known_pixel_identity(by[f], f"paperlike/{f}")
    trs = []
    for f in fl:
        mf = [float(r["missing_fraction"]) for r in by[f]]
        d_m, init_s, aug_s, steps_s = PAPERLIKE_CFG[f]
        trs.append([
            FILLER_DISPLAY.get(f, f"`{f}`"),
            f3(mean_finite(by[f], "full_PSNR")),
            f3(mean_finite(by[f], "PSNR")),
            f"{mean_finite(by[f], 'SSIM'):.4f}",
            f"{min(mf):.3f}-{max(mf):.3f}",
            str(sum(int(r["hole_mask0_px"]) for r in by[f])),
            d_m,
            init_s,
            aug_s,
            steps_s,
        ])
    out = {
        "paperlike": table(
            [
                "Filler", "Whole-image PSNR (dB)", "Missing-pixel PSNR (dB)", "Missing-pixel SSIM",
                "Masked share range", "Hole px with no network support",
                "Data & Masks", "Initialisation", "Augmentation", "Steps",
            ],
            trs,
        )
    }
    wr = []
    for f in NEW_UNGATED:
        comp_bases = PAPERLIKE_BASES + (("ayar2025_pcnn_paper",) if f == A1_FILLER else ())
        for b in comp_bases:
            d, lo, hi = cluster_boot(by[f], by[b], "full_PSNR")
            wr.append([f"`{f}`", f"`{b}`", f"{d:+.3f}", f"[{lo:+.3f}, {hi:+.3f}]", verdict(lo, hi)])
    out["summary_paperlike"] = "\n".join(
        f"- {r[0]} vs {r[1]}: **{r[4]}**, {r[2]} dB whole-image PSNR (95 % interval {r[3]})" for r in wr
    )
    out["paperlike_wtl"] = table(
        ["Row", "vs", "Delta whole-image PSNR (dB)", "95% CI (18-sequence bootstrap)", "Result"],
        wr,
    )
    a1_pl_full_s = f3(mean_finite(by[A1_FILLER], "full_PSNR"))
    a1_pl_miss_s = f3(mean_finite(by[A1_FILLER], "PSNR"))
    d_a1_a0, lo_a1_a0, hi_a1_a0 = cluster_boot(by[A1_FILLER], by["ayar2025_pcnn_paper"], "full_PSNR")
    REQUIRED.extend([
        f"equal-flip A1 (`{a1_pl_full_s} dB` whole-image / `{a1_pl_miss_s} dB` missing)",
        f"A1 vs no-flip row a is a {verdict(lo_a1_a0, hi_a1_a0)}** (`{d_a1_a0:+.3f} dB`, 95% CI `[{lo_a1_a0:+.3f}, {hi_a1_a0:+.3f}]`",
    ])
    return out


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def training_blocks(log_dir: Path, a1_log_dir: Path, required: list[str]) -> dict[str, str]:
    check(sha256_file(SPLIT) == SPLIT_SHA256, "split manifest SHA-256")
    split_test = {
        int(f["fold"]): set(f["test_sequences"])
        for f in json.loads(SPLIT.read_text(encoding="utf-8"))["folds"]
    }
    ov = read_jsonl(log_dir / "overfit_check.jsonl")
    fin = ov[-1]
    check(fin.get("mode") == "overfit" and fin["pass"] is True and fin["fall_ratio"] >= 10.0, "overfit check")
    out = {
        "overfit": table(
            ["Check", "Loss at step 1", "Loss at step 200", "Fall (x)", "Bar", "Result"],
            [[
                "overfit one batch (16 fold-0 train crops, fixed paper row masks)",
                f"{fin['loss_first']:.4f}",
                f"{fin['loss_last']:.4f}",
                f"{fin['fall_ratio']:.1f}",
                ">= 10x",
                "PASS",
            ]],
        )
    }
    tr = []
    conv = []
    verdict_lines = []
    a0_init_hashes: dict[int, str] = {}
    a0_steps: dict[int, int] = {}
    for mode in ("paper", "paper_flips", "10recipe"):
        for k in (0, 1, 2):
            if mode == "paper_flips":
                L = read_jsonl(a1_log_dir / f"train_paper_fold_{k}.jsonl")
            else:
                L = read_jsonl(log_dir / f"train_{mode}_fold_{k}.jsonl")
            head = L[0]
            exp_mode = "paper" if mode == "paper_flips" else mode
            check(head["fold"] == k and head["mode"] == exp_mode and head["test_images_seen"] == 0, f"{mode} {k} head")
            check(set(head["test_sequences"]) == split_test[k], f"{mode} fold {k}: test sequences differ from split")
            check(
                not (set(head["fit_sequences"]) | set(head["val_sequences"])) & split_test[k],
                f"{mode} fold {k}: test sequence in training",
            )
            check(not set(head["fit_sequences"]) & set(head["val_sequences"]), f"{mode} fold {k}: fit/val overlap")
            saved = next(x for x in L if "saved" in x)["final"]
            tl = [x["train_loss"] for x in L if x.get("train_loss") is not None]
            check(
                head["n_params"] == 3872769 and head["lr"] == 0.0005 and head["batch"] == 16,
                f"{mode} fold {k}: config constants differ from the config table",
            )
            if mode == "paper":
                a0_init_hashes[k] = head["init_hash"]
                a0_steps[k] = saved["steps_completed"]
                check(head["budget_s"] == 1500.0, f"{mode} fold {k}: budget")
                check(
                    saved["elapsed_s"] >= head["budget_s"] and saved["elapsed_s"] < head["budget_s"] + 60,
                    f"{mode} fold {k}: wall time {saved['elapsed_s']} not a hard stop at {head['budget_s']}",
                )
            elif mode == "paper_flips":
                check(head.get("aug") == "flips", f"paper_flips fold {k}: aug != flips")
                check(head["init_hash"] == a0_init_hashes[k], f"paper_flips fold {k}: init_hash != A0")
                check(saved["steps_completed"] == a0_steps[k], f"paper_flips fold {k}: steps != A0")
            else:
                check(head["budget_s"] == 300.0, f"{mode} fold {k}: budget")
                check(
                    saved["elapsed_s"] >= head["budget_s"] and saved["elapsed_s"] < head["budget_s"] + 60,
                    f"{mode} fold {k}: wall time {saved['elapsed_s']} not a hard stop at {head['budget_s']}",
                )
            tim = [x for x in L if "timing_steps" in x]
            ms30 = f"{tim[0]['ms_per_step']:.0f}" if tim else "n/a"
            ms_after = (
                1e3 * (saved["elapsed_s"] - tim[0]["timing_s"]) / (saved["steps_completed"] - 30)
            ) if tim else None
            tr.append([
                f"`{mode}`", str(k), str(head["n_fit_imgs"]), str(head["n_val_imgs"]),
                str(saved["steps_completed"]), f"{saved['epochs_completed']:.1f}", f"{saved['elapsed_s']:.0f}",
                f"{tl[0]:.4f}", f"{tl[-1]:.4f}", ms30, f"{ms_after:.0f}" if ms_after else "n/a",
            ])
            if mode in ("paper", "paper_flips"):
                c = next(x for x in L if "convergence" in x)["convergence"]
                vals = [x for x in L if "val_loss" in x]
                check(vals[-1]["val_loss"] == c["last_val_loss"], "convergence last val loss")
                v80 = next(x for x in vals if x["step"] == c["ref_step_80pct"])
                check(v80["val_loss"] == c["ref_val_loss"], "convergence 80% val loss")
                yn = {True: "yes", False: "no"}
                conv.append([
                    f"`{mode}` / {k}",
                    f"{c['ref_step_80pct']} / {vals[-1]['step']}",
                    f"{c['ref_val_loss']:.5f} → {c['last_val_loss']:.5f}",
                    f"{100 * c['rel_change_last20pct']:+.2f}%",
                    yn[c["c1_non_increasing_within_1pct"]],
                    yn[c["c1_plateau_abs_rel_change_lt_1pct"]],
                    f"{v80['val_PSNR']:.3f} → {c['val_PSNR_last']:.3f}",
                    f"{c['val_linear_PSNR']:.3f}",
                    yn[c["c2_val_PSNR_beats_linear"]],
                    f"{vals[-1]['val_hole_mask0_frac']:.4f}",
                ])
                crit = {
                    "validation loss non-increasing": c["c1_non_increasing_within_1pct"],
                    "plateau": c["c1_plateau_abs_rel_change_lt_1pct"],
                    "validation PSNR above linear": c["c2_val_PSNR_beats_linear"],
                    "every hole pixel reached": c["c3_hole_mask0_frac_zero"],
                }
                verdict_lines.append(
                    f"- `{mode}` Fold {k}: {sum(crit.values())} of 4 criteria met; not met: "
                    + (", ".join(n for n, v in crit.items() if not v) or "none")
                    + "."
                )
    out["convergence_verdict"] = "\n".join(verdict_lines)
    out["training"] = table(
        [
            "Mode", "Fold", "Fit imgs", "Val imgs", "Steps", "Epochs", "Wall s",
            "First logged train loss", "Last logged train loss",
            "ms/step, first 30 steps", "ms/step, after step 30",
        ],
        tr,
    )
    heads = {
        (m, k): read_jsonl(log_dir / f"train_{m}_fold_{k}.jsonl")[0]
        for m in ("paper", "10recipe")
        for k in (0, 1, 2)
    }
    required += [
        f"{heads[('paper', 0)]['n_params']:,} parameters",
        f"hard stop at {heads[('paper', 0)]['budget_s']:,.0f} s wall clock",
        f"hard stop at {heads[('10recipe', 0)]['budget_s']:,.0f} s wall clock",
        f"lr {heads[('paper', 0)]['lr']:.0e}".replace("e-0", "e-"),
        f"Batch | {heads[('paper', 0)]['batch']} ",
    ]
    out["convergence"] = table(
        [
            "Arm / Fold", "Step at 80% / last", "Val loss, 80% → last", "Change",
            "Non-increasing (change < +1%)", "Plateau (change within ±1%)",
            "Val PSNR, 80% → last (dB)", "Linear val PSNR (dB)", "Beats linear",
            "Hole share with no support",
        ],
        conv,
    )
    return out


def build_blocks() -> dict[str, str]:
    sums = RES / "SHA256SUMS"
    got = sha256_file(sums)
    check(got == SHA256SUMS_SHA256, f"SHA256SUMS hash {got} != pinned {SHA256SUMS_SHA256}")
    for line in sums.read_text(encoding="utf-8").splitlines():
        if line.strip():
            h, rel = line.split("  ", 1)
            check(sha256_file(RES / rel) == h, f"SHA-256 mismatch for {rel}")
    aug_sums = AUG_DIR / "SHA256SUMS"
    check(aug_sums.is_file(), f"Missing {aug_sums}")
    got_aug = sha256_file(aug_sums)
    check(got_aug == AUG_SHA256SUMS_SHA256, f"side_102_aug/SHA256SUMS hash {got_aug} != pinned {AUG_SHA256SUMS_SHA256}")
    for line in aug_sums.read_text(encoding="utf-8").splitlines():
        if line.strip():
            h, rel = line.split("  ", 1)
            check(sha256_file(AUG_DIR / rel) == h, f"SHA-256 mismatch for side_102_aug/{rel}")
    for rel, h in DERIVED_SHA256.items():
        if (RES / rel).is_file():
            check(sha256_file(RES / rel) == h, f"SHA-256 mismatch for {rel} (derived, optional)")
    check(sha256_file(BASE_CSV) == BASE_CSV_SHA256, "committed pvs_hw k3_10recipes_per_case.csv.gz SHA-256 mismatch")

    ev = "".join((RES / f"evaluate_stdout_ayar_faithful_{t}.txt").read_text(encoding="utf-8") for t in TAGS)
    blocks_ev = [b for b in ev.split("=== ") if b.strip()]
    for b in blocks_ev:
        n = 590 if b.startswith("paperlike_") else 5900
        check(f"Evaluated {n} image(s)" in b and ", skipped" not in b, f"evaluate block {b[:60]!r}")

    ev_a1 = (AUG_FLIPS_DIR / "evaluate_stdout_aug_flips.txt").read_text(encoding="utf-8")
    blocks_a1 = [b for b in ev_a1.split("=== ") if b.strip()]
    check(len(blocks_a1) == 5, f"expected 5 evaluate blocks in evaluate_stdout_aug_flips.txt, got {len(blocks_a1)}")
    for b in blocks_a1:
        n = 590 if b.startswith("paperlike_") else 5900
        check(f"Evaluated {n} image(s)" in b and ", skipped" not in b, f"A1 evaluate block {b[:60]!r}")

    new = []
    for t in TAGS:
        part = read_gz(RES / f"ayar_faithful_per_case_{t}.csv.gz")
        check({r["filler"] for r in part} == {TAGS[t]}, f"run {t} holds fillers {sorted({r['filler'] for r in part})}")
        new += part
    a1_10r = read_gz(AUG_FLIPS_DIR / "aug_flips_per_case_10recipe.csv.gz")
    check(len(a1_10r) == 5900, f"expected 5900 rows in A1 10-recipe CSV, got {len(a1_10r)}")
    check({r["filler"] for r in a1_10r} == {A1_FILLER}, f"unexpected fillers in A1 10-recipe CSV")
    check({r["regime"] for r in a1_10r} == {"ungated"}, f"unexpected regimes in A1 10-recipe CSV")
    for r in a1_10r:
        mf = float(r["missing_fraction"])
        cov = float(r["coverage"])
        check(abs(mf - cov) <= 1e-4, f"A1 10-recipe {r['image']}: missing_fraction {mf} != coverage {cov} (tol 1e-4)")
    new += a1_10r

    base = read_gz(BASE_CSV)
    regs = sorted({r["regime"] for r in new})
    check("ungated" in regs and "gated" in regs, f"missing regime in {regs}")
    check(len(blocks_ev) == 4 * len(regs) + 5, f"{len(blocks_ev)} evaluate blocks for regimes {regs}")

    out = {}
    for reg in ("ungated", "gated"):
        rows_by: dict[str, list[dict]] = {}
        for r in new:
            if r["regime"] == reg:
                rows_by.setdefault(r["filler"], []).append(r)
        for r in base:
            if r["regime"] == reg and r["filler"] in BASES:
                rows_by.setdefault(r["filler"], []).append(r)
        stems = {r["image"] for r in rows_by["biharmonic"]}
        bm = {r["image"]: r for r in rows_by["biharmonic"]}
        new_list = NEW_UNGATED if reg == "ungated" else NEW
        for f in new_list:
            check({r["image"] for r in rows_by[f]} == stems, f"{reg}/{f}: stems differ from pvs_hw K=3 CSV")
            for r in rows_by[f]:
                check(
                    abs(float(r["missing_fraction"]) - float(bm[r["image"]]["missing_fraction"])) < 1e-9
                    and r["fold"] == bm[r["image"]]["fold"],
                    f"{reg}/{f}/{r['image']}: case mismatch vs pvs_hw K=3 CSV",
                )
        out.update(primary_blocks(reg, rows_by))
    out.update(paperlike_blocks(
        read_gz(RES / "ayar_faithful_paperlike_per_case_paper.csv.gz"),
        read_gz(AUG_FLIPS_DIR / "aug_flips_paperlike_per_case.csv.gz"),
    ))
    out.update(training_blocks(RES / "logs", AUG_FLIPS_DIR / "logs", REQUIRED))
    anc = (RES / "logs" / "anchor_check.log").read_text(encoding="utf-8").splitlines()
    check(anc[-1] == "ANCHOR CHECK PASS", "anchor check log does not end in PASS")
    check(" pairs equal after .6g formatting" in anc[-2], "anchor check summary line")
    n_eq = sum(1 for x in anc if x.endswith("  equal"))
    check(anc[-2].startswith(f"{n_eq} of {n_eq} (case, filler)"), "anchor check counts")
    out["anchor"] = (
        f"- Anchor check (run on source branch `fb0f080`, log `ayar_faithful/results/logs/anchor_check.log`): {anc[-2]}."
    )
    return out


def verify_training_parity_code_and_doc(doc: str) -> int:
    """Assert config-table init/augmentation facts & numbers against primary training scripts and doc."""
    dru_lines = (SPIKE / "drunet_fwsp_k3" / "colab_drunet_fwsp_k3.py").read_text(encoding="utf-8").splitlines()
    pc_lines = (SPIKE / "fairness_k3_pconv" / "run_k3_pconv.py").read_text(encoding="utf-8").splitlines()
    pcc_lines = (SPIKE / "pvs_hw" / "train_pconv_k3_cuda.py").read_text(encoding="utf-8").splitlines()
    pcol_lines = (SPIKE / "train_pconv_colab.py").read_text(encoding="utf-8").splitlines()
    aym_lines = (HERE / "model_ayar_faithful.py").read_text(encoding="utf-8").splitlines()
    ayt_lines = (HERE / "train_ayar_faithful.py").read_text(encoding="utf-8").splitlines()

    # Verify primary source lines for every number cited in §6 Initialisation & Training augmentation rows
    check("drunet_gray.pth" in dru_lines[58] and "drunet_gray.pth" in dru_lines[230], "colab_drunet_fwsp_k3.py:59,231")
    check('default=128' in dru_lines[171] and 'default=6' in dru_lines[173], "colab_drunet_fwsp_k3.py:172,174")
    check("0.5" in dru_lines[412] and "flip(-1)" in dru_lines[413] and "0.5" in dru_lines[414] and "flip(-2)" in dru_lines[415], "colab_drunet_fwsp_k3.py:413-416")
    check("[160, 192]" in pc_lines[49] and "102" in pc_lines[48] and "fresh random init" in pc_lines[53], "run_k3_pconv.py:49,50,54")
    check("18" in pc_lines[172] and "9" in pc_lines[172] and "5" in pc_lines[172] and "augment=True" in pc_lines[185], "run_k3_pconv.py:173,186")
    check("[160, 192]" in pcc_lines[38] and "102" in pcc_lines[37] and "fresh random init" in pcc_lines[42] and "augment=True" in pcc_lines[109], "train_pconv_k3_cuda.py:38,39,43,110")
    check("random.random() < 0.5" in pcol_lines[209] and "random.random() < 0.5" in pcol_lines[215], "train_pconv_colab.py:210,216")
    check("xavier_uniform_" in aym_lines[57] and "zeros_" in aym_lines[59], "model_ayar_faithful.py:58,60")
    check("no augmentation" in ayt_lines[20] and "CROP_200x300 = (192, 288)" in ayt_lines[56], "train_ayar_faithful.py:21,57")
    check("0.30" in ayt_lines[69] and "0.35" in ayt_lines[69] and "max_run: int = 3" in ayt_lines[70], "train_ayar_faithful.py:70-71")
    check("paper_row_mask(h, w, rng)" in ayt_lines[181] and "no flips" in ayt_lines[198] and "default=102" in ayt_lines[501], "train_ayar_faithful.py:182,199,502")

    # Assert exact §6 Initialisation, Training augmentation, Source column & disclosed limit in doc
    parity_tokens = [
        "Source (`file:line`)",
        "| Initialisation | **From scratch** (`xavier_uniform_` / Glorot-uniform kernels, zero bias `[assumed]`, seed 102; same init hash 3/3 folds) | **From scratch** (`xavier_uniform_` / Glorot-uniform kernels, zero bias `[assumed]`, seed 102; identical init hash to row a across 3/3 folds) | **From scratch** (`xavier_uniform_` / Glorot-uniform kernels, zero bias `[assumed]`, seed 102; same init hash 3/3 folds) | **From scratch** (PyTorch default random init, seed 102, identical init hash 3/3 folds) | **Pretrained `drunet_gray.pth`** (`deepinv/drunet`, DPIR natural-image weights; init hash asserted equal per fold) | n/a (untrained) | `model_ayar_faithful.py:56-60`; `train_ayar_faithful.py:208-217,475`; `side_102_aug/aug_flips/logs/train_paper_fold_{0,1,2}.jsonl`; `run_k3_pconv.py:54,189-190`; `train_pconv_k3_cuda.py:43,113-114`; `colab_drunet_fwsp_k3.py:59,231-235,250-255,514` |",
        "| Training augmentation | **No flips** (paper states no augmentation); full frame if H,W ÷ 8, random `192x288` crop only for `200x300` frames; **fresh paper row mask redrawn per sample per step** (30–35% rows, ≤3 consecutive) | **Random h-flip (`p=0.5`) + v-flip (`p=0.5`) per sample** (same flips as our filler); full frame if H,W ÷ 8, random `192x288` crop only for `200x300` frames; **fresh paper row mask redrawn per sample per step** (30–35% rows, ≤3 consecutive) | **No flips** (paper states no augmentation); full frame if H,W ÷ 8, random `192x288` crop only for `200x300` frames; **10 fixed official-recipe masks/img** (no per-step mask redraw) | **Random h-flip (`p=0.5`) + v-flip (`p=0.5`)** per sample; random `160x192` crop (reflect-padded if smaller); **5/9/18 fixed precomputed masks/img** from 9 row/band/run recipes (no redraw) | **Random h-flip (`p=0.5`) + v-flip (`p=0.5`)** per batch; random `128x128` crop; **6 fixed precomputed row-skipping masks/img** (no redraw) | n/a (untrained) | `train_ayar_faithful.py:21,57,70-92,123-132,172-178,186,194-200`; `side_102_aug/aug_flips/logs/train_paper_fold_{0,1,2}.jsonl` (`cc7c5ac`); `train_pconv_colab.py:110-120,185-221`; `run_k3_pconv.py:50,173-186`; `train_pconv_k3_cuda.py:39,99-110`; `colab_drunet_fwsp_k3.py:136-137,172,174,212,411-416` |",
        "author network, trained with the same random flips as our filler; development, K=3",
        "our `drunet_ft` uses pretrained `drunet_gray.pth` weights and `p=0.5` horizontal/vertical flips + `128x128` random crops (`pconv_k3` trains from scratch with `p=0.5` horizontal/vertical flips + `160x192` random crops); `ayar2025_pcnn_paper_flips` (A1, `cc7c5ac`) matches those random h/v flips (`p=0.5`) at equal optimizer steps (`10,449 / 12,199 / 11,937`) while keeping the no-augmentation author rows (`ayar2025_pcnn_paper`, `ayar2025_pcnn_10recipe`; random `192x288` crop only for `200x300` frames; see §6 with `file:line` sources).",
        "**Disclosed training-footing limit:** our `drunet_ft` uses pretrained `drunet_gray.pth` weights and `p=0.5` horizontal/vertical flips with `128x128` random crops (`pconv_k3` is from scratch with `p=0.5` flips and `160x192` random crops); `ayar2025_pcnn_paper_flips` (A1, `cc7c5ac`) adds the same random h/v flips (`p=0.5`) to the author network from scratch at equal steps (`10,449 / 12,199 / 11,937`), while the no-augmentation author rows (`ayar2025_pcnn_paper`, `ayar2025_pcnn_10recipe`) follow the paper recipe (no flips; random `192x288` crop only for `200x300` frames).",
    ]
    for tok in parity_tokens:
        check(tok in doc, f"training-parity config string {tok[:80]!r} not found in {DOC.name}")
    return len(parity_tokens)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emit", action="store_true", help="print the generated tables")
    ap.add_argument("--doc", default=str(DOC))
    a = ap.parse_args(argv)
    try:
        blocks = build_blocks()
        if a.emit:
            for k, v in blocks.items():
                print(f"<!-- replay:{k} -->\n{v}\n")
            print("REQUIRED " + json.dumps(REQUIRED))
            return 0
        doc = Path(a.doc).read_text(encoding="utf-8")
        check(
            doc.startswith("# ") and not any("DUAL-GATED" in x for x in doc.splitlines()[:5]),
            "draft banner still present in the first 5 lines (removed at ship freeze)",
        )
        for k, v in blocks.items():
            check(
                f"<!-- replay:{k} -->\n{v}\n" in doc,
                f"doc table '{k}' differs from the raw-data rebuild",
            )
            print(f"OK {k}")
        for r in REQUIRED:
            check(r in doc, f"config-table string {r!r} (rebuilt from logs) not found in the doc")
            print(f"OK config string {r!r}")
        n_par = verify_training_parity_code_and_doc(doc)
        print(f"OK training-parity code+doc assertions ({n_par} strings verified against primary scripts)")
        print(f"REPLAY PASS: {len(blocks)} tables rebuilt from raw files match the doc (0 measured-pixel distortion verified)")
        return 0
    except (ReplayError, OSError, KeyError, ValueError, StopIteration) as e:
        print(f"REPLAY FAIL: {type(e).__name__}: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
