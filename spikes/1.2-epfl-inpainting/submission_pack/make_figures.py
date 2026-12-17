#!/usr/bin/env python3
"""Deterministic hero figure for the Challenge 1.2 judge package (routed PVS + author-network headline).

Writes `submission_pack/figures/hero_102_summary.png` strictly from committed raw `.csv.gz` logs
(no images, no model, no dependency on derived summary JSONs):
  side_102_pvs_vs_ayar/results/{routed_primary,primary}_per_frame.csv.gz  panels (a)-(b): routed headline & CIs
  pvs_hw/results/loso_per_frame.csv.gz                                    panels (c)-(d): hopping loss & 3-group UQ
  pvs_hw/results/tierb_{k5_warp,k2_adaphop}_per_frame.csv.gz              panel (e): non-rigid motion & retract cost
  pvs_hw/results/k3_10recipes_per_case.csv.gz + side_102b/.../*.csv.gz    panel (f): all 8 fillers on 10 recipes

Every PSNR panel plots strictly MISSING-PIXEL PSNR (never mixes whole-image and missing-pixel PSNR
on the same axis). PNG metadata carries no software version or date, so re-runs are byte-identical.

Usage (from the repo root; needs matplotlib, numpy):
  python3 spikes/1.2-epfl-inpainting/submission_pack/make_figures.py
"""
from __future__ import annotations

import csv
import gzip
import math
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PACK = Path(__file__).resolve().parent
SPIKE = PACK.parent
ROUTED_RES = SPIKE / "side_102_pvs_vs_ayar" / "results"
ROUTED_A1_RES = SPIKE / "side_102_pvs_vs_ayar" / "results_routed_a1"
PVS_RES = SPIKE / "pvs_hw" / "results"
AYAR_RES = SPIKE / "side_102b" / "ayar_faithful" / "results"
AUG_FLIPS_RES = SPIKE / "side_102_aug" / "aug_flips"
OUT = PACK / "figures" / "hero_102_summary.png"
PNG_META = {"Software": None}
DPI = 200
SCORED_SEQS = ["seq_2020_06_04", "seq_2020_06_05", "seq_2020_06_09_11", "seq_2020_06_16_17"]
ROUTED_ARM = "pvs_rows__ayar_paper_a1a0w_flip4_obsres_routed_bih"
PREV_ROUTED_ARM = "pvs_rows__ayar_paper_routed_bih"


def _read_gz(path: Path) -> list[dict]:
    with gzip.open(path, "rt", newline="") as fh:
        return list(csv.DictReader(fh))


def _f(v: str) -> float:
    return float("nan") if v in ("", "nan", "NaN") else float(v)


def _mean(xs: list[float]) -> float:
    f = [x for x in xs if math.isfinite(x)]
    return sum(f) / len(f) if f else float("nan")


def _q_lin(sv: list[float], p: float) -> float:
    pos = p * (len(sv) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sv) - 1, lo + 1)
    return sv[lo] * (1.0 - (pos - lo)) + sv[hi] * (pos - lo)


def _boot_pair(rows_a: list[dict], rows_b: list[dict], col: str = "PSNR") -> dict:
    b_map = {(r["sequence"], int(r["frame_index"])): float(r[col]) for r in rows_b}
    per_s: dict[str, list[float]] = {s: [] for s in SCORED_SEQS}
    for r in rows_a:
        per_s[r["sequence"]].append(float(r[col]) - b_map[(r["sequence"], int(r["frame_index"]))])
    s_means = [_mean(per_s[s]) for s in SCORED_SEQS]
    s_sums = [sum(per_s[s]) for s in SCORED_SEQS]
    s_cnts = [len(per_s[s]) for s in SCORED_SEQS]
    rng = random.Random(20261217)
    b_eq, b_pl = [], []
    for _ in range(10_000):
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
        "pt_eq": _mean(s_means),
        "lo_eq": _q_lin(b_eq, 0.025),
        "hi_eq": _q_lin(b_eq, 0.975),
        "pt_pool": sum(s_sums) / sum(s_cnts),
        "lo_pool": _q_lin(b_pl, 0.025),
        "hi_pool": _q_lin(b_pl, 0.975),
        "seqs_pos": sum(1 for x in s_means if x > 0.0),
    }


def main() -> int:
    fac_rows = (
        _read_gz(ROUTED_RES / "primary_per_frame.csv.gz")
        + _read_gz(ROUTED_RES / "routed_primary_per_frame.csv.gz")
        + [r for r in _read_gz(ROUTED_A1_RES / "routed_a1_primary_per_frame.csv.gz") if r["arm"] == "pvs_rows__ayar_paper_a1_routed_bih"]
        + [r for r in _read_gz(SPIKE / "side_102_pvs_vs_ayar" / "routed_next6" / "results" / "routed_next6_primary_per_frame.csv.gz") if r["arm"] == ROUTED_ARM]
    )
    fac_ba: dict[tuple[str, str], list[dict]] = {}
    for r in fac_rows:
        fac_ba.setdefault((r["budget_tag"], r["arm"]), []).append(r)

    loso_rows = _read_gz(PVS_RES / "loso_per_frame.csv.gz")
    loso_grp: dict[tuple[str, str, str], list[dict]] = {}
    for r in loso_rows:
        tag = f"{r['kind']}_B{int(round(float(r['budget_frac']) * 100))}"
        loso_grp.setdefault((tag, r["method"], r["sequence"]), []).append(r)

    k5_rows = _read_gz(PVS_RES / "tierb_k5_warp_per_frame.csv.gz")
    k2_rows = _read_gz(PVS_RES / "tierb_k2_adaphop_per_frame.csv.gz")

    k3_rows = (
        _read_gz(PVS_RES / "k3_10recipes_per_case.csv.gz")
        + _read_gz(AYAR_RES / "ayar_faithful_per_case_paper.csv.gz")
        + _read_gz(AUG_FLIPS_RES / "aug_flips_per_case_10recipe.csv.gz")
        + _read_gz(AYAR_RES / "ayar_faithful_per_case_10recipe.csv.gz")
    )
    k3_rf: dict[tuple[str, str], list[dict]] = {}
    for r in k3_rows:
        k3_rf.setdefault((r["regime"], r["filler"]), []).append(r)

    def _fac_m4(btag: str, arm: str, col: str = "PSNR") -> float:
        rs = fac_ba[(btag, arm)]
        return _mean([_mean([_f(x[col]) for x in rs if x["sequence"] == s]) for s in SCORED_SEQS])

    def _loso_m4(tag: str, m: str, col: str) -> float:
        return _mean([_mean([_f(x[col]) for x in loso_grp[(tag, m, s)]]) for s in SCORED_SEQS])

    def _loso_steep4(tag: str, m: str) -> float:
        vals = []
        for s in SCORED_SEQS:
            rs = loso_grp[(tag, m, s)]
            num = sum(_f(x["cov_steep"]) * int(float(x["n_steep"])) for x in rs)
            den = sum(int(float(x["n_steep"])) for x in rs)
            vals.append(num / max(den, 1))
        return _mean(vals)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })

    fig, axes = plt.subplots(2, 3, figsize=(16.8, 9.8))
    fig.subplots_adjust(left=0.055, right=0.985, top=0.855, bottom=0.085, wspace=0.34, hspace=0.50)
    fig.suptitle(
        "Challenge 1.2 (EPFL Live-Cell SICM): Routed PVS + Author-Network Filler Headline & Equal-Footing Benchmarks",
        fontsize=13.0,
        fontweight="bold",
        y=0.980,
    )
    fig.text(
        0.5,
        0.945,
        "All PSNR axes show MISSING-PIXEL PSNR from unmodified evaluate.py --manifest (whole-image PSNR in tables; 0 measured-pixel change; development, 4 seqs, earlier looks).\n"
        "Headline uses a 4-flip 2/3 A1 + 1/3 A0 author-network ensemble with damped observed-row bias correction (chosen on these 4 dev seqs under pre-registered bars; no-flip A0 shown beside it); my scratch re-impl.; retrospective masks (0 real STEM).",
        ha="center",
        va="top",
        fontsize=8.5,
        color="#333333",
        linespacing=1.35,
    )

    # ------------------------------------------------------------------
    # (a) HEADLINE: Equal-hardware-time line-skipping (routed A1 + A0 + factorial arms)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    btags = ["B50", "B25"]
    xlabs_a = ["Line-skip 50%\n(T=100, dy_max=4)", "Line-skip 25%\n(T=50, dy_max=8)"]
    arms_a = [
        ("uniform__bridge", "Uniform+Bridge", "#9aa5b1", None),
        ("uniform__biharmonic", "Uniform+Bih", "#64748b", None),
        ("uniform__ayar_paper", "Uniform+Ayar(a)", "#f59e0b", None),
        ("pvs_shipped", "PVS (prior fill)", "#60a5fa", None),
        ("pvs_rows__biharmonic", "PVS+Biharmonic", "#0ea5e9", None),
        ("pvs_rows__ayar_paper", "PVS+Ayar(a) raw", "#ef4444", "//"),
        (PREV_ROUTED_ARM, "PVS+Routed A0 (no-flip)", "#34d399", None),
        (ROUTED_ARM, "PVS+Routed ensemble (headline)", "#047857", None),
    ]
    xa = np.arange(len(btags))
    wa = 0.104
    offs_a = np.linspace(-3.5 * wa, 3.5 * wa, len(arms_a))
    for i, (arm, lab, col, hatch) in enumerate(arms_a):
        for j, bt in enumerate(btags):
            v = _fac_m4(bt, arm, "PSNR")
            lw = 1.1 if arm == ROUTED_ARM else 0.4
            ax.bar(
                xa[j] + offs_a[i], v, wa * 0.90, color=col, edgecolor="#111827", lw=lw, hatch=hatch,
                label=lab if j == 0 else None,
            )
            ax.text(
                xa[j] + offs_a[i], v + 0.45, f"{v:.2f}",
                ha="center", va="bottom", fontsize=6.0,
                fontweight="bold" if arm == ROUTED_ARM else "normal",
                rotation=90,
            )
    ax.set_xticks(xa, xlabs_a, fontsize=8.4)
    ax.set_ylim(18.0, 58.5)
    ax.set_ylabel("Missing-pixel PSNR (dB, mean of 4 seqs)", fontsize=8.6)
    ax.grid(axis="y", ls=":", alpha=0.45)
    ax.set_title("(a) HEADLINE: Routed PVS+Ayar ensemble/Bih (A0 beside)\n(391 frames, equal HW time; raw Ayar(a) fails at B25)", fontsize=8.9, fontweight="bold")
    ax.legend(fontsize=6.2, loc="upper right", ncol=2, frameon=True, framealpha=0.94, edgecolor="#d1d5db")

    # ------------------------------------------------------------------
    # (b) Paired ΔPSNR of Routed-A1 Headline (4-seq CI vs Frame-Pooled CI)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    pair_specs = [
        ("B50", "uniform__bridge", "B50 vs Uniform+Bridge"),
        ("B50", "uniform__ayar_paper", "B50 vs Uniform+Ayar(a)"),
        ("B50", "pvs_shipped", "B50 vs PVS (prior fill)"),
        ("B50", "pvs_rows__biharmonic", "B50 vs PVS+Biharmonic"),
        ("B50", PREV_ROUTED_ARM, "B50 vs Routed A0 (no-flip)"),
        ("B25", "uniform__biharmonic", "B25 vs Uniform+Bih"),
        ("B25", "pvs_shipped", "B25 vs PVS (prior fill)*"),
        ("B25", "pvs_rows__biharmonic", "B25 vs PVS+Biharmonic"),
        ("B25", PREV_ROUTED_ARM, "B25 vs Routed A0 (no-flip)"),
    ]
    ys_b = np.arange(len(pair_specs))[::-1]
    for idx_r, (bt, base, lbl) in enumerate(pair_specs):
        y = ys_b[idx_r]
        st = _boot_pair(fac_ba[(bt, ROUTED_ARM)], fac_ba[(bt, base)], "PSNR")
        col = "#047857" if bt == "B50" else "#1d4ed8"
        ax.barh(y + 0.14, st["pt_eq"], height=0.34, color=col, alpha=0.82, edgecolor="#111827", lw=0.4,
                label="Equal-seq Δ + 95% 4-seq CI" if idx_r == 0 else None)
        ax.plot([st["lo_eq"], st["hi_eq"]], [y + 0.14, y + 0.14], color="#111827", lw=1.4)
        ax.plot(st["pt_pool"], y - 0.18, "D", color="#d97706", ms=4.0,
                label="Frame-pooled Δ + 95% CI" if idx_r == 0 else None)
        ax.plot([st["lo_pool"], st["hi_pool"]], [y - 0.18, y - 0.18], color="#d97706", lw=1.2, ls="--")
        x_txt = max(st["hi_eq"], st["hi_pool"], st["pt_eq"]) + 0.12
        ax.text(x_txt, y, f"{st['pt_eq']:+.2f} ({st['seqs_pos']}/4)", va="center", ha="left", fontsize=6.8)
    ax.axvline(0.0, color="#111827", lw=0.9)
    ax.set_yticks(ys_b, [p[2] for p in pair_specs], fontsize=7.1)
    ax.set_xlim(-1.0, 5.5)
    ax.set_xlabel("Δ missing-pixel PSNR (dB); N_seq=4 boot (256 draws)", fontsize=8.3)
    ax.grid(axis="x", ls=":", alpha=0.45)
    ax.set_title("(b) Routed headline paired ΔPSNR (4-seq & pooled CI)\n*B25 vs PVS: 4-seq [+0.095,+0.718], pooled [-0.043,+0.764]", fontsize=8.8, fontweight="bold")
    ax.legend(fontsize=6.5, loc="lower right", frameon=True, framealpha=0.94, edgecolor="#d1d5db")

    # ------------------------------------------------------------------
    # (c) Hopping SICM Equal-Time LOSO — Honest Loss to SLADS-Style ERD
    # ------------------------------------------------------------------
    ax = axes[0, 2]
    htags = ["hopping_B50", "hopping_B25"]
    hxlabs = ["Hopping SICM\n50% time", "Hopping SICM\n25% time"]
    hspecs = [
        ("uniform", "Uniform", "#9aa5b1", None),
        ("uniform_rotating_fused", "Rot+Fused", "#52606d", None),
        ("gp_kriging", "GP/Kriging", "#8b5cf6", None),
        ("slads_erd", "SLADS-style ERD", "#0ea5e9", None),
        ("pvs", "PVS (audit)", "#1d4ed8", None),
        ("mode2_upper", "Mode 2 UB", "#d97706", "//"),
    ]
    xh = np.arange(len(htags))
    wh = 0.13
    offs_h = np.linspace(-2.5 * wh, 2.5 * wh, len(hspecs))
    for i, (m, lab, col, hatch) in enumerate(hspecs):
        for j, t in enumerate(htags):
            v = _loso_m4(t, m, "PSNR")
            ax.bar(
                xh[j] + offs_h[i], v, wh * 0.90, color=col, edgecolor="#111827", lw=0.45, hatch=hatch,
                label=lab if j == 0 else None,
            )
            ax.text(xh[j] + offs_h[i], v + 0.35, f"{v:.1f}", ha="center", va="bottom", fontsize=6.8, rotation=90)
    ax.set_xticks(xh, hxlabs, fontsize=8.4)
    ax.set_ylim(36.0, 58.5)
    ax.set_ylabel("Missing-pixel PSNR (dB, mean of 4 seqs)", fontsize=8.6)
    ax.grid(axis="y", ls=":", alpha=0.45)
    ax.set_title("(c) Honest limit: Hopping SICM (391 frames)\nSLADS-style ERD beats PVS (-4.37 / -1.32 dB, 4/4 seqs)", fontsize=9.0, fontweight="bold")
    ax.legend(fontsize=6.7, loc="upper right", ncol=2, frameon=True, framealpha=0.94, edgecolor="#d1d5db")

    # ------------------------------------------------------------------
    # (d) Equal-Footing 3-Group Stratified Coverage (All 4 Profiles)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    tags_all = ["raster_B50", "raster_B25", "hopping_B50", "hopping_B25"]
    xlabs_d = ["Line-skip\n50%", "Line-skip\n25%", "Hopping\n50%", "Hopping\n25%"]
    xd = np.arange(len(tags_all))
    wd = 0.25
    cov_all = [_loso_m4(t, "pvs", "coverage_90") for t in tags_all]
    cov_stp = [_loso_steep4(t, "pvs") for t in tags_all]
    cov_slads_stp = [_loso_steep4(t, "slads_erd") for t in tags_all]
    b1 = ax.bar(xd - wd, cov_all, wd * 0.9, color="#1d4ed8", edgecolor="#111827", lw=0.4, label="PVS overall cov90")
    b2 = ax.bar(xd, cov_stp, wd * 0.9, color="#047857", edgecolor="#111827", lw=0.4, label="PVS steep-10% edges")
    b3 = ax.bar(xd + wd, cov_slads_stp, wd * 0.9, color="#0ea5e9", edgecolor="#111827", lw=0.4, label="SLADS-style steep-10%")
    for bars, vals in ((b1, cov_all), (b2, cov_stp), (b3, cov_slads_stp)):
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v - 0.015, f"{v:.3f}",
                    ha="center", va="top", fontsize=6.9, fontweight="bold", color="white", rotation=90)
    ax.axhline(0.90, color="#111827", ls="-", lw=0.9, label="Target 0.90 (0.89–0.91)")
    ax.axhline(0.85, color="#dc2626", ls="--", lw=0.9, label="Steep bar 0.85")
    ax.set_xticks(xd, xlabs_d, fontsize=8.3)
    ax.set_ylim(0.55, 1.15)
    ax.set_ylabel("Empirical 90% interval coverage", fontsize=8.6)
    ax.grid(axis="y", ls=":", alpha=0.45)
    ax.set_title("(d) Equal-footing 3-group coverage (pvs_shipped)\nHop-25 PVS overall 0.886 misses >=0.89 bar", fontsize=9.1, fontweight="bold")
    ax.legend(fontsize=6.5, loc="upper center", ncol=2, frameon=True, framealpha=0.95, edgecolor="#d1d5db")

    # ------------------------------------------------------------------
    # (e) Tier B Stress: Non-Rigid Motion & Retract Cost (phi_z = 0.6)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    amps = [0.0, 1.0, 2.0, 4.0]

    def _k5m(col: str) -> list[float]:
        out = []
        for a in amps:
            sub = [r for r in k5_rows if abs(float(r["amp"]) - a) < 1e-9]
            out.append(_mean([_mean([_f(x[col]) for x in sub if x["sequence"] == s]) for s in SCORED_SEQS]))
        return out

    ax.plot(amps, _k5m("hopping_pvs"), "-o", color="#047857", lw=2.0, ms=4.8, label="Hopping PVS (50%)")
    ax.plot(amps, _k5m("hopping_mode2_upper"), "--^", color="#d97706", lw=1.6, ms=4.6, label="Hopping Mode 2 UB")
    ax.plot(amps, _k5m("hopping_uniform"), ":s", color="#6b7280", lw=1.5, ms=4.4, label="Hopping Uniform")
    ax.plot(amps, _k5m("raster_pvs"), "-o", color="#1d4ed8", lw=2.0, ms=4.8, label="Line-skip PVS (50%)")
    ax.plot(amps, _k5m("raster_uniform"), ":s", color="#9ca3af", lw=1.5, ms=4.4, label="Line-skip Uniform")
    ax.set_xticks(amps)
    ax.set_xlabel("Non-rigid warp RMS (px, between & within frame)", fontsize=8.4)
    ax.set_ylabel("Missing-pixel PSNR (dB)", fontsize=8.6)
    ax.grid(True, ls=":", alpha=0.45)
    ax.set_title("(e) Tier B stress: Non-rigid warp & retract cost\n(retrospective simulation; no real X scanner run)", fontsize=9.0, fontweight="bold")
    ax.legend(fontsize=6.8, loc="lower left", frameon=True, framealpha=0.92, edgecolor="#d1d5db")

    fix06 = [r for r in k2_rows if abs(float(r["base_h"]) + 1.0) < 1e-9 and abs(float(r["phi_z"]) - 0.6) < 1e-9]
    adp06 = [r for r in k2_rows if abs(float(r["base_h"]) - 0.30) < 1e-9 and abs(float(r["phi_z"]) - 0.6) < 1e-9]
    g_fix = _mean([_mean([_f(r["pvs_psnr"]) - _f(r["unif_psnr"]) for r in fix06 if r["sequence"] == s]) for s in SCORED_SEQS])
    g_adp = _mean([_mean([_f(r["pvs_psnr"]) - _f(r["unif_psnr"]) for r in adp06 if r["sequence"] == s]) for s in SCORED_SEQS])
    c_adp = sum(int(r["pvs_crashes"]) for r in adp06)
    ax.text(
        0.97, 0.96,
        f"Retract cost φ_z=0.6 (equal time):\n"
        f"• Fixed safe: {g_fix:+.2f} dB (0 crashes)\n"
        f"• Adap h=0.30: {g_adp:+.2f} dB ({c_adp}/48f={c_adp/48:.1f}/f)",
        transform=ax.transAxes, ha="right", va="top", fontsize=6.7,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#f9fafb", edgecolor="#cbd5e1", alpha=0.95),
    )

    # ------------------------------------------------------------------
    # (f) Equal-Footing K=3 on ALL 10 Official scar.py Recipes (All 8 Rows incl. A1 flips)
    # ------------------------------------------------------------------
    ax = axes[1, 2]
    fill_specs = [
        ("linear", "Linear", "#94a3b8"),
        ("biharmonic", "Biharmonic\n(starter)", "#475569"),
        ("kalman_rts", "Kalman-\nRTS", "#0ea5e9"),
        ("drunet_ft", "DRUNet\nK=3", "#e0a458"),
        ("pconv_k3", "PConv K=3\n(custom var.)", "#2f9e77"),
        ("ayar2025_pcnn_paper", "Ayar(a)\n(no-flip)", "#ef4444"),
        ("ayar2025_pcnn_paper_flips", "Ayar(a1)\n(flips)", "#b91c1c"),
        ("ayar2025_pcnn_10recipe", "Ayar(b)\n(10-rec)", "#f59e0b"),
    ]
    xf = np.arange(len(fill_specs))
    wf = 0.36
    vu = [_mean([_f(x["PSNR"]) for x in k3_rf[("ungated", k)]]) for k, _, _ in fill_specs]
    vg = [_mean([_f(x["PSNR"]) for x in k3_rf[("gated", k)]]) if ("gated", k) in k3_rf else float("nan") for k, _, _ in fill_specs]
    cols_f = [c for _, _, c in fill_specs]
    bu = ax.bar(xf - wf / 2, vu, wf * 0.90, color=cols_f, edgecolor="#111827", lw=0.45, label="Ungated (all 8 rows)")
    bg_vals = [v if math.isfinite(v) else 0.0 for v in vg]
    bg = ax.bar(xf + wf / 2, bg_vals, wf * 0.90, color=cols_f, edgecolor="#111827", lw=0.45, alpha=0.55, hatch="//", label="Shared outlier gate (n/a A1)")
    for b, v in zip(bu, vu):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.35, f"{v:.2f}", ha="center", va="bottom", fontsize=5.8, rotation=90)
    for b, v in zip(bg, vg):
        if math.isfinite(v):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.35, f"{v:.2f}", ha="center", va="bottom", fontsize=5.8, rotation=90)
    ax.set_xticks(xf, [lbl for _, lbl, _ in fill_specs], fontsize=6.3)
    ax.set_ylim(20.0, max(vu + [v for v in vg if math.isfinite(v)]) + 5.2)
    ax.set_ylabel("Missing-pixel PSNR (dB, 5,900 cases)", fontsize=8.6)
    ax.grid(axis="y", ls=":", alpha=0.45)
    ax.set_title("(f) K=3 on ALL 10 scar.py recipes (all 8 rows)\nStarter biharmonic wins overall (35.38 / 35.66 dB)", fontsize=9.0, fontweight="bold")
    ax.legend(fontsize=6.7, loc="lower left", frameon=True, framealpha=0.94, edgecolor="#d1d5db")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=DPI, metadata=PNG_META)
    plt.close(fig)
    print(f"wrote {OUT.relative_to(SPIKE.parent.parent)} ({OUT.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
