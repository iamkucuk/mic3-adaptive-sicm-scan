#!/usr/bin/env python3
"""
make_figure.py - Generate byte-deterministic 4-panel summary figure `pvs_hw_summary.png`
strictly from committed raw `.csv.gz` logs (zero dependency on derived summary JSONs).
"""
from __future__ import annotations

import csv
import gzip
import math
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
SPIKE = HERE.parent
RES = HERE / "results"
ROUTED_RES = SPIKE / "side_102_pvs_vs_ayar" / "results"
ROUTED_A1_RES = SPIKE / "side_102_pvs_vs_ayar" / "results_routed_a1"
AYAR_RES = SPIKE / "side_102b" / "ayar_faithful" / "results"
AUG_FLIPS_RES = SPIKE / "side_102_aug" / "aug_flips"
SCORED_SEQS = ["seq_2020_06_04", "seq_2020_06_05", "seq_2020_06_09_11", "seq_2020_06_16_17"]
ROUTED_NEXT6_RES = SPIKE / "side_102_pvs_vs_ayar" / "routed_next6" / "results"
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


def _med(xs: list[float]) -> float:
    f = sorted(x for x in xs if math.isfinite(x))
    n = len(f)
    if n == 0:
        return float("nan")
    return f[n // 2] if n % 2 == 1 else 0.5 * (f[n // 2 - 1] + f[n // 2])


def main():
    loso_rows = _read_gz(RES / "loso_per_frame.csv.gz")
    fac_rows = (
        _read_gz(ROUTED_RES / "primary_per_frame.csv.gz")
        + _read_gz(ROUTED_RES / "routed_primary_per_frame.csv.gz")
        + [r for r in _read_gz(ROUTED_NEXT6_RES / "routed_next6_primary_per_frame.csv.gz") if r["arm"] == ROUTED_ARM]
    )
    k5_rows = _read_gz(RES / "tierb_k5_warp_per_frame.csv.gz")
    k8_rows = _read_gz(RES / "tierb_k8_pert_per_frame.csv.gz")
    k4_rows = _read_gz(RES / "tierb_k4_events_per_frame.csv.gz")
    k2_rows = _read_gz(RES / "tierb_k2_adaphop_per_frame.csv.gz")
    k7_rows = _read_gz(RES / "tierb_k7_latency_per_frame.csv.gz")
    k3_rows = (
        _read_gz(RES / "k3_10recipes_per_case.csv.gz")
        + _read_gz(AYAR_RES / "ayar_faithful_per_case_paper.csv.gz")
        + _read_gz(AUG_FLIPS_RES / "aug_flips_per_case_10recipe.csv.gz")
        + _read_gz(AYAR_RES / "ayar_faithful_per_case_10recipe.csv.gz")
    )

    loso_grp: dict[tuple[str, str, str], list[dict]] = {}
    for r in loso_rows:
        tag = f"{r['kind']}_B{int(round(float(r['budget_frac']) * 100))}"
        loso_grp.setdefault((tag, r["method"], r["sequence"]), []).append(r)

    fac_grp: dict[tuple[str, str, str], list[dict]] = {}
    for r in fac_rows:
        fac_grp.setdefault((r["budget_tag"], r["arm"], r["sequence"]), []).append(r)

    k3_rf: dict[tuple[str, str], list[dict]] = {}
    for r in k3_rows:
        k3_rf.setdefault((r["regime"], r["filler"]), []).append(r)

    def _loso_m4(tag: str, m: str) -> float:
        return _mean([_mean([_f(x["PSNR"]) for x in loso_grp[(tag, m, s)]]) for s in SCORED_SEQS])

    def _fac_m4(bt: str, arm: str) -> float:
        return _mean([_mean([_f(x["PSNR"]) for x in fac_grp[(bt, arm, s)]]) for s in SCORED_SEQS])

    def _fac_seq(bt: str, arm: str, s: str) -> float:
        return _mean([_f(x["PSNR"]) for x in fac_grp[(bt, arm, s)]])

    def _loso_seq(tag: str, m: str, s: str) -> float:
        return _mean([_f(x["PSNR"]) for x in loso_grp[(tag, m, s)]])

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 8.1,
        "ytick.labelsize": 8.1,
        "legend.fontsize": 7.1,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })

    fig, axes = plt.subplots(2, 2, figsize=(15.4, 10.2), dpi=200)
    fig.subplots_adjust(left=0.065, right=0.985, top=0.892, bottom=0.065, wspace=0.25, hspace=0.36)
    fig.suptitle(
        "Challenge 1.2 Hardware-Faithful Rebuild: Routed PVS + Author-Network Headline, Hopping Loss & Equal-Footing K=3",
        fontsize=12.0, fontweight="bold", y=0.968,
    )
    fig.text(
        0.5, 0.933,
        "Missing-pixel PSNR via unmodified starter_kit/evaluate.py --manifest (whole-image PSNR in tables; development, 4 seqs, earlier looks; 4-flip 2/3 A1 + 1/3 A0 ensemble headline chosen on 4 dev seqs, no-flip A0 beside it)",
        ha="center", fontsize=8.0, color="#444444",
    )

    # ------------------------------------------------------------------
    # Panel A: Equal-Hardware-Time LOSO + Routed Candidate Headline (391 frames)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    tags = ["raster_B50", "raster_B25", "hopping_B50", "hopping_B25"]
    xlabels = ["Line-skip\n50% time", "Line-skip\n25% time", "Hopping SICM\n50% time", "Hopping SICM\n25% time"]
    methods = [
        ("uniform", "Uniform (static)", "#9aa5b1", None),
        ("uniform_rotating_fused", "Rot+Fused", "#52606d", None),
        ("gp_kriging", "2D GP/Kriging", "#8b5cf6", None),
        ("slads_erd", "SLADS-style ERD", "#0ea5e9", None),
        ("pvs", "PVS (prior fill)", "#1d4ed8", None),
        ("routed_a0", "PVS+Routed A0 (no-flip)", "#34d399", None),
        ("routed_headline", "PVS+Routed ensemble (headline)", "#047857", None),
        ("mode2_upper", "Mode 2 (hopping UB)", "#d97706", "//"),
    ]
    x = np.arange(len(tags))
    w = 0.105
    offsets = np.linspace(-3.5 * w, 3.5 * w, len(methods))
    y_max = 46.0
    for i, (m, lbl, col, hatch) in enumerate(methods):
        for j, t in enumerate(tags):
            if m == "routed_headline":
                if t == "raster_B50":
                    v = _fac_m4("B50", ROUTED_ARM)
                elif t == "raster_B25":
                    v = _fac_m4("B25", ROUTED_ARM)
                else:
                    continue
            elif m == "routed_a0":
                if t == "raster_B50":
                    v = _fac_m4("B50", PREV_ROUTED_ARM)
                elif t == "raster_B25":
                    v = _fac_m4("B25", PREV_ROUTED_ARM)
                else:
                    continue
            elif (t, m, SCORED_SEQS[0]) in loso_grp:
                v = _loso_m4(t, m)
            else:
                continue
            y_max = max(y_max, v)
            lw = 1.0 if m == "routed_headline" else 0.45
            ax.bar(
                x[j] + offsets[i], v, width=w * 0.90, color=col, edgecolor="#111827",
                linewidth=lw, hatch=hatch,
                label=lbl if (j == 0 or (m == "mode2_upper" and j == 2)) else None,
            )
            ax.text(
                x[j] + offsets[i], v + 0.35, f"{v:.1f}",
                ha="center", va="bottom", fontsize=6.1, rotation=90,
                fontweight="bold" if m == "routed_headline" else "normal",
                color="#111827",
            )
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels)
    ax.set_ylabel("Missing-Pixel PSNR (dB)\n(mean of 4 sequence means)")
    ax.set_ylim(34.0, max(56.0, y_max + 5.2))
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.set_title("A. Equal-Hardware-Time LOSO + Routed Headline (391 frames)")
    ax.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.93, edgecolor="#d1d5db")

    # ------------------------------------------------------------------
    # Panel B: Per-Sequence Generalization (Routed B50/B25 & Hopping Loss)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    slabels = ["2020-06-04\n(43 f)", "2020-06-05\n(21 f)", "2020-06-09..11\n(270 f)", "2020-06-16..17\n(57 f)"]
    xs = np.arange(len(SCORED_SEQS))
    wb = 0.20
    d_b50_pvs = [_fac_seq("B50", ROUTED_ARM, s) - _fac_seq("B50", "pvs_shipped", s) for s in SCORED_SEQS]
    d_b50_uay = [_fac_seq("B50", ROUTED_ARM, s) - _fac_seq("B50", "uniform__ayar_paper", s) for s in SCORED_SEQS]
    d_b25_pvs = [_fac_seq("B25", ROUTED_ARM, s) - _fac_seq("B25", "pvs_shipped", s) for s in SCORED_SEQS]
    d_h50_sl = [_loso_seq("hopping_B50", "pvs", s) - _loso_seq("hopping_B50", "slads_erd", s) for s in SCORED_SEQS]

    b1 = ax.bar(xs - 1.5 * wb, d_b50_pvs, wb * 0.90, color="#047857", edgecolor="#111827", lw=0.45, label="B50: Routed ensemble vs PVS (prior fill)")
    b2 = ax.bar(xs - 0.5 * wb, d_b50_uay, wb * 0.90, color="#34d399", edgecolor="#111827", lw=0.45, label="B50: Routed ensemble vs Uniform+Ayar(a)")
    b3 = ax.bar(xs + 0.5 * wb, d_b25_pvs, wb * 0.90, color="#1d4ed8", edgecolor="#111827", lw=0.45, label=f"B25: Routed ensemble vs PVS ({sum(1 for d in d_b25_pvs if d > 0)}/4; 06-09={d_b25_pvs[2]:+.2f})")
    b4 = ax.bar(xs + 1.5 * wb, d_h50_sl, wb * 0.90, color="#ef4444", edgecolor="#111827", lw=0.45, label="Hopping 50%: PVS vs SLADS-style (loss)")
    all_h = d_b50_pvs + d_b50_uay + d_b25_pvs + d_h50_sl
    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            dy = 0.14 if h >= 0 else -0.16
            ax.text(bar.get_x() + bar.get_width() / 2, h + dy, f"{h:+.2f}",
                    ha="center", va=va, fontsize=6.2, color="#111827")
    ax.axhline(0.0, color="#111827", lw=0.8)
    ax.set_xticks(xs)
    ax.set_xticklabels(slabels)
    ax.set_ylabel("Missing-Pixel ΔPSNR (dB)")
    ax.set_ylim(min(-7.8, min(all_h) - 1.2), max(4.2, max(all_h) + 2.1))
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.set_title("B. Per-Sequence ΔPSNR (Routed B50/B25 & Hopping Loss)")
    ax.legend(loc="upper center", ncol=2, fontsize=6.6, frameon=True, framealpha=0.95, edgecolor="#d1d5db")

    # ------------------------------------------------------------------
    # Panel C: Tier B Non-Rigid Motion Stress (Between + Within Frame)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    amps = [0.0, 1.0, 2.0, 4.0]

    def _mean_k5(col: str) -> list[float]:
        out = []
        for a in amps:
            sub = [r for r in k5_rows if abs(float(r["amp"]) - a) < 1e-9]
            out.append(_mean([_mean([_f(x[col]) for x in sub if x["sequence"] == s]) for s in SCORED_SEQS]))
        return out

    series = [
        ("hopping_pvs", "-o", "#047857", 2.0, 5.0, "Hopping PVS (50%)"),
        ("hopping_mode2_upper", "--^", "#d97706", 1.6, 4.6, "Hopping Mode 2 UB (50%)"),
        ("hopping_uniform", ":s", "#6b7280", 1.6, 4.4, "Hopping Uniform (50%)"),
        ("raster_pvs", "-o", "#1d4ed8", 2.0, 5.0, "Line-skip PVS (50%)"),
        ("raster_pvs_spatial", "--x", "#60a5fa", 1.5, 4.6, "Line-skip PVS-spatial (50%)"),
        ("raster_uniform", ":s", "#9ca3af", 1.6, 4.4, "Line-skip Uniform (50%)"),
    ]
    ymin_c, ymax_c = 100.0, 0.0
    for col, style, color, lw, ms, lbl in series:
        ys = _mean_k5(col)
        ymin_c = min(ymin_c, min(ys))
        ymax_c = max(ymax_c, max(ys))
        ax.plot(amps, ys, style, color=color, lw=lw, ms=ms, label=lbl)
    ax.set_xlabel("Non-Rigid Warp Amplitude (px RMS, between & within frame)")
    ax.set_ylabel("Missing-Pixel PSNR (dB)")
    ax.set_xticks(amps)
    ax.set_ylim(max(32.0, ymin_c - 3.2), ymax_c + 2.4)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.set_title("C. Tier B Stress: Non-Rigid Motion & Hardware Perturbations")
    ax.legend(loc="lower left", ncol=2, fontsize=6.9, frameon=True, framealpha=0.92, edgecolor="#d1d5db")

    k4_sub = [r for r in k4_rows if abs(float(r["height_frac"]) - 0.10) < 1e-9 and abs(float(r["fwhm"]) - 12.0) < 1e-9]
    k4_nc = sum(int(r["n_crossed"]) for r in k4_sub)
    k4_nf = sum(int(r["n_flagged"]) for r in k4_sub)
    c02 = _mean([_mean([_f(r["gain"]) for r in k8_rows if r["label"] == "creep002_noise03" and r["sequence"] == s]) for s in SCORED_SEQS])
    c05 = _mean([_mean([_f(r["gain"]) for r in k8_rows if r["label"] == "creep005_noise10" and r["sequence"] == s]) for s in SCORED_SEQS])
    sc = _mean([_mean([_f(r["gain"]) for r in k8_rows if r["label"] == "edge_scars_drops" and r["sequence"] == s]) for s in SCORED_SEQS])
    k2_50 = sum(int(r["pvs_crashes"]) for r in k2_rows if abs(float(r["base_h"]) - 0.50) < 1e-9 and abs(float(r["phi_z"]) - 0.6) < 1e-9)
    k7_r = _med([_f(r["dec_med"]) for r in k7_rows if r["kind"] == "raster"])
    k7_h = _med([_f(r["dec_med"]) for r in k7_rows if r["kind"] == "hopping"])
    note = (
        f"Tier B Line-Skip (50%):\n"
        f"• Creep 0.02 + noise 0.3: {c02:+.2f} dB\n"
        f"• Creep 0.05 + noise 1.0: {c05:+.2f} dB\n"
        f"• Edge scars/drops: {sc:+.2f} dB (0 exc.)\n"
        f"• Injected 10%/12px bumps flagged: {100*k4_nf/max(k4_nc,1):.1f}%\n"
        f"Latency (1 core): {k7_r:.3f} ms/line, {k7_h:.2f} µs/hop\n"
        f"Hop crashes (/48f): Fixed=0 | Adapt(h=0.5)={k2_50} ({k2_50/48:.1f}/f)"
    )
    ax.text(
        0.98, 0.97, note, transform=ax.transAxes, ha="right", va="top", fontsize=6.8,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f9fafb", edgecolor="#cbd5e1", alpha=0.95),
    )

    # ------------------------------------------------------------------
    # Panel D: Equal-Footing K=3 Static Fillers across all 10 official recipes (All 7 Fillers)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    all_recipes = sorted({r["recipe"] for r in k3_rf[("ungated", "biharmonic")]})
    bih_by_rc = {
        rc: _mean([_f(x["PSNR"]) for x in k3_rf[("ungated", "biharmonic")] if x["recipe"] == rc])
        for rc in all_recipes
    }
    cov_by_rc = {
        rc: _mean([_f(x["coverage"]) for x in k3_rf[("ungated", "biharmonic")] if x["recipe"] == rc])
        for rc in all_recipes
    }
    recipes = sorted(all_recipes, key=lambda r: bih_by_rc[r])
    y = np.arange(len(recipes))
    bh = 0.105
    specs = [
        ("linear", -3.5 * bh, "#94a3b8", "Linear"),
        ("biharmonic", -2.5 * bh, "#475569", "Biharmonic (starter)"),
        ("kalman_rts", -1.5 * bh, "#0ea5e9", "Kalman-RTS"),
        ("drunet_ft", -0.5 * bh, "#d97706", "DRUNet-FT K=3"),
        ("pconv_k3", +0.5 * bh, "#059669", "PConv K=3 (custom var.)"),
        ("ayar2025_pcnn_paper", +1.5 * bh, "#ef4444", "Ayar(a) no-flip"),
        ("ayar2025_pcnn_paper_flips", +2.5 * bh, "#b91c1c", "Ayar(a1) flips"),
        ("ayar2025_pcnn_10recipe", +3.5 * bh, "#f59e0b", "Ayar(b) 10-recipe"),
    ]
    for m, off, col, name in specs:
        vals = [_mean([_f(x["PSNR"]) for x in k3_rf[("ungated", m)] if x["recipe"] == rc]) for rc in recipes]
        pu = _mean([_f(x["PSNR"]) for x in k3_rf[("ungated", m)]])
        if ("gated", m) in k3_rf:
            pg_s = f"{_mean([_f(x['PSNR']) for x in k3_rf[('gated', m)]]):.2f}"
        else:
            pg_s = "n/a"
        ax.barh(y + off, vals, bh * 0.90, color=col, edgecolor="#111827", lw=0.25,
                label=f"{name} ({pu:.2f} / {pg_s})")

    ax.set_yticks(y)
    ax.set_yticklabels([f"{r} ({100*cov_by_rc[r]:.0f}%)" for r in recipes], fontsize=7.6)
    ax.set_xlabel("Missing-Pixel PSNR (dB) — 590 images × 10 official recipes (ungated)")
    ax.set_xlim(14.0, 44.5)
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.set_title("D. Equal-Footing K=3 Fillers (All 10 scar.py Recipes, All 8 Rows)")
    ax.legend(loc="lower right", fontsize=6.4, frameon=True, framealpha=0.94, edgecolor="#d1d5db")

    out_png = HERE / "pvs_hw_summary.png"
    fig.savefig(out_png, dpi=200, metadata={"Software": "matplotlib", "Creation Time": None})
    plt.close(fig)
    print(f"Wrote {out_png} ({out_png.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
