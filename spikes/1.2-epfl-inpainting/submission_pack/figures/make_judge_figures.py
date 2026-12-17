#!/usr/bin/env python3
"""Generate Figure 2 (real live-cell SICM side-by-side) and Figure 3 (headline PSNR & CI comparison).

Reads ONLY committed raw logs and committed real unmodified SICM frames + OOF checkpoints:
  - artifacts/replay_adaptive_pack.npz (real unmodified uint16 live-cell SICM scans, Zenodo 24306933)
  - side_102_pvs_vs_ayar/a0/ayar_faithful_paper_fold_0.pt (host-group Partial-CNN, OOF fold 0)
  - side_102_pvs_vs_ayar/a1/ayar_faithful_paper_fold_0.pt (flip-trained Partial-CNN, OOF fold 0)
  - side_102_pvs_vs_ayar/results_routed_a1/routed_a1_primary_per_frame.csv.gz
  - side_102_pvs_vs_ayar/results/primary_per_frame.csv.gz
  - side_102_pvs_vs_ayar/results/org_default_per_frame.csv.gz
  - pvs_hw/results/pvs_loso_summary.json (LOSO planner parameters for seq_2020_06_04)

Sample selection rule for Figure 2 (no cherry-picking):
  Rank the 15 causal test frames (t = 1..15) in the committed live-cell sequence
  (seq_2020_06_04) by paired missing-pixel PSNR gain (our method minus equal-time
  host-group method at 50% scan time) directly from the raw per-frame logs, and
  pick the exact median-gain frame (rank 8 of 15, frame t = 9, +1.813 dB).
  Live CPU reconstructions are verified against the raw logs (tol < 5e-4 dB).

Saves:
  submission_pack/figures/fig2_real_sample_comparison.png (300 DPI)
  submission_pack/figures/fig3_headline_comparison.png (300 DPI)
"""
from __future__ import annotations

import csv
import gzip
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.transforms import blended_transform_factory
import numpy as np
import torch

FIG_DIR = Path(__file__).resolve().parent
SPIKE = FIG_DIR.parent.parent

for _p in (
    str(SPIKE / "side_102_pvs_vs_ayar" / "routed_next6"),
    str(SPIKE / "side_102_pvs_vs_ayar" / "routed_next"),
    str(SPIKE / "side_102_pvs_vs_ayar"),
    str(SPIKE / "pvs_hw"),
    str(SPIKE / "side_102b" / "ayar_faithful"),
    str(SPIKE / "side_102b"),
    str(SPIKE),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import hw_generator as hg
import pvs
import replay_pvs_hw as rph
import run_pvs_loso as rpl
import run_routed_pvs_ayar as routed
from eval_ayar_faithful import ayar_reconstruct, load_model
from metrics_utils import compute_metrics
from run_routed_next6 import routed_reconstruct_a1a0w_flip4_obsres
from models_102b import biharmonic_2d, clip_physical
from print_size import check_print_size

# Unified Okabe-Ito colour-blind-safe palette (identical to fig1_system_diagram.png)
C_OURS = "#0072B2"
C_PVS = "#56B4E9"
C_HOST = "#D55E00"
C_ORG2X = "#E69F00"
C_SLATE = "#7F8C8D"
C_LIGHT_SLATE = "#AEB6BF"
C_UQ = "#009E73"
C_INK = "#1F2933"
C_MUTED = "#4B5563"


def read_gz(path: Path) -> list[dict]:
    with gzip.open(path, "rt", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def routed_reconstruct_cpu(model_paper, gt: np.ndarray, mask: np.ndarray,
                           dmax: float, dev: torch.device) -> np.ndarray:
    y_in = np.where(mask, 0.0, gt)
    mask_wide, mask_narrow, _, _ = routed.split_row_runs(mask, routed.MAX_RUN)
    if not mask_wide.any():
        pred_raw, _ = ayar_reconstruct(model_paper, y_in, mask, dmax, dev)
        pred_c, _ = clip_physical(pred_raw, mask, dmax)
        return np.where(mask, pred_c, gt)
    bih_raw = biharmonic_2d(y_in, mask)
    bih_c, _ = clip_physical(bih_raw, mask, dmax)
    rec_fb = np.where(mask, bih_c, gt)
    if not mask_narrow.any():
        return rec_fb
    y_stage2 = np.where(mask_narrow, 0.0, rec_fb)
    pred_raw, _ = ayar_reconstruct(model_paper, y_stage2, mask_narrow, dmax, dev)
    pred_c, _ = clip_physical(pred_raw, mask_narrow, dmax)
    return np.where(mask_narrow, pred_c, rec_fb)


def build_fig2_real_sample(ra1_rows: list[dict], pri_rows: list[dict]) -> dict:
    """Build Figure 2 on the exact median-gain frame (rank 8 of 15) in seq_2020_06_04."""
    seq_name = "seq_2020_06_04"
    h50_log = {int(r["frame_index"]): r for r in ra1_rows
               if r["budget_tag"] == "B50" and r["arm"] == "pvs_rows__ayar_paper_a1a0w_flip4_obsres_routed_bih" and r["sequence"] == seq_name}
    u50_log = {int(r["frame_index"]): r for r in pri_rows
               if r["budget_tag"] == "B50" and r["arm"] == "uniform__ayar_paper" and r["sequence"] == seq_name}

    # Deterministic median-gain selection across all 15 causal frames t=1..15
    ranked = sorted(
        ((float(h50_log[t]["PSNR"]) - float(u50_log[t]["PSNR"]), t) for t in range(1, 16))
    )
    med_gain, target_t = ranked[len(ranked) // 2]  # rank 8 of 15
    assert target_t == 9, f"Expected median-gain frame t=9, got t={target_t}"

    # Load real unmodified uint16 scans and committed fold-0 checkpoints
    pack = np.load(SPIKE / "artifacts" / "replay_adaptive_pack.npz")
    raw_seq = pack[seq_name]
    assert raw_seq.dtype == np.uint16 and raw_seq.shape == (16, 200, 300)
    dmax = 65535.0
    frames = [raw_seq[i].astype(np.float64) for i in range(raw_seq.shape[0])]
    H, W = frames[0].shape

    loso_summary = json.loads((SPIKE / "pvs_hw" / "results" / "pvs_loso_summary.json").read_text())
    sel = loso_summary["loso_selection"]["raster_B50"]["per_heldout_seq"][seq_name]
    prof = rpl.make_profile("raster", 0.50)
    T = 0.50 * hg.dense_time(prof, (H, W))
    cfg = pvs.PVSConfig(kappa=float(sel["kappa"]), tau=float(sel["tau"]))

    # Run causal PVS planner and uniform equal-time baseline on real frames
    pvs_res = list(pvs.run_sequence(frames, "raster", "pvs", prof, T, cfg=cfg, seed=2026, lam_offline=sel["lam_prior"]))
    unif_res = list(pvs.run_sequence(frames, "raster", "uniform", prof, T, cfg=cfg, seed=2026, lam_offline=sel["lam_prior"]))

    dev = torch.device("cpu")
    mdl_a0 = load_model("paper", 0, SPIKE / "side_102_pvs_vs_ayar" / "a0", dev)
    mdl_a1 = load_model("paper", 0, SPIKE / "side_102_pvs_vs_ayar" / "a1", dev)

    gt = frames[target_t]
    mask_ours = pvs_res[target_t].record.mask
    mask_host = unif_res[target_t].record.mask

    # Reconstruct live on CPU
    rec_ours = routed_reconstruct_a1a0w_flip4_obsres(mdl_a1, mdl_a0, gt, mask_ours, dmax, dev)["recon"]
    y_host_in = np.where(mask_host, 0.0, gt)
    pred_h_raw, _ = ayar_reconstruct(mdl_a0, y_host_in, mask_host, dmax, dev)
    pred_h_c, _ = clip_physical(pred_h_raw, mask_host, dmax)
    rec_host = np.where(mask_host, pred_h_c, gt)

    # Assert exact parity with committed raw CSV logs (fail loud on drift)
    m_ours = compute_metrics(gt, rec_ours, mask_ours)
    m_host = compute_metrics(gt, rec_host, mask_host)
    log_ours_psnr = float(h50_log[target_t]["PSNR"])
    log_ours_full = float(h50_log[target_t]["full_PSNR"])
    log_host_psnr = float(u50_log[target_t]["PSNR"])
    log_host_full = float(u50_log[target_t]["full_PSNR"])
    assert abs(m_ours["PSNR"] - log_ours_psnr) < 5e-4, f"Ours PSNR mismatch: {m_ours['PSNR']} vs {log_ours_psnr}"
    assert abs(m_ours["full_PSNR"] - log_ours_full) < 5e-4, f"Ours full_PSNR mismatch: {m_ours['full_PSNR']} vs {log_ours_full}"
    assert abs(m_host["PSNR"] - log_host_psnr) < 5e-4, f"Host PSNR mismatch: {m_host['PSNR']} vs {log_host_psnr}"
    assert abs(m_host["full_PSNR"] - log_host_full) < 5e-4, f"Host full_PSNR mismatch: {m_host['full_PSNR']} vs {log_host_full}"
    assert float(np.max(np.abs(rec_ours[~mask_ours] - gt[~mask_ours]))) == 0.0
    assert float(np.max(np.abs(rec_host[~mask_host] - gt[~mask_host]))) == 0.0

    # Convert to % of 16-bit frame height range for clear axis units
    gt_pct = gt / dmax * 100.0
    ours_pct = rec_ours / dmax * 100.0
    host_pct = rec_host / dmax * 100.0
    err_ours_pct = np.abs(rec_ours - gt) / dmax * 100.0
    err_host_pct = np.abs(rec_host - gt) / dmax * 100.0

    def sparse_rgb(img_pct: np.ndarray, mask: np.ndarray) -> np.ndarray:
        cmap = plt.get_cmap("inferno")
        rgb = cmap(np.clip(img_pct / 100.0, 0.0, 1.0))[:, :, :3]
        rgb[mask] = np.array([0.86, 0.89, 0.92])
        return rgb

    in_host_rgb = sparse_rgb(gt_pct, mask_host)
    in_ours_rgb = sparse_rgb(gt_pct, mask_ours)

    # Rolling 15-row scanned-row density across all 200 rows vs cell height envelope for panel (h)
    rows_all = np.arange(H)
    scanned_host = (~mask_host[:, 0]).astype(np.float64)
    scanned_ours = (~mask_ours[:, 0]).astype(np.float64)
    win = 15
    ker = np.ones(win, dtype=np.float64)
    norm_w = np.convolve(np.ones(H, dtype=np.float64), ker, mode="same")
    dens_host = np.convolve(scanned_host, ker, mode="same") / norm_w * 100.0
    dens_ours = np.convolve(scanned_ours, ker, mode="same") / norm_w * 100.0
    cell_env = gt_pct.max(axis=1)  # max height (%) per row shows cell location clearly

    # ---- Render crisp 2 x 4 grid with explicit non-overlapping colorbars ----
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 8.8,
    })
    fig = plt.figure(figsize=(8.6, 3.80), dpi=300)
    fig.patch.set_facecolor("white")

    # Left 3 image columns + gap + right column (no banner title; panel labels only)
    gs_left = GridSpec(2, 3, left=0.062, right=0.695, top=0.932, bottom=0.272, wspace=0.14, hspace=0.34)
    gs_right = GridSpec(2, 1, left=0.760, right=0.985, top=0.932, bottom=0.272, hspace=0.38)

    ax_gt = fig.add_subplot(gs_left[0, 0])
    ax_hin = fig.add_subplot(gs_left[0, 1])
    ax_hout = fig.add_subplot(gs_left[0, 2])
    ax_herr = fig.add_subplot(gs_right[0, 0])

    ax_oin = fig.add_subplot(gs_left[1, 0])
    ax_oout = fig.add_subplot(gs_left[1, 1])
    ax_oerr = fig.add_subplot(gs_left[1, 2])
    ax_prof = fig.add_subplot(gs_right[1, 0])

    err_vmax = 3.5

    # Row 0: Ground truth | Host input | Host output | Host abs error
    im_topo = ax_gt.imshow(gt_pct, cmap="inferno", vmin=0, vmax=100, aspect="auto")
    ax_gt.set_title("a   Ground truth", loc="left", fontsize=8.8, fontweight="bold", color=C_INK, pad=5)
    ax_gt.set_ylabel("Row (pixels)", fontsize=8.8, color=C_INK)

    ax_hin.imshow(in_host_rgb, aspect="auto")
    ax_hin.set_title("b   Uniform rows: input", loc="left", fontsize=8.8, fontweight="bold", color=C_HOST, pad=5)

    ax_hout.imshow(host_pct, cmap="inferno", vmin=0, vmax=100, aspect="auto")
    ax_hout.set_title("c   Uniform rows: output", loc="left", fontsize=8.8, fontweight="bold", color=C_HOST, pad=5)

    im_err = ax_herr.imshow(err_host_pct, cmap="magma", vmin=0, vmax=err_vmax, aspect="auto")
    ax_herr.set_title("d   Uniform rows: error", loc="left", fontsize=8.8, fontweight="bold", color=C_HOST, pad=5)

    # Row 1: Our adaptive input | Our output | Our abs error | Row-mean error across cell
    ax_oin.imshow(in_ours_rgb, aspect="auto")
    ax_oin.set_title("e   Adaptive rows: input", loc="left", fontsize=8.8, fontweight="bold", color=C_OURS, pad=5)
    ax_oin.set_ylabel("Row (pixels)", fontsize=8.8, color=C_INK)
    ax_oin.set_xlabel("Column (pixels)", fontsize=8.8, color=C_INK)

    ax_oout.imshow(ours_pct, cmap="inferno", vmin=0, vmax=100, aspect="auto")
    ax_oout.set_title("f   Adaptive rows: output", loc="left", fontsize=8.8, fontweight="bold", color=C_OURS, pad=5)
    ax_oout.set_xlabel("Column (pixels)", fontsize=8.8, color=C_INK)

    ax_oerr.imshow(err_ours_pct, cmap="magma", vmin=0, vmax=err_vmax, aspect="auto")
    ax_oerr.set_title("g   Adaptive rows: error", loc="left", fontsize=8.8, fontweight="bold", color=C_OURS, pad=5)
    ax_oerr.set_xlabel("Column (pixels)", fontsize=8.8, color=C_INK)

    for ax, show_y, show_x in (
        (ax_gt, True, False), (ax_hin, False, False), (ax_hout, False, False), (ax_herr, False, False),
        (ax_oin, True, True), (ax_oout, False, True), (ax_oerr, False, True),
    ):
        ax.set_xticks([0, 150, 299])
        ax.set_yticks([0, 100, 199])
        ax.tick_params(labelsize=8.8, length=2.5, pad=2)
        if not show_y:
            ax.set_yticklabels([])
        if not show_x:
            ax.set_xticklabels([])

    # Panel h: Rolling 15-row scanned-row density vs cell height envelope
    ax_prof.fill_between(rows_all, 0.0, cell_env, color="#CBD5E1", alpha=0.45, label="Cell height")
    ax_prof.plot(rows_all, dens_host, color=C_HOST, lw=1.25, ls="--", alpha=0.95, label="Uniform")
    ax_prof.plot(rows_all, dens_ours, color=C_OURS, lw=1.45, alpha=0.98, label="Adaptive")
    ax_prof.set_title("h   Row scan density", loc="left", fontsize=8.8, fontweight="bold", color=C_INK, pad=5)
    ax_prof.set_xlabel("Row (pixels)", fontsize=8.8, color=C_INK)
    ax_prof.set_ylabel("Scanned rows (%)", fontsize=8.8, color=C_INK)
    ax_prof.set_xlim(0, 199)
    ax_prof.set_ylim(0, 175)  # headroom above 100% keeps the legend clear of the curves
    ax_prof.set_xticks([0, 100, 199])
    ax_prof.set_yticks([0, 50, 100])
    ax_prof.tick_params(labelsize=8.8, length=2.5, pad=2)
    ax_prof.spines["top"].set_visible(False)
    ax_prof.spines["right"].set_visible(False)
    ax_prof.grid(alpha=0.25, lw=0.6)
    ax_prof.legend(frameon=False, fontsize=8.8, loc="upper right", handlelength=1.2, borderpad=0.1, labelspacing=0.2)

    # Dedicated bottom horizontal colorbars
    cax_t = fig.add_axes([0.075, 0.114, 0.36, 0.026])
    cbar_t = fig.colorbar(im_topo, cax=cax_t, orientation="horizontal")
    cbar_t.set_label("Height (% of 16-bit range; gray = skipped)", fontsize=8.8, color=C_INK)
    cbar_t.ax.tick_params(labelsize=8.8)

    cax_e = fig.add_axes([0.535, 0.114, 0.32, 0.026])
    cbar_e = fig.colorbar(im_err, cax=cax_e, orientation="horizontal")
    cbar_e.set_label("Absolute error (% of 16-bit range)", fontsize=8.8, color=C_INK)
    cbar_e.ax.tick_params(labelsize=8.8)

    out_path = FIG_DIR / "fig2_real_sample_comparison.png"
    check_print_size(fig, out_path.name)
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes) | frame t={target_t}, ours={log_ours_psnr:.3f}, host={log_host_psnr:.3f}, gain={med_gain:+.3f} dB")
    return {
        "target_t": target_t,
        "ours_psnr": log_ours_psnr, "ours_full": log_ours_full,
        "host_psnr": log_host_psnr, "host_full": log_host_full,
        "gain": med_gain,
    }


def build_fig3_headline_comparison(ra1_rows: list[dict], pri_rows: list[dict]) -> None:
    """Build Figure 3: equal-time headline PSNR & aligned paired 95% 4-sequence CIs from raw logs."""
    by: dict[tuple[str, str], list[dict]] = {}
    for row in pri_rows + ra1_rows:
        by.setdefault((row["budget_tag"], row["arm"]), []).append(row)

    def m4(btag: str, arm: str, col: str) -> float:
        rs = by[(btag, arm)]
        return sum(
            sum(float(x[col]) for x in rs if x["sequence"] == s) / sum(1 for x in rs if x["sequence"] == s)
            for s in rph.SCORED_SEQS
        ) / 4.0

    def mean_col(btag: str, arm: str, col: str) -> float:
        rs = by[(btag, arm)]
        return sum(float(x[col]) for x in rs) / len(rs)

    rows_ours50 = (1.0 - mean_col("B50", "pvs_rows__ayar_paper_a1a0w_flip4_obsres_routed_bih", "missing_fraction")) * 100.0
    rows_ours25 = (1.0 - mean_col("B25", "pvs_rows__ayar_paper_a1a0w_flip4_obsres_routed_bih", "missing_fraction")) * 100.0

    # Strictly equal-time, row-0-anchored arms. Panel (b) is drawn on the same rows as panel (a): each
    # baseline row carries the paired gain of the routed ensemble over that row; the routed row is the reference.
    ours = "pvs_rows__ayar_paper_a1a0w_flip4_obsres_routed_bih"
    groups = [
        ("B50", f"50% time cap: adaptive scanner {rows_ours50:.1f}% of rows, uniform 46.5%", [
            (ours,                   "Adaptive + routed network ensemble",   C_OURS),
            ("pvs_rows__biharmonic", "Adaptive + biharmonic fill",           C_PVS),
            ("pvs_shipped",          "Adaptive + spatial filler",            C_PVS),
            ("uniform__ayar_paper",  "Uniform + Ayar et al. (2025) network", C_HOST),
            ("uniform__biharmonic",  "Uniform + biharmonic fill",            C_SLATE),
        ]),
        ("B25", f"25% time cap: adaptive scanner {rows_ours25:.1f}% of rows, uniform 21.5%", [
            (ours,                     "Adaptive + routed network ensemble",   C_OURS),
            ("pvs_rows__biharmonic",   "Adaptive + biharmonic fill",           C_PVS),
            ("pvs_shipped",            "Adaptive + spatial filler",            C_PVS),
            ("uniform__ayar_10recipe", "Uniform + Ayar et al. (2025) network", C_HOST),
            ("uniform__biharmonic",    "Uniform + biharmonic fill",            C_SLATE),
            ("uniform__bridge",        "Uniform + spatial filler",             C_LIGHT_SLATE),
        ]),
    ]

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 8.8,
    })
    FS = 8.8
    fig = plt.figure(figsize=(8.6, 2.90), dpi=300)
    fig.patch.set_facecolor("white")

    ax1 = fig.add_axes([0.291, 0.165, 0.302, 0.750])
    ax2 = fig.add_axes([0.622, 0.165, 0.360, 0.750], sharey=ax1)
    head_tr = blended_transform_factory(fig.transFigure, ax1.transData)

    y_pos, y_lbls = [], []
    y = 0.0
    sep_y = None
    for gi, (btag, header, rows) in enumerate(reversed(groups)):
        if gi > 0:
            sep_y = y - 0.35
            y += 0.35
        for arm, label, color in reversed(rows):
            miss = m4(btag, arm, "PSNR")
            full = m4(btag, arm, "full_PSNR")
            is_ours = arm == ours
            ax1.barh(y, miss, height=0.64, color=color,
                     edgecolor=C_INK if is_ours else "none", linewidth=0.9 if is_ours else 0.0, zorder=3)
            ax1.text(miss + 0.20, y, f"{miss:.2f} / {full:.2f}", va="center", ha="left", fontsize=FS,
                     fontweight="bold" if is_ours else "normal", color=C_INK)
            if is_ours:
                ax2.text(0.12, y, "reference", va="center", ha="left", fontsize=FS, style="italic", color=C_MUTED)
            else:
                st = rph._routed_boot_pair(by[(btag, ours)], by[(btag, arm)], "PSNR")
                pt, lo, hi, nwin = st["pt_eq"], st["lo_eq"], st["hi_eq"], st["seqs_pos"]
                is_tie = lo <= 0.0 <= hi
                mcol = C_MUTED if is_tie else (C_HOST if arm == "uniform__ayar_paper" else C_OURS)
                ax2.errorbar(pt, y, xerr=[[pt - lo], [hi - pt]], fmt="o", color=mcol, ecolor=mcol,
                             mfc="white" if is_tie else mcol,
                             elinewidth=1.6, capsize=2.8, capthick=1.3, markersize=4.6, zorder=4)
                tag = f"+{pt:.2f} (tie {nwin}/4)" if is_tie else f"+{pt:.2f} ({nwin}/4)"
                ax2.text(hi + 0.14, y, tag, va="center", ha="left", fontsize=FS,
                         fontweight="bold" if arm == "uniform__ayar_paper" else "normal",
                         color=C_MUTED if is_tie else C_INK)
            y_pos.append(y)
            y_lbls.append(label)
            y += 1.0
        fig.text(0.012, y - 0.05, header, transform=head_tr, ha="left", va="center",
                 fontsize=FS, fontweight="bold", color=C_MUTED, zorder=10,
                 bbox=dict(boxstyle="square,pad=0.12", facecolor="white", edgecolor="none"))
        y += 0.75

    ax1.set_ylim(-0.6, y - 0.35)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(y_lbls, fontsize=FS, color=C_INK)
    ax1.set_xlim(35.0, 52.0)
    ax1.set_xticks([35, 40, 45, 50])
    ax1.set_xlabel("Missing-pixel PSNR (dB); text: missing / whole", fontsize=FS, color=C_INK)
    ax1.set_title("a   Equal-time accuracy", loc="left", fontsize=FS, fontweight="bold", color=C_INK, pad=4)

    ax2.axvline(0.0, color=C_MUTED, lw=1.0, ls="--", zorder=2)
    ax2.set_xlim(-1.0, 6.4)
    ax2.set_xticks([-1, 0, 1, 2, 3, 4])
    ax2.set_xlabel("Missing-pixel PSNR gain (dB), 95% interval", fontsize=FS, color=C_INK)
    ax2.set_title("b   Gain of the routed network ensemble", loc="left", fontsize=FS, fontweight="bold", color=C_INK, pad=4)
    ax2.tick_params(axis="y", left=False, labelleft=False)

    for ax in (ax1, ax2):
        ax.grid(axis="x", alpha=0.28, lw=0.6, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="x", labelsize=FS)
        ax.axhline(sep_y, color="#CBD5E1", lw=0.9, ls="--", zorder=1)
    ax2.spines["left"].set_visible(False)

    out_path = FIG_DIR / "fig3_headline_comparison.png"
    check_print_size(fig, out_path.name)
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes)")


def main() -> None:
    ra1_rows = read_gz(SPIKE / "side_102_pvs_vs_ayar" / "results_routed_a1" / "routed_a1_primary_per_frame.csv.gz")
    pri_rows = read_gz(SPIKE / "side_102_pvs_vs_ayar" / "results" / "primary_per_frame.csv.gz")
    n6_rows = read_gz(SPIKE / "side_102_pvs_vs_ayar" / "routed_next6" / "results" / "routed_next6_primary_per_frame.csv.gz")
    n6_rows = [r for r in n6_rows if r["arm"] == "pvs_rows__ayar_paper_a1a0w_flip4_obsres_routed_bih"]
    if len(n6_rows) != 782:
        raise ValueError(f"expected 782 next6 headline rows, got {len(n6_rows)}")
    build_fig2_real_sample(n6_rows, pri_rows)
    build_fig3_headline_comparison(ra1_rows + n6_rows, pri_rows)


if __name__ == "__main__":
    main()
