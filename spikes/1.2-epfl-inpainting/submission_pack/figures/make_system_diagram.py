#!/usr/bin/env python3
"""Generate Figure 1: Nature-Methods-style visual system diagram with real SICM thumbnails.

Reads real unmodified live-cell SICM scans (artifacts/replay_adaptive_pack.npz,
seq_2020_06_04, median-gain frame t=12 and causal prior t=11) and committed OOF
fold-0 checkpoints (side_102_pvs_vs_ayar/{a0,a1}/ayar_faithful_paper_fold_0.pt)
to render real image thumbnails at every pipeline stage.

Design rules:
  - No text banners or long titles inside the figure image.
  - Each box holds at most a 2-to-5-word title; data is shown visually via real thumbnails.
  - Colour-blind-safe Okabe-Ito palette and DejaVu Sans typography.
  - Exported at 300 DPI near 1:1 A4 print width so all printed text stays >= 8 pt.

Saves: submission_pack/figures/fig1_system_diagram.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
import numpy as np
import torch

FIG_DIR = Path(__file__).resolve().parent
SPIKE = FIG_DIR.parent.parent
OUT = FIG_DIR / "fig1_system_diagram.png"

for _p in (
    str(SPIKE / "side_102_pvs_vs_ayar"),
    str(SPIKE / "side_102_pvs_vs_ayar" / "routed_next6"),
    str(SPIKE / "side_102_pvs_vs_ayar" / "routed_next"),
    str(SPIKE / "pvs_hw"),
    str(SPIKE / "side_102b" / "ayar_faithful"),
    str(SPIKE / "side_102b"),
    str(SPIKE),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import hw_generator as hg
import pvs
import run_pvs_loso as rpl
import run_routed_pvs_ayar as routed
from eval_ayar_faithful import ayar_reconstruct, load_model
from models_102b import biharmonic_2d, clip_physical
from run_routed_next6 import routed_reconstruct_a1a0w_flip4_obsres
from print_size import check_print_size

# Unified Okabe-Ito colour-blind-safe palette
C_OURS = "#0072B2"       # Deep blue: our adaptive pipeline
C_PVS = "#56B4E9"        # Sky blue: wide-gap biharmonic branch
C_HOST = "#D55E00"       # Vermilion: host-group baseline
C_UQ = "#009E73"         # Bluish green: online conformal uncertainty
C_SLATE = "#64748B"      # Neutral slate
C_INK = "#1F2933"
C_MUTED = "#4B5563"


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


def sparse_rgb(img_norm: np.ndarray, mask: np.ndarray) -> np.ndarray:
    rgb = plt.get_cmap("inferno")(np.clip(img_norm, 0.0, 1.0))[:, :, :3]
    rgb[mask] = np.array([0.88, 0.90, 0.93])
    return rgb


def router_rgb(mask_narrow: np.ndarray, mask_wide: np.ndarray) -> np.ndarray:
    """Visual map of gap-width routing: measured=white, narrow(1-3)=deep blue, wide(4+)=sky blue."""
    h, w = mask_narrow.shape
    rgb = np.ones((h, w, 3), dtype=np.float64) * 0.96
    # Deep blue (#0072B2) for narrow gaps routed to Partial-CNN
    rgb[mask_narrow] = np.array([0.0, 114.0 / 255.0, 178.0 / 255.0])
    # Sky blue (#56B4E9) for wide gaps routed to biharmonic
    rgb[mask_wide] = np.array([86.0 / 255.0, 180.0 / 255.0, 233.0 / 255.0])
    return rgb


def compute_real_thumbnails() -> dict[str, np.ndarray]:
    seq_name = "seq_2020_06_04"
    target_t = 12
    pack = np.load(SPIKE / "artifacts" / "replay_adaptive_pack.npz")
    raw_seq = pack[seq_name]
    dmax = 65535.0
    frames = [raw_seq[i].astype(np.float64) for i in range(raw_seq.shape[0])]
    H, W = frames[0].shape

    loso = json.loads((SPIKE / "pvs_hw" / "results" / "pvs_loso_summary.json").read_text())

    # 50% budget run for real prior, adaptive scan, output, uncertainty map, and host uniform baseline
    sel50 = loso["loso_selection"]["raster_B50"]["per_heldout_seq"][seq_name]
    prof50 = rpl.make_profile("raster", 0.50)
    T50 = 0.50 * hg.dense_time(prof50, (H, W))
    cfg50 = pvs.PVSConfig(kappa=float(sel50["kappa"]), tau=float(sel50["tau"]))
    pvs50 = list(pvs.run_sequence(frames, "raster", "pvs", prof50, T50, cfg=cfg50, seed=2026, lam_offline=sel50["lam_prior"]))
    unif50 = list(pvs.run_sequence(frames, "raster", "uniform", prof50, T50, cfg=cfg50, seed=2026, lam_offline=sel50["lam_prior"]))

    # 25% budget run on same frame t=12 to illustrate real wide + narrow gap-width split visually
    sel25 = loso["loso_selection"]["raster_B25"]["per_heldout_seq"][seq_name]
    prof25 = rpl.make_profile("raster", 0.25)
    T25 = 0.25 * hg.dense_time(prof25, (H, W))
    cfg25 = pvs.PVSConfig(kappa=float(sel25["kappa"]), tau=float(sel25["tau"]))
    pvs25 = list(pvs.run_sequence(frames, "raster", "pvs", prof25, T25, cfg=cfg25, seed=2026, lam_offline=sel25["lam_prior"]))
    mw25, mn25, _, _ = routed.split_row_runs(pvs25[target_t].record.mask, routed.MAX_RUN)

    dev = torch.device("cpu")
    mdl_a0 = load_model("paper", 0, SPIKE / "side_102_pvs_vs_ayar" / "a0", dev)
    mdl_a1 = load_model("paper", 0, SPIKE / "side_102_pvs_vs_ayar" / "a1", dev)

    gt = frames[target_t]
    mask_ours = pvs50[target_t].record.mask
    mask_host = unif50[target_t].record.mask

    # Exact causal PVS bridge reconstruction from t-1 used as prior for frame t
    rec_prev = pvs50[target_t - 1].recon
    rec_ours = routed_reconstruct_a1a0w_flip4_obsres(mdl_a1, mdl_a0, gt, mask_ours, dmax, dev)["recon"]
    y_h = np.where(mask_host, 0.0, gt)
    pred_h, _ = ayar_reconstruct(mdl_a0, y_h, mask_host, dmax, dev)
    pred_h_c, _ = clip_physical(pred_h, mask_host, dmax)
    rec_host = np.where(mask_host, pred_h_c, gt)

    # Calibrated 90% half-width map (1.645 * unc) normalized by 99th percentile for clear visual contrast
    unc90 = 1.645 * pvs50[target_t].unc
    unc_vmax = float(np.percentile(unc90, 99.0)) or 1.0
    unc_norm = np.clip(unc90 / unc_vmax, 0.0, 1.0)

    return {
        "prior": rec_prev / dmax,
        "ours_in": sparse_rgb(gt / dmax, mask_ours),
        "router_map": router_rgb(mn25, mw25),
        "ours_out": rec_ours / dmax,
        "unc_map": unc_norm,
        "host_in": sparse_rgb(gt / dmax, mask_host),
        "host_out": rec_host / dmax,
    }


def add_thumb_card(fig, ax_bg, x, y, w, h, title, img, edge, face="white",
                   cmap="inferno", title_color=None, fig_w=12.0, fig_h=4.65):
    """Draw a clean rounded stage card with a short title (2-5 words) and an inset real thumbnail."""
    card = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.10",
        facecolor=face, edgecolor=edge, linewidth=1.35, zorder=2,
    )
    ax_bg.add_patch(card)
    ax_bg.text(
        x + w / 2, y + h - 0.12, title,
        ha="center", va="top", fontsize=9.0, fontweight="bold",
        color=title_color or edge, zorder=4,
    )
    # Inset axes in figure coordinates
    pad_x = 0.09
    pad_b = 0.09
    pad_t = 0.34
    ix = (x + pad_x) / fig_w
    iy = (y + pad_b) / fig_h
    iw = (w - 2 * pad_x) / fig_w
    ih = (h - pad_b - pad_t) / fig_h
    iax = fig.add_axes([ix, iy, iw, ih])
    if img.ndim == 2:
        iax.imshow(img, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")
    else:
        iax.imshow(img, aspect="auto")
    iax.set_xticks([])
    iax.set_yticks([])
    for sp in iax.spines.values():
        sp.set_edgecolor("#CBD5E1")
        sp.set_linewidth(0.7)
    return iax


def draw_arrow(ax, x0, y0, x1, y1, color=C_INK, lw=1.4, rad=0.0, ls="-"):
    arr = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>,head_length=5.0,head_width=3.2",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=6,
    )
    ax.add_patch(arr)


def main() -> None:
    thumbs = compute_real_thumbnails()

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
    })
    FW, FH = 12.0, 4.85
    fig = plt.figure(figsize=(8.6, 3.22), dpi=300)
    fig.patch.set_facecolor("white")

    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, FW)
    ax.set_ylim(0.0, FH)
    ax.axis("off")

    # ---- Panel a: Our Routed Predict-Verify-Skip pipeline ----
    ax.text(0.14, 4.68, "a", fontsize=11.0, fontweight="bold", color=C_INK, ha="left", va="center")
    ax.text(0.42, 4.68, "This method", fontsize=9.4, fontweight="bold", color=C_OURS, ha="left", va="center")

    y_top = 2.50
    h_card = 1.56
    w_card = 1.92

    # 1. Prior frame (causal PVS reconstruction of t-1)
    add_thumb_card(fig, ax, 0.14, y_top, w_card, h_card, "Prior frame", thumbs["prior"],
                   edge=C_SLATE, face="#F8FAFC", title_color=C_INK, fig_w=FW, fig_h=FH)

    # 2. Adaptive scan (Predict-Verify-Skip)
    add_thumb_card(fig, ax, 2.52, y_top, w_card, h_card, "Adaptive scan", thumbs["ours_in"],
                   edge=C_OURS, face="#F4F8FC", fig_w=FW, fig_h=FH)
    ax.text(2.52 + w_card / 2, y_top - 0.11, "Rows from prior frame",
            ha="center", va="top", fontsize=8.8, color=C_OURS, fontweight="bold")

    # 3. Gap-width router (25% mask shown so both widths appear)
    add_thumb_card(fig, ax, 4.90, y_top, w_card, h_card, "Router, 25% scan", thumbs["router_map"],
                   edge=C_OURS, face="#F4F8FC", fig_w=FW, fig_h=FH)
    ax.add_patch(Rectangle((4.86, y_top - 0.24), 0.16, 0.12, facecolor=C_OURS, edgecolor="none"))
    ax.text(5.07, y_top - 0.18, "Network", ha="left", va="center", fontsize=8.8, color=C_INK)
    ax.add_patch(Rectangle((5.96, y_top - 0.24), 0.16, 0.12, facecolor=C_PVS, edgecolor="none"))
    ax.text(6.17, y_top - 0.18, "Biharmonic", ha="left", va="center", fontsize=8.8, color=C_INK)

    # 4. Reconstructed scan
    add_thumb_card(fig, ax, 7.28, y_top, w_card, h_card, "Reconstruction", thumbs["ours_out"],
                   edge=C_OURS, face="#F4F8FC", fig_w=FW, fig_h=FH)

    # 5. Uncertainty map (90% conformal on PVS bridge filler)
    add_thumb_card(fig, ax, 9.86, y_top, w_card, h_card, "90% error bounds", thumbs["unc_map"],
                   edge=C_UQ, face="#EFFAF5", cmap="viridis", fig_w=FW, fig_h=FH)
    ax.text(9.86 + w_card / 2, y_top - 0.11, "Spatial filler",
            ha="center", va="top", fontsize=8.8, color=C_UQ, fontweight="bold")

    # Clean horizontal arrows between main reconstruction stages
    ym = y_top + h_card / 2
    draw_arrow(ax, 2.09, ym, 2.49, ym, color=C_INK)
    draw_arrow(ax, 4.47, ym, 4.87, ym, color=C_INK)
    draw_arrow(ax, 6.85, ym, 7.25, ym, color=C_INK)

    # Orthogonal green branch from Adaptive scan -> 90% error map (PVS bridge UQ, not routed CNN)
    x_src = 2.52 + w_card / 2
    x_dst = 9.86 + w_card / 2
    y_branch = 1.98
    ax.plot([x_src, x_src, x_dst], [y_top - 0.33, y_branch, y_branch], color=C_UQ, lw=1.35, zorder=5)
    draw_arrow(ax, x_dst, y_branch, x_dst, y_top - 0.30, color=C_UQ, lw=1.35)
    ax.text(8.24, y_branch + 0.06, "From verification lines", ha="center", va="bottom",
            fontsize=8.8, color=C_UQ, style="italic",
            bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none"), zorder=6)

    # Causal feedback arrow from Adaptive scan (PVS bridge recon) back to Prior frame
    draw_arrow(ax, 2.52 + w_card / 2, y_top + h_card + 0.04, 0.14 + w_card / 2, y_top + h_card + 0.04,
               color=C_OURS, lw=1.25, rad=0.17, ls="--")
    ax.text(2.48, 4.44, "Next frame prior", ha="center", va="center",
            fontsize=8.8, color=C_OURS, style="italic",
            bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none"), zorder=7)

    # Subtle separator line between Panel a and Panel b
    ax.plot([0.14, 11.86], [1.84, 1.84], color="#E2E8F0", lw=1.0, zorder=1)

    # ---- Panel b: Closest host-group baseline (Ayar et al., 2025) ----
    ax.text(0.14, 1.65, "b", fontsize=11.0, fontweight="bold", color=C_INK, ha="left", va="center")
    ax.text(0.42, 1.65, "Baseline: Ayar et al. (2025)", fontsize=9.2, fontweight="bold", color=C_HOST, ha="left", va="center")

    y_bot = 0.14
    h_bot = 1.32

    # Subtle vermilion container spanning Panel b cards
    host_band = FancyBboxPatch(
        (2.38, y_bot - 0.06), 9.52, h_bot + 0.12,
        boxstyle="round,pad=0.02,rounding_size=0.12",
        facecolor="#FFF8F5", edgecolor="#F3B299", linewidth=1.0, zorder=1,
    )
    ax.add_patch(host_band)

    # Host 1: Predefined mask (aligned under Adaptive scan)
    add_thumb_card(fig, ax, 2.52, y_bot, w_card, h_bot, "Predefined mask", thumbs["host_in"],
                   edge=C_HOST, face="white", fig_w=FW, fig_h=FH)

    # Host 2: Single Partial-CNN (compact clean pill aligned under Gap-width router)
    pill = FancyBboxPatch(
        (4.90, y_bot + 0.34), 1.92, 0.64,
        boxstyle="round,pad=0.02,rounding_size=0.10",
        facecolor="white", edgecolor=C_HOST, linewidth=1.35, zorder=3,
    )
    ax.add_patch(pill)
    ax.text(5.86, y_bot + 0.66, "One network", ha="center", va="center",
            fontsize=9.0, fontweight="bold", color=C_HOST, zorder=4)

    # Host 3: Point output (aligned under Reconstructed scan)
    add_thumb_card(fig, ax, 7.28, y_bot, w_card, h_bot, "Point output", thumbs["host_out"],
                   edge=C_HOST, face="white", fig_w=FW, fig_h=FH)

    # Host 4: No error map (clean dashed box aligned under 90% error map)
    no_uq = FancyBboxPatch(
        (9.86, y_bot + 0.34), w_card, 0.64,
        boxstyle="round,pad=0.02,rounding_size=0.10",
        facecolor="white", edgecolor="#F3B299", linewidth=1.2, linestyle="--", zorder=3,
    )
    ax.add_patch(no_uq)
    ax.text(9.86 + w_card / 2, y_bot + 0.66, "No error bounds", ha="center", va="center",
            fontsize=8.8, color=C_MUTED, style="italic", zorder=4)

    # Host arrows
    yb_m = y_bot + h_bot / 2
    draw_arrow(ax, 4.47, yb_m, 4.87, yb_m, color=C_HOST)
    draw_arrow(ax, 6.85, yb_m, 7.25, yb_m, color=C_HOST)

    # Left label inside Panel b
    ax.text(1.18, yb_m, "No online\nadaptation", ha="center", va="center",
            fontsize=8.8, color=C_MUTED, style="italic")

    check_print_size(fig, OUT.name)
    fig.savefig(OUT, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Wrote {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
