#!/usr/bin/env python3
"""
Exact evaluation metrics (matching official starter_kit/evaluate.py to machine precision)
plus statistical inference utilities: paired per-image bootstrap 95% confidence intervals,
win/tie/loss counts, and per-image 90% coverage distribution diagnostics.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.stats import wasserstein_distance
from skimage.metrics import structural_similarity


def _channels_last(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    if a.ndim == 3 and a.shape[0] < a.shape[-1] and a.shape[-1] > 4:
        a = np.moveaxis(a, 0, -1)
    return a


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.ravel(a), np.ravel(b)
    if a.size < 2:
        return float("nan")
    sa, sb = a.std(), b.std()
    if sa == 0 and sb == 0:
        return 1.0 if np.allclose(a, b) else 0.0
    if sa == 0 or sb == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _gray(a: np.ndarray) -> np.ndarray:
    return a.mean(axis=-1) if a.ndim == 3 else a


def _radial_psd(img: np.ndarray) -> np.ndarray:
    f = np.fft.fftshift(np.fft.fft2(img - img.mean()))
    p = np.abs(f) ** 2
    H, W = img.shape
    y, x = np.indices((H, W))
    r = np.hypot(y - H // 2, x - W // 2).astype(int)
    n = min(H, W) // 2
    sums = np.bincount(r.ravel(), p.ravel(), minlength=n + 1)[1:n]
    counts = np.bincount(r.ravel(), minlength=n + 1)[1:n]
    return sums / np.maximum(counts, 1)


def _spectrum_error(gt2d: np.ndarray, rec2d: np.ndarray) -> float:
    a, b = _radial_psd(gt2d), _radial_psd(rec2d)
    eps = 1e-12 * max(float(a.max()), 1e-30)
    return float(np.mean(np.abs(np.log10(a + eps) - np.log10(b + eps))))


def compute_metrics(
    gt: np.ndarray,
    recon: np.ndarray,
    mask: np.ndarray | None = None,
    uncertainty: np.ndarray | None = None,
    data_range: float | None = None,
) -> dict[str, float]:
    """Exact replica of official starter_kit/evaluate.py `compute_metrics`."""
    gt, recon = _channels_last(gt), _channels_last(recon)
    if gt.shape != recon.shape:
        raise ValueError(f"shape mismatch: ground truth {gt.shape} vs reconstruction {recon.shape}")
    if np.isnan(recon).any():
        raise ValueError("reconstruction contains NaN: fill every missing pixel")
    H, W = gt.shape[:2]
    if mask is None:
        mask = np.ones((H, W), bool)
    mask = np.asarray(mask, bool)
    if mask.shape != (H, W):
        raise ValueError(f"mask shape {mask.shape} does not match image {(H, W)}")
    if data_range is None:
        data_range = float(np.nanmax(gt) - np.nanmin(gt)) or 1.0

    multichannel = gt.ndim == 3
    _, ssim_map = structural_similarity(
        gt,
        recon,
        data_range=data_range,
        full=True,
        channel_axis=-1 if multichannel else None,
    )
    if multichannel:
        ssim_map = ssim_map.mean(axis=-1)

    def block(sel: np.ndarray, prefix: str, extra: bool = False) -> dict[str, float]:
        g, r = gt[sel], recon[sel]
        keys = ["MSE", "PSNR", "SSIM", "Pearson"] + (["MAE", "NRMSE", "max_error"] if extra else [])
        if g.size == 0:
            return {f"{prefix}{k}": float("nan") for k in keys}
        d = g - r
        mse = float(np.mean(d ** 2))
        psnr = float("inf") if mse == 0 else float(10.0 * np.log10(data_range ** 2 / mse))
        pearson = _corr(g, r)
        res = {
            f"{prefix}MSE": mse,
            f"{prefix}PSNR": psnr,
            f"{prefix}SSIM": float(ssim_map[sel].mean()),
            f"{prefix}Pearson": pearson,
        }
        if extra:
            res[f"{prefix}MAE"] = float(np.mean(np.abs(d)))
            res[f"{prefix}NRMSE"] = float(np.sqrt(mse) / data_range)
            res[f"{prefix}max_error"] = float(np.max(np.abs(d)))
        return res

    out: dict[str, float] = {"missing_fraction": float(mask.mean())}
    out.update(block(mask, "", extra=True))
    out.update(block(np.ones_like(mask), "full_"))

    g2, r2 = _gray(gt), _gray(recon)
    gg = np.hypot(*np.gradient(g2))
    gr = np.hypot(*np.gradient(r2))
    out["gradient_Pearson"] = _corr(gg[mask], gr[mask])
    out["distribution_distance"] = (
        float(wasserstein_distance(gt[mask].ravel(), recon[mask].ravel()) / data_range)
        if mask.any()
        else float("nan")
    )
    out["spectrum_error"] = _spectrum_error(g2, r2)

    if uncertainty is not None:
        u = _channels_last(uncertainty)
        if u.ndim == 3:
            u = u.mean(axis=-1)
        err = np.abs(gt - recon)
        if err.ndim == 3:
            err = err.mean(axis=-1)
        if u.shape != (H, W):
            raise ValueError(f"uncertainty shape {u.shape} does not match image {(H, W)}")
        uu, ee = u[mask], err[mask]
        out["uncertainty_vs_error_Pearson"] = _corr(uu, ee)
        out["coverage_90"] = float(np.mean(ee <= 1.645 * uu)) if uu.size else float("nan")
    return out


def compute_psnr_excl_top_rows(
    gt: np.ndarray,
    recon: np.ndarray,
    mask: np.ndarray,
    n_top: int = 4,
    data_range: float | None = None,
) -> float:
    """Missing-pixel PSNR excluding the top `n_top` rows (0..n_top-1) for dual boundary reporting."""
    gt, recon = _channels_last(gt), _channels_last(recon)
    mask = np.asarray(mask, bool)
    if data_range is None:
        data_range = float(np.nanmax(gt) - np.nanmin(gt)) or 1.0
    sel = mask.copy()
    sel[: min(n_top, sel.shape[0]), :] = False
    if not sel.any():
        return float("nan")
    d = gt[sel] - recon[sel]
    mse = float(np.mean(d ** 2))
    return float("inf") if mse == 0 else float(10.0 * np.log10(data_range ** 2 / mse))


def paired_bootstrap_ci(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    n_boot: int = 5000,
    seed: int = 42,
    higher_is_better: bool = True,
) -> dict[str, float | int]:
    """Paired bootstrap 95% CI for mean(vals_a - vals_b) plus win/loss/tie counts."""
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("vals_a and vals_b must have equal non-zero length")
    diff = a - b
    n = diff.size
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    if higher_is_better:
        wins = int(np.sum(diff > 1e-12))
        losses = int(np.sum(diff < -1e-12))
    else:
        wins = int(np.sum(diff < -1e-12))
        losses = int(np.sum(diff > 1e-12))
    ties = int(n - wins - losses)
    return {
        "mean_diff": float(diff.mean()),
        "median_diff": float(np.median(diff)),
        "ci95_lo": float(ci_lo),
        "ci95_hi": float(ci_hi),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "n": int(n),
    }


def clustered_bootstrap_ci(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    clusters: Sequence[str],
    n_boot: int = 5000,
    seed: int = 42,
    higher_is_better: bool = True,
) -> dict[str, float | int]:
    """Cluster-resampled paired bootstrap 95% CI for mean(vals_a - vals_b).

    Resamples whole clusters (e.g., images or acquisition sequences) with replacement
    to account for within-image (5 masks/img) and within-sequence temporal correlation.
    """
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    cl = list(clusters)
    if a.shape != b.shape or a.size == 0 or len(cl) != a.size:
        raise ValueError("vals_a, vals_b, and clusters must have equal non-zero length")
    diff = a - b
    n = diff.size

    uniq = sorted(set(cl))
    g_count = len(uniq)
    c_sums = np.zeros(g_count, dtype=np.float64)
    c_lens = np.zeros(g_count, dtype=np.float64)
    idx_map = {u: i for i, u in enumerate(uniq)}
    for val, c_name in zip(diff, cl):
        gi = idx_map[c_name]
        c_sums[gi] += val
        c_lens[gi] += 1.0

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, g_count, size=(n_boot, g_count))
    boot_means = c_sums[draws].sum(axis=1) / c_lens[draws].sum(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])

    if higher_is_better:
        wins = int(np.sum(diff > 1e-12))
        losses = int(np.sum(diff < -1e-12))
    else:
        wins = int(np.sum(diff < -1e-12))
        losses = int(np.sum(diff > 1e-12))
    ties = int(n - wins - losses)
    return {
        "mean_diff": float(diff.mean()),
        "median_diff": float(np.median(diff)),
        "ci95_lo": float(ci_lo),
        "ci95_hi": float(ci_hi),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "n": int(n),
        "n_clusters": int(g_count),
    }


def coverage_summary(covs: Sequence[float]) -> dict[str, float | int | dict[str, int]]:
    """Per-image 90% coverage distribution summary (min, p05, p10, median, p90, max,
    image-level >=0.90 pass rate, and histogram bins)."""
    c = np.asarray(covs, dtype=np.float64)
    c = c[np.isfinite(c)]
    edges = [0.0, 0.70, 0.80, 0.85, 0.90, 0.95, 1.0001]
    labels = ["<0.70", "0.70-0.80", "0.80-0.85", "0.85-0.90", "0.90-0.95", "0.95-1.00"]
    counts, _ = np.histogram(c, bins=edges)
    n_ge_90 = int(np.sum(c >= 0.90 - 1e-12))
    return {
        "n": int(c.size),
        "mean": float(np.mean(c)),
        "mae_from_90": float(np.mean(np.abs(c - 0.90))),
        "frac_ge_90": float(n_ge_90 / max(c.size, 1)),
        "n_ge_90": n_ge_90,
        "min": float(np.min(c)),
        "p05": float(np.percentile(c, 5)),
        "p10": float(np.percentile(c, 10)),
        "median": float(np.median(c)),
        "p90": float(np.percentile(c, 90)),
        "max": float(np.max(c)),
        "histogram": {lbl: int(cnt) for lbl, cnt in zip(labels, counts)},
    }
