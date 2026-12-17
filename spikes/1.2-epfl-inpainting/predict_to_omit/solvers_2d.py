#!/usr/bin/env python3
"""
Fast-Physics 2D Sparse Reconstructors & Fair Frozen PConv-UNet-Unc V2 Wrapper
for Predict-to-Omit 2D Hopping-Mode SICM.

Strictly self-contained inside `predict_to_omit/`; imports frozen `a38a04c` modules
read-only without modifying any existing file or weight checkpoint.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Tuple

import numpy as np
from scipy import sparse
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.sparse.linalg import spsolve

PARENT_DIR = Path(__file__).resolve().parent.parent
if str(PARENT_DIR) not in sys.path:
    sys.path.insert(0, str(PARENT_DIR))

from kalman_rts import detect_outlier_rows_2d
from method import pconv_reconstruct
from pconv_model import PConvUNetUnc, pconv_reconstruct_2d

_LAPLACIAN_CACHE: dict[tuple[int, int], sparse.csc_matrix] = {}


def _get_neumann_laplacian(H: int, W: int) -> sparse.csc_matrix:
    """Build and cache the 5-point discrete graph Laplacian L with natural Neumann BCs."""
    key = (H, W)
    if key not in _LAPLACIAN_CACHE:
        N = H * W
        idx = np.arange(N, dtype=np.int32).reshape(H, W)
        u1, v1 = idx[:-1, :].ravel(), idx[1:, :].ravel()
        u2, v2 = idx[:, :-1].ravel(), idx[:, 1:].ravel()
        rows = np.concatenate([u1, v1, u1, v1, u2, v2, u2, v2])
        cols = np.concatenate([v1, u1, u1, v1, v2, u2, u2, v2])
        ones1 = np.ones(u1.size, dtype=np.float64)
        ones2 = np.ones(u2.size, dtype=np.float64)
        vals = np.concatenate([-ones1, -ones1, ones1, ones1, -ones2, -ones2, ones2, ones2])
        _LAPLACIAN_CACHE[key] = sparse.coo_matrix((vals, (rows, cols)), shape=(N, N)).tocsc()
    return _LAPLACIAN_CACHE[key]


def solve_gated_harmonic_2d(
    damaged: np.ndarray,
    mask: np.ndarray,
    gate_outliers: bool = True,
) -> np.ndarray:
    """Fast exact 2D sparse Harmonic PDE solver (L u = 0 with Dirichlet BCs on observed pixels).

    - Works uniformly across arbitrary 1D row masks AND irregular 2D point-hop masks.
    - When `gate_outliers=True`, applies the Val-fitted `detect_outlier_rows_2d` gate
      (triggers only when full rows are observed, protecting 1D row scans from scan-line
      glitches while leaving sparse 2D masks unaffected).
    - Strictly preserves measured-pixel fidelity on `~mask` and zero ground-truth leakage.
    """
    ch = np.asarray(damaged, dtype=np.float64)
    if ch.ndim == 3:
        ch = ch.mean(axis=-1)
    m = np.asarray(mask, dtype=bool)
    obs = ~m
    if not obs.any():
        return np.zeros_like(ch, dtype=np.float64)
    if not m.any():
        return ch.copy()

    eff_mask = m
    if gate_outliers:
        gated = detect_outlier_rows_2d(ch, m)
        if gated.any():
            cand = m | gated[:, None]
            if (~cand).any():
                eff_mask = cand

    eff_obs = ~eff_mask
    H, W = ch.shape
    L = _get_neumann_laplacian(H, W)
    obs_f = eff_obs.ravel()
    miss_f = ~obs_f
    y = np.where(obs_f, ch.ravel(), 0.0)

    lo = float(y[obs_f].min())
    hi = float(y[obs_f].max())
    if hi <= lo:
        rec = np.full((H, W), lo, dtype=np.float64)
        rec[obs] = ch[obs]
        return rec

    A_mm = L[miss_f][:, miss_f].tocsc()
    rhs = -(L[miss_f][:, obs_f] @ y[obs_f])
    x_m = spsolve(A_mm, rhs)

    rec = y.copy()
    rec[miss_f] = np.clip(x_m, lo, hi)
    rec = rec.reshape(H, W)
    rec[obs] = ch[obs]
    return rec


def fast_physics_uncertainty_2d(rec: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Zero-leakage physics-based local uncertainty proxy for any 2D sparse reconstruction.

    Combines local surface slope |grad rec|, discrete curvature |d2 rec|, and sqrt(EDT)
    distance to nearest observed pixel, plus a tiny observed-scale noise floor.
    Strictly 0.0 on observed pixels (~mask).
    """
    r = np.asarray(rec, dtype=np.float64)
    m = np.asarray(mask, dtype=bool)
    obs = ~m
    gy, gx = np.gradient(r)
    grad = gaussian_filter(np.hypot(gy, gx), sigma=1.0)
    d2y = np.zeros_like(r)
    d2x = np.zeros_like(r)
    if r.shape[0] >= 3:
        d2y[1:-1] = np.abs(r[2:] - 2.0 * r[1:-1] + r[:-2])
    if r.shape[1] >= 3:
        d2x[:, 1:-1] = np.abs(r[:, 2:] - 2.0 * r[:, 1:-1] + r[:, :-2])
    curv = gaussian_filter(np.hypot(d2y, d2x), sigma=1.0)
    dist = distance_transform_edt(m)
    obs_std = float(np.std(r[obs])) if obs.any() else 1.0
    floor = 0.002 * max(obs_std, 1e-12)
    u = (0.55 * grad + 0.45 * curv) * np.sqrt(np.maximum(dist, 0.25)) + floor
    u[obs] = 0.0
    return u


def is_full_row_mask(mask: np.ndarray) -> bool:
    """Deterministically detect whether a mask is strictly 1D row-wise (zero GT access)."""
    row_miss = np.asarray(mask, dtype=bool).mean(axis=1)
    return bool(np.all((row_miss < 1e-9) | (row_miss > 1.0 - 1e-9)))


def reconstruct_fast_physics_2d(
    damaged: np.ndarray,
    mask: np.ndarray,
    gate_outliers: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Unified fast-physics 2D reconstruction + uncertainty proxy."""
    rec = solve_gated_harmonic_2d(damaged, mask, gate_outliers=gate_outliers)
    unc = fast_physics_uncertainty_2d(rec, mask)
    return rec, unc


def reconstruct_pconv_v2_fair(
    damaged: np.ndarray,
    mask: np.ndarray,
    model: PConvUNetUnc,
    sigma_cal_factor: float = 1.0,
    device: str = "cpu",
    tta: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fair frozen `PConv-UNet-Unc` V2 wrapper (untouched `weights/pconv_unet_unc_best.pt`).

    - For 1D full-row masks (`uniform_1d_row`, `single_sweep_hybrid`), calls the exact
      audited `a38a04c` `pconv_reconstruct` with Kalman-RTS prior + outlier-row gating.
    - For 2D sparse point masks (`uniform_2d_grid`, Mode 1, Mode 2), supplies the 2D
      Harmonic PDE prior via `rts_out=(rec_harm, std_harm)` because 1D Kalman-RTS cannot
      bridge empty rows+columns; evaluates the frozen 1D-trained PConv-V2 weights directly.
    """
    dmg = np.where(mask, 0.0, np.asarray(damaged, dtype=np.float64))
    if is_full_row_mask(mask):
        rec, std = pconv_reconstruct(
            dmg,
            mask,
            model=model,
            sigma_cal_factor=sigma_cal_factor,
            device=device,
            tta=tta,
            gate_outliers=True,
        )
        return rec.astype(np.float64), std.astype(np.float64)

    rec_prior, std_prior = reconstruct_fast_physics_2d(dmg, mask, gate_outliers=False)
    rec, std = pconv_reconstruct_2d(
        model=model,
        ch=dmg,
        mask=mask,
        device=device,
        sigma_cal_factor=sigma_cal_factor,
        tta=tta,
        rts_out=(rec_prior, std_prior),
    )
    return rec.astype(np.float64), std.astype(np.float64)
