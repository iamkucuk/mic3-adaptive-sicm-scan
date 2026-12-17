#!/usr/bin/env python3
"""
eval_102b.py - Minimal shared helper subset ported verbatim from commit `fb0f080`
(branch `side-102-b-ayar-pconv`) for `side_102b/ayar_faithful/` only.

Includes only the shared evaluation utilities imported by
`ayar_faithful/{train,eval}_ayar_faithful.py`. The 1.2-B candidate runner
(`bih_drunet_10recipe` et al.) is intentionally excluded from `pvs-hw-102-ayar-rows`.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import tifffile
from PIL import Image

Z90 = 1.645


def load_gt_and_dtype_max(path: Path) -> tuple[np.ndarray, float]:
    raw = tifffile.imread(path) if path.suffix.lower() in (".tif", ".tiff") else np.asarray(Image.open(path))
    dtype_max = 255.0 if raw.dtype == np.uint8 else 65535.0
    gt = raw[..., 0].astype(np.float64) if raw.ndim == 3 else raw.astype(np.float64)
    return gt, dtype_max


def steep_edge_metrics(gt: np.ndarray, rec: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    """MAE and P95 error on the steepest-10% GT gradient pixels inside `mask`, in % of GT frame range."""
    if not mask.any():
        return 0.0, 0.0
    gy, gx = np.gradient(gt)
    gmag = np.hypot(gy, gx)
    gm = gmag[mask]
    thr = float(np.quantile(gm, 0.90))
    sel = gm >= thr
    err = np.abs(gt[mask][sel] - rec[mask][sel])
    gt_rng = float(np.max(gt) - np.min(gt))
    if gt_rng <= 0.0:
        raise ValueError("steep_edge_metrics: constant ground-truth frame (no `or 1.0` fallback)")
    mae_pct = 100.0 * float(np.mean(err)) / gt_rng
    p95_pct = 100.0 * float(np.quantile(err, 0.95)) / gt_rng
    return mae_pct, p95_pct


def sample_cal_ratios(gt: np.ndarray, rec: np.ndarray, u_map: np.ndarray, mask: np.ndarray, rng: float) -> np.ndarray:
    if not mask.any():
        return np.array([], dtype=np.float32)
    denom = np.maximum(u_map[mask], 1e-6 * rng)
    r = np.abs(gt[mask] - rec[mask]) / denom
    step = max(1, r.size // 400)
    return r[::step].astype(np.float32)


def save_recon(arr: np.ndarray, path: Path, is_rgb: bool) -> None:
    if is_rgb:
        np.save(path, np.stack([arr] * 3, axis=-1))
    else:
        np.save(path, arr)
