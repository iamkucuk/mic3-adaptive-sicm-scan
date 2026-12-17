#!/usr/bin/env python3
"""
models_102b.py - Minimal shared helper subset ported verbatim from commit `fb0f080`
(branch `side-102-b-ayar-pconv`) for `side_102b/ayar_faithful/` only.

Includes only the shared utilities and Liu et al. (2018) partial-convolution layer
(`PConv2dLiu2018`) imported by `ayar_faithful/{model,train,eval}_ayar_faithful.py`.
The 1.2-B candidate model (`BihDRUNet` / `bih_drunet_10recipe`) and other side-study
1.2-B architectures are intentionally excluded from `pvs-hw-102-ayar-rows`.
"""
from __future__ import annotations

import hashlib
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt, gaussian_filter

SIG_MAX = 0.2


# --------------------------------------------------------------------------- fail-loud validation

def validate_2d_inputs(ch: np.ndarray, mask: np.ndarray, strict_zero_var: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """Fail-loud validation for 2D single-channel reconstruction inputs."""
    ch = np.asarray(ch, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    if ch.ndim != 2 or mask.ndim != 2 or ch.shape != mask.shape:
        raise ValueError(f"Shape mismatch: ch={ch.shape}, mask={mask.shape}")
    obs = ~mask
    if not obs.any():
        raise ValueError("Input mask hides 100% of pixels (all-masked input)")
    if not np.isfinite(ch[obs]).all():
        n_bad = int((~np.isfinite(ch[obs])).sum())
        raise ValueError(f"Non-finite observed pixels detected ({n_bad} pixel(s))")
    if strict_zero_var and float(np.ptp(ch[obs])) <= 0.0:
        raise ValueError("Zero-variance observed pixels detected (constant input)")
    return ch, mask


def clip_physical(arr: np.ndarray, mask: np.ndarray, dtype_max: float) -> Tuple[np.ndarray, int]:
    """Bound predictions strictly to physical sensor dtype [0, dtype_max] (NO [obs_lo, obs_hi] clip)."""
    if not np.isfinite(arr).all():
        raise ValueError("Non-finite prediction encountered before physical dtype clipping")
    pre = arr[mask]
    n_clip = int(((pre < 0.0) | (pre > dtype_max)).sum())
    out = arr.copy()
    out[mask] = np.clip(pre, 0.0, dtype_max)
    return out, n_clip


def state_dict_sha256(sd: dict) -> str:
    h = hashlib.sha256()
    for k, v in sorted(sd.items()):
        h.update(k.encode("utf-8"))
        h.update(v.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()


# --------------------------------------------------------------------------- classical CPU helpers

ISOLATED_PIXEL_RULE = "raise"


def _isolated_pixel_rule(rec: np.ndarray, ch: np.ndarray, obs: np.ndarray) -> np.ndarray:
    n_left = int(np.isnan(rec).sum())
    if ISOLATED_PIXEL_RULE == "observed_mean":
        return np.where(np.isnan(rec), float(np.mean(ch[obs])), rec)
    if ISOLATED_PIXEL_RULE == "raise":
        raise ValueError(f"{n_left} masked pixel(s) have no observed pixel in their row or column (no mean-fill fallback)")
    raise ValueError(f"unknown ISOLATED_PIXEL_RULE {ISOLATED_PIXEL_RULE!r}")


def linear_2d(ch: np.ndarray, mask: np.ndarray, strict_zero_var: bool = True) -> np.ndarray:
    ch, mask = validate_2d_inputs(ch, mask, strict_zero_var=strict_zero_var)
    H, W = ch.shape
    obs = ~mask
    xs = np.arange(H, dtype=np.float64)
    rec = ch.copy()
    for c in range(W):
        m = mask[:, c]
        if not m.any():
            continue
        o = obs[:, c]
        if o.any():
            rec[m, c] = np.interp(xs[m], xs[o], ch[o, c])
        else:
            rec[m, c] = np.nan
    if np.isnan(rec).any():
        xs_h = np.arange(W, dtype=np.float64)
        for r in range(H):
            m = np.isnan(rec[r])
            if not m.any():
                continue
            o = obs[r]
            if o.any():
                rec[r, m] = np.interp(xs_h[m], xs_h[o], ch[r, o])
    if np.isnan(rec).any():
        rec = _isolated_pixel_rule(rec, ch, obs)
    rec[obs] = ch[obs]
    return rec


def biharmonic_2d(ch: np.ndarray, mask: np.ndarray, strict_zero_var: bool = True) -> np.ndarray:
    from skimage.restoration import inpaint_biharmonic
    ch, mask = validate_2d_inputs(ch, mask, strict_zero_var=strict_zero_var)
    obs = ~mask
    if not mask.any():
        return ch.copy()
    y_in = np.where(mask, 0.0, ch)
    rec = inpaint_biharmonic(y_in, mask).astype(np.float64)
    rec[obs] = ch[obs]
    return rec


def local_heteroscedastic_unc(ch: np.ndarray, mask: np.ndarray, rec: np.ndarray, ref_lin: np.ndarray) -> np.ndarray:
    """Intrinsic local heteroscedastic uncertainty proxy (identical formula to `_biharmonic_unc`)."""
    obs = ~mask
    dist = distance_transform_edt(mask)
    gy, gx = np.gradient(rec)
    grad_mag = gaussian_filter(np.hypot(gy, gx), sigma=1.1)
    dis = np.abs(rec - ref_lin)
    obs_std = float(np.std(ch[obs]))
    if obs_std <= 0.0:
        raise ValueError("local_heteroscedastic_unc: zero-variance observed pixels (no `or 1.0` fallback)")
    floor = 0.005 * obs_std
    u = np.sqrt((1.0 * dis) ** 2 + (0.55 * grad_mag * np.sqrt(np.maximum(dist, 0.25))) ** 2 + floor ** 2)
    u[obs] = 0.0
    return u


# --------------------------------------------------------------------------- Liu et al. (2018) Partial Convolution

class PConv2dLiu2018(nn.Module):
    """Exact Liu et al. (ECCV 2018) multi-channel mask-renormalized Partial Convolution."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.slide_winsize = float(in_channels * kernel_size * kernel_size)
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=False,
        )
        if bias:
            self.bias = nn.Parameter(torch.zeros(1, out_channels, 1, 1))
        else:
            self.register_parameter("bias", None)
        self.register_buffer(
            "weight_mask_updater",
            torch.ones(1, in_channels, kernel_size, kernel_size, dtype=torch.float32),
            persistent=False,
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: (B, C_in, H, W), mask: (B, C_in, H, W) with 1=valid, 0=missing
        with torch.no_grad():
            m_f32 = mask.float()
            mask_sum = F.conv2d(
                m_f32,
                self.weight_mask_updater.to(device=mask.device),
                stride=self.stride,
                padding=self.padding,
            )
            valid_1ch = (mask_sum > 0.0).float()
            ratio = torch.where(
                mask_sum > 0.0,
                self.slide_winsize / mask_sum.clamp(min=1e-6),
                torch.zeros_like(mask_sum),
            )
            out_mask = valid_1ch.expand(-1, self.out_channels, -1, -1)

        out = self.conv(x * mask.to(dtype=x.dtype)) * ratio.to(dtype=x.dtype)
        if self.bias is not None:
            out = out + self.bias * valid_1ch.to(dtype=x.dtype)
        return out, out_mask
