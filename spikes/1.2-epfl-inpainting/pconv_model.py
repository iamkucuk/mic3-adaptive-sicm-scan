#!/usr/bin/env python3
"""
Physics-Informed Probabilistic Partial-CNN (`PConvUNetUnc`) for Challenge 1.2
(Fill the Gaps, EPFL).

Directly builds on Zahra Ayar et al., *Small Methods* 2025 (DOI: 10.1002/smtd.202501080)
and Liu et al. (ECCV 2018) mask-renormalized Partial Convolutions, extended with:
  1. Physics-informed Kalman-RTS slow-scan prior conditioning (mean + analytical std + EDT).
  2. Dual heteroscedastic probabilistic output heads (residual height `mu` + per-pixel
     Laplace scale `sigma`) trained with heteroscedastic NLL + L1/L2 + Sobel edge + 2D FFT
     spectral loss.
  3. Bottleneck/decoder spatial Dropout2d enabling MC-Dropout epistemic spread comparison.
  4. Arbitrary-resolution reflect-pad inference with exact observed-pixel fidelity.
"""
from __future__ import annotations

import math
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt

from kalman_rts import kalman_rts_reconstruct_2d


class PartialConv2d(nn.Module):
    """Mask-renormalized 2D Partial Convolution (Liu et al. 2018; Ayar et al. 2025)."""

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
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.window_size = float(kernel_size * kernel_size)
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
            "mask_kernel",
            torch.ones(1, 1, kernel_size, kernel_size),
            persistent=False,
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # mask: (B, 1, H, W) with 1.0 = valid/observed, 0.0 = missing
        with torch.no_grad():
            mask_sum = F.conv2d(
                mask,
                self.mask_kernel.to(dtype=mask.dtype, device=mask.device),
                stride=self.stride,
                padding=self.padding,
            )
            valid = (mask_sum > 0.0).to(dtype=x.dtype)
            ratio = torch.where(
                mask_sum > 0.0,
                self.window_size / mask_sum.clamp(min=1e-6),
                torch.zeros_like(mask_sum),
            ).to(dtype=x.dtype)

        out = self.conv(x * mask.to(dtype=x.dtype)) * ratio
        if self.bias is not None:
            out = out + self.bias * valid
        return out, valid


class ChannelSE(nn.Module):
    """Lightweight Squeeze-and-Excitation channel attention."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        mid = max(8, channels // reduction)
        self.fc1 = nn.Conv2d(channels, mid, 1)
        self.fc2 = nn.Conv2d(mid, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = F.adaptive_avg_pool2d(x, 1)
        w = torch.sigmoid(self.fc2(F.silu(self.fc1(w))))
        return x * w


class ResBlock(nn.Module):
    """GroupNorm + SiLU residual block with optional Dropout2d and SE attention."""

    def __init__(self, channels: int, dropout: float = 0.0, use_se: bool = True) -> None:
        super().__init__()
        groups = min(8, channels)
        while channels % groups != 0:
            groups -= 1
        self.norm1 = nn.GroupNorm(groups, channels)
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(groups, channels)
        self.drop = nn.Dropout2d(dropout) if dropout > 0.0 else nn.Identity()
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.se = ChannelSE(channels) if use_se else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(self.drop(F.silu(self.norm2(h))))
        return x + self.se(h)


class PConvUNetUnc(nn.Module):
    """Physics-Informed Probabilistic Partial-CNN U-Net (`PConv-UNet-Unc`).

    Inputs:
      x_masked : (B, 1, H, W) observed pixels normalized to [0, 1], 0 where missing.
      obs_mask : (B, 1, H, W) binary validity mask (1 = observed, 0 = missing).
      prior    : (B, 4, H, W) dense physics prior [rts_mu_norm, rts_std_norm, obs_mask, edt_norm].

    Outputs:
      mu_norm     : (B, 1, H, W) predicted height in normalized [0, 1] scale.
      scale_norm  : (B, 1, H, W) predicted positive per-pixel Laplace uncertainty scale b_norm.
    """

    def __init__(self, base_ch: int = 36, dropout: float = 0.10) -> None:
        super().__init__()
        c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 4, base_ch * 8

        # Level 1: PartialConv stream + Physics-Prior dense stream
        self.pconv1 = PartialConv2d(1, c1, kernel_size=5, stride=1, padding=2)
        self.prior_stem = nn.Sequential(
            nn.Conv2d(4, c1, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(c1, c1, kernel_size=3, padding=1),
        )
        self.fuse1 = nn.Conv2d(c1 * 2, c1, kernel_size=1)
        self.enc1 = ResBlock(c1)

        # Level 2..4: Mask-propagating PartialConv downsampling + ResBlocks
        self.pconv2 = PartialConv2d(c1, c2, kernel_size=3, stride=2, padding=1)
        self.enc2 = ResBlock(c2)

        self.pconv3 = PartialConv2d(c2, c3, kernel_size=3, stride=2, padding=1)
        self.enc3 = ResBlock(c3)

        self.pconv4 = PartialConv2d(c3, c4, kernel_size=3, stride=2, padding=1)
        self.enc4 = ResBlock(c4, dropout=dropout * 0.5)

        # Bottleneck (H/16, W/16)
        self.pconv_bot = PartialConv2d(c4, c4, kernel_size=3, stride=2, padding=1)
        self.bot1 = ResBlock(c4, dropout=dropout)
        self.bot2 = ResBlock(c4, dropout=dropout)

        # Decoder with skip connections + propagated partial masks
        self.dec4_proj = nn.Conv2d(c4 + c4 + 1, c4, kernel_size=1)
        self.dec4 = ResBlock(c4, dropout=dropout * 0.5)

        self.dec3_proj = nn.Conv2d(c4 + c3 + 1, c3, kernel_size=1)
        self.dec3 = ResBlock(c3, dropout=dropout * 0.5)

        self.dec2_proj = nn.Conv2d(c3 + c2 + 1, c2, kernel_size=1)
        self.dec2 = ResBlock(c2)

        self.dec1_proj = nn.Conv2d(c2 + c1 + 1 + 4, c1, kernel_size=1)
        self.dec1a = ResBlock(c1)
        self.dec1b = ResBlock(c1)

        # Dual probabilistic heads
        self.head_mu = nn.Sequential(
            nn.Conv2d(c1, c1, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(c1, 1, kernel_size=3, padding=1),
        )
        self.head_scale = nn.Sequential(
            nn.Conv2d(c1, c1, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(c1, 1, kernel_size=3, padding=1),
        )
        # Initialize residual head near zero so initial prediction starts near Kalman-RTS prior
        nn.init.zeros_(self.head_mu[-1].weight)
        nn.init.zeros_(self.head_mu[-1].bias)
        nn.init.constant_(self.head_scale[-1].bias, -3.0)

    def forward(
        self,
        x_masked: torch.Tensor,
        obs_mask: torch.Tensor,
        prior: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Encoder
        f1_p, m1 = self.pconv1(x_masked, obs_mask)
        f1_pr = self.prior_stem(prior)
        e1 = self.enc1(self.fuse1(torch.cat([F.silu(f1_p), f1_pr], dim=1)))

        f2, m2 = self.pconv2(e1, m1)
        e2 = self.enc2(F.silu(f2))

        f3, m3 = self.pconv3(e2, m2)
        e3 = self.enc3(F.silu(f3))

        f4, m4 = self.pconv4(e3, m3)
        e4 = self.enc4(F.silu(f4))

        fb, _ = self.pconv_bot(e4, m4)
        b = self.bot2(self.bot1(F.silu(fb)))

        # Decoder
        d4 = F.interpolate(b, size=e4.shape[-2:], mode="bilinear", align_corners=False)
        d4 = self.dec4(self.dec4_proj(torch.cat([d4, e4, m4], dim=1)))

        d3 = F.interpolate(d4, size=e3.shape[-2:], mode="bilinear", align_corners=False)
        d3 = self.dec3(self.dec3_proj(torch.cat([d3, e3, m3], dim=1)))

        d2 = F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(self.dec2_proj(torch.cat([d2, e2, m2], dim=1)))

        d1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1b(self.dec1a(self.dec1_proj(torch.cat([d1, e1, m1, prior], dim=1))))

        # Residual over Kalman-RTS mean channel prior[:, 0:1]
        rts_mu = prior[:, 0:1]
        mu_pred = rts_mu + self.head_mu(d1)
        # Positive heteroscedastic Laplace scale
        scale_pred = F.softplus(self.head_scale(d1)) + 1e-4
        return mu_pred, scale_pred


def prepare_inputs_2d(
    ch: np.ndarray,
    mask: np.ndarray,
    rts_out: Tuple[np.ndarray, np.ndarray] | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Prepare strictly zero-leakage normalized tensors for PConvUNetUnc from observed pixels only."""
    ch = np.asarray(ch, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    obs = ~mask

    obs_lo = float(np.min(ch[obs]))
    obs_hi = float(np.max(ch[obs]))
    obs_range = (obs_hi - obs_lo) if obs_hi > obs_lo else 1.0

    if rts_out is None:
        rts_mu, rts_std = kalman_rts_reconstruct_2d(ch, mask)
    else:
        rts_mu, rts_std = rts_out

    x_norm = np.where(obs, (ch - obs_lo) / obs_range, 0.0).astype(np.float32)
    obs_f = obs.astype(np.float32)
    rts_mu_n = ((rts_mu - obs_lo) / obs_range).astype(np.float32)
    rts_std_n = (rts_std / obs_range).astype(np.float32)
    edt_n = np.clip(distance_transform_edt(mask) / 8.0, 0.0, 4.0).astype(np.float32)

    prior = np.stack([rts_mu_n, rts_std_n, obs_f, edt_n], axis=0)  # (4, H, W)
    return x_norm[None, ...], obs_f[None, ...], prior, obs_lo, obs_range


def _pad_to_mult16(t: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
    _, _, H, W = t.shape
    pad_h = (16 - H % 16) % 16
    pad_w = (16 - W % 16) % 16
    if pad_h == 0 and pad_w == 0:
        return t, 0, 0
    return F.pad(t, (0, pad_w, 0, pad_h), mode="reflect"), pad_h, pad_w


# Conversion from Laplace scale b (E[|e|]=b, 90% quantile = ln(10)*b = 2.302585*b)
# to Gaussian-equivalent sigma where 1.645*sigma = 90% quantile: 2.302585 / 1.645 = 1.39975
LAPLACE_TO_GAUSS90 = math.log(10.0) / 1.645


def pconv_reconstruct_2d(
    model: PConvUNetUnc,
    ch: np.ndarray,
    mask: np.ndarray,
    device: torch.device | str = "cpu",
    sigma_cal_factor: float = 1.0,
    tta: bool = True,
    rts_out: Tuple[np.ndarray, np.ndarray] | None = None,
    clip_to_obs: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run deterministic PConv-UNet-Unc inference on a 2D channel (optional flip TTA & obs clipping)."""
    x_m, obs_f, prior, obs_lo, obs_range = prepare_inputs_2d(ch, mask, rts_out=rts_out)
    xt = torch.from_numpy(x_m[None]).to(device)
    mt = torch.from_numpy(obs_f[None]).to(device)
    pt = torch.from_numpy(prior[None]).to(device)

    xt_p, ph, pw = _pad_to_mult16(xt)
    mt_p, _, _ = _pad_to_mult16(mt)
    pt_p, _, _ = _pad_to_mult16(pt)
    H, W = ch.shape

    model.eval()
    with torch.no_grad():
        if tta:
            # 2-way horizontal flip TTA (exact physical mirror symmetry of SICM scan lines)
            xt_cat = torch.cat([xt_p, torch.flip(xt_p, dims=[-1])], dim=0)
            mt_cat = torch.cat([mt_p, torch.flip(mt_p, dims=[-1])], dim=0)
            pt_cat = torch.cat([pt_p, torch.flip(pt_p, dims=[-1])], dim=0)
            mu_cat, sc_cat = model(xt_cat, mt_cat, pt_cat)
            mu_n = 0.5 * (mu_cat[0:1] + torch.flip(mu_cat[1:2], dims=[-1]))
            sc_n = 0.5 * (sc_cat[0:1] + torch.flip(sc_cat[1:2], dims=[-1]))
            # Add flip-disagreement epistemic component
            epist = 0.5 * torch.abs(mu_cat[0:1] - torch.flip(mu_cat[1:2], dims=[-1]))
            sc_n = torch.sqrt(sc_n**2 + (0.5 * epist)**2)
        else:
            mu_n, sc_n = model(xt_p, mt_p, pt_p)

    mu_arr = mu_n[0, 0, :H, :W].cpu().numpy().astype(np.float64)
    sc_arr = sc_n[0, 0, :H, :W].cpu().numpy().astype(np.float64)

    obs = ~mask
    rec = mu_arr * obs_range + obs_lo
    if clip_to_obs:
        rec[mask] = np.clip(rec[mask], obs_lo, obs_lo + obs_range)
    rec[obs] = ch[obs]

    std = sc_arr * obs_range * LAPLACE_TO_GAUSS90 * sigma_cal_factor
    std[obs] = 0.0
    return rec, std


def pconv_mc_dropout_uncertainty_2d(
    model: PConvUNetUnc,
    ch: np.ndarray,
    mask: np.ndarray,
    n_samples: int = 8,
    device: torch.device | str = "cpu",
    seed: int = 42,
    rts_out: Tuple[np.ndarray, np.ndarray] | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run MC-Dropout (`K` stochastic passes) to obtain a non-degenerate epistemic
    uncertainty baseline (addresses H3 comparison requirement)."""
    x_m, obs_f, prior, obs_lo, obs_range = prepare_inputs_2d(ch, mask, rts_out=rts_out)
    xt = torch.from_numpy(x_m[None]).to(device)
    mt = torch.from_numpy(obs_f[None]).to(device)
    pt = torch.from_numpy(prior[None]).to(device)
    xt_p, _, _ = _pad_to_mult16(xt)
    mt_p, _, _ = _pad_to_mult16(mt)
    pt_p, _, _ = _pad_to_mult16(pt)
    H, W = ch.shape

    model.eval()
    for mod in model.modules():
        if isinstance(mod, nn.Dropout2d):
            mod.train()

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    preds = []
    with torch.no_grad():
        # Batch all K passes together for speed
        xt_b = xt_p.repeat(n_samples, 1, 1, 1)
        mt_b = mt_p.repeat(n_samples, 1, 1, 1)
        pt_b = pt_p.repeat(n_samples, 1, 1, 1)
        mu_b, _ = model(xt_b, mt_b, pt_b)
        preds = mu_b[:, 0, :H, :W].cpu().numpy().astype(np.float64)

    model.eval()
    obs = ~mask
    mean_rec = np.mean(preds, axis=0) * obs_range + obs_lo
    mean_rec[mask] = np.clip(mean_rec[mask], obs_lo, obs_lo + obs_range)
    mean_rec[obs] = ch[obs]
    mc_std = np.std(preds, axis=0) * obs_range
    mc_std[obs] = 0.0
    return mean_rec, mc_std


def load_pconv_checkpoint(
    ckpt_path: str,
    device: torch.device | str = "cpu",
) -> Tuple[PConvUNetUnc, dict]:
    """Load compact fp16/fp32 checkpoint into float32 CPU/GPU model."""
    payload = torch.load(ckpt_path, map_location=device, weights_only=True)
    cfg = payload["config"]
    model = PConvUNetUnc(base_ch=int(cfg["base_ch"]), dropout=float(cfg.get("dropout", 0.10)))
    state = {k: v.float() for k, v in payload["state_dict"].items()}
    model.load_state_dict(state)
    model.to(device).eval()
    return model, payload
