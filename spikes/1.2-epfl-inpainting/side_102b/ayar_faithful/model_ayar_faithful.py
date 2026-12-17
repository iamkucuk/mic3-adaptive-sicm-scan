#!/usr/bin/env python3
"""
model_ayar_faithful.py - Ayar et al. (2025) Partial-CNN, built from the paper's SI Figure S2b.

Source of every element (see `side_102b/RESULTS_AYAR_FAITHFUL.md`, config table):
  [paper]   Ayar et al., Small Methods 9(12):e01080, 2025 (doi 10.1002/smtd.202501080), SI Fig. S2b
            and its legend; Eq. 1-3 for the loss.
  [Liu]     Liu et al. 2018 (arXiv 1804.07723) Eq. 1-2, the partial-convolution rule the paper cites
            (ref. 28). The layer is `PConv2dLiu2018` from `models_102b.py`, reused unchanged.
  [assumed] choices the paper leaves open (listed in the config table).

Layout (Fig. S2b, literal reading):
  enc  : PConv3x3 1->64, ReLU | maxpool2 | PConv3x3 64->128, ReLU | maxpool2 |
         PConv3x3 128->256, ReLU | maxpool2 | bottleneck PConv3x3 256->512, ReLU
  dec  : up2 (nearest) + concat skip(256) -> PConv3x3 ->256, ReLU
         up2 + concat skip(128) -> PConv3x3 ->128, ReLU
         up2 + concat skip(64)  -> PConv3x3 ->64,  ReLU
  head : PConv1x1 64->1, ReLU
No BatchNorm, no dropout (the main run has no dropout; Fig. S2b draws none).
Masks: max-pooled with the same 2x2 window, nearest-upsampled, concatenated at skips [assumed].
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from models_102b import PConv2dLiu2018  # noqa: E402  (Liu 2018 Eq. 1-2, unchanged)

EXPECTED_N_PARAMS = 3_872_769  # blueprint section 2.1 count for the literal Fig. S2b reading


class AyarPartialCNN(nn.Module):
    """Fig. S2b Partial-CNN. Input: masked image (B,1,H,W) in [0,1] and obs mask (B,1,H,W), 1 = observed."""

    def __init__(self) -> None:
        super().__init__()
        self.enc1 = PConv2dLiu2018(1, 64, kernel_size=3, stride=1, padding=1, bias=True)
        self.enc2 = PConv2dLiu2018(64, 128, kernel_size=3, stride=1, padding=1, bias=True)
        self.enc3 = PConv2dLiu2018(128, 256, kernel_size=3, stride=1, padding=1, bias=True)
        self.bott = PConv2dLiu2018(256, 512, kernel_size=3, stride=1, padding=1, bias=True)
        self.dec3 = PConv2dLiu2018(512 + 256, 256, kernel_size=3, stride=1, padding=1, bias=True)
        self.dec2 = PConv2dLiu2018(256 + 128, 128, kernel_size=3, stride=1, padding=1, bias=True)
        self.dec1 = PConv2dLiu2018(128 + 64, 64, kernel_size=3, stride=1, padding=1, bias=True)
        self.head = PConv2dLiu2018(64, 1, kernel_size=1, stride=1, padding=0, bias=True)
        # [assumed] Keras default initialisation (glorot_uniform kernels, zero bias): the figure uses
        # Keras layer names; the paper does not state the framework or the initialiser.
        for mod in self.modules():
            if isinstance(mod, PConv2dLiu2018):
                nn.init.xavier_uniform_(mod.conv.weight)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)

    @staticmethod
    def _pool(x: torch.Tensor, m: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return F.max_pool2d(x, 2), F.max_pool2d(m, 2)

    @staticmethod
    def _up_cat(x, m, sx, sm) -> Tuple[torch.Tensor, torch.Tensor]:
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        m = F.interpolate(m, scale_factor=2, mode="nearest")
        return torch.cat([x, sx], dim=1), torch.cat([m, sm], dim=1)

    def forward(self, x: torch.Tensor, m: torch.Tensor, return_mask: bool = False):
        H, W = x.shape[-2:]
        if H % 8 or W % 8:
            raise ValueError(f"AyarPartialCNN needs H, W divisible by 8 (3 max-pools); got {H}x{W}")
        if m.shape != x.shape:
            raise ValueError(f"mask shape {tuple(m.shape)} != image shape {tuple(x.shape)}")
        x1, m1 = self.enc1(x, m)
        x1 = F.relu(x1)
        x2, m2 = self.enc2(*self._pool(x1, m1))
        x2 = F.relu(x2)
        x3, m3 = self.enc3(*self._pool(x2, m2))
        x3 = F.relu(x3)
        xb, mb = self.bott(*self._pool(x3, m3))
        xb = F.relu(xb)
        d3, dm3 = self.dec3(*self._up_cat(xb, mb, x3, m3))
        d3 = F.relu(d3)
        d2, dm2 = self.dec2(*self._up_cat(d3, dm3, x2, m2))
        d2 = F.relu(d2)
        d1, dm1 = self.dec1(*self._up_cat(d2, dm2, x1, m1))
        d1 = F.relu(d1)
        out, mo = self.head(d1, dm1)
        out = F.relu(out)
        if return_mask:
            return out, mo[:, :1]
        return out


def pad_to_8(x: torch.Tensor, m: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
    """[assumed] reflect-pad image and mask to a multiple of 8 for inference (200x300 -> 200x304)."""
    H, W = x.shape[-2:]
    ph, pw = (-H) % 8, (-W) % 8
    if ph == 0 and pw == 0:
        return x, m, H, W
    return F.pad(x, (0, pw, 0, ph), mode="reflect"), F.pad(m, (0, pw, 0, ph), mode="reflect"), H, W


def _gauss_window(size: int = 11, sigma: float = 1.5, device=None) -> torch.Tensor:
    g = torch.arange(size, dtype=torch.float32, device=device) - (size - 1) / 2.0
    g = torch.exp(-(g ** 2) / (2.0 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]


def ssim_mean(a: torch.Tensor, b: torch.Tensor, data_range: float = 1.0) -> torch.Tensor:
    """Mean SSIM per batch (fp32), 11x11 Gaussian window sigma 1.5, 'valid' filtering, K1=0.01, K2=0.03.
    [assumed] settings = tf.image.ssim defaults (blueprint 5.2; from memory, not checked)."""
    a = a.float()
    b = b.float()
    w = _gauss_window(device=a.device)
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    mu_a = F.conv2d(a, w)
    mu_b = F.conv2d(b, w)
    s_aa = F.conv2d(a * a, w) - mu_a ** 2
    s_bb = F.conv2d(b * b, w) - mu_b ** 2
    s_ab = F.conv2d(a * b, w) - mu_a * mu_b
    smap = ((2 * mu_a * mu_b + c1) * (2 * s_ab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (s_aa + s_bb + c2))
    return smap.mean()


ALPHA = 0.96  # [paper] "alpha: 0.96"; read as the SSIM weight (blueprint 2.2, reading [inferred])


def ayar_loss(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """[paper] Eq. 1-3: L = alpha*(1 - SSIM) + (1 - alpha)*MSE on the whole image, prediction vs truth."""
    pred = pred.float()
    gt = gt.float()
    return ALPHA * (1.0 - ssim_mean(pred, gt)) + (1.0 - ALPHA) * F.mse_loss(pred, gt)
