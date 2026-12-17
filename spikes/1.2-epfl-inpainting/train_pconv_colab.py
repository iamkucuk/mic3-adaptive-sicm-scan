#!/usr/bin/env python3
"""
Google Colab GPU training script for Physics-Informed Probabilistic Partial-CNN
(`PConvUNetUnc`) on Challenge 1.2 (EPFL SICM, strictly sequence-disjoint Train/Val).

ZERO test-sequence images exist in `train_val_pack.npz`. Early stopping and
global uncertainty temperature scaling use strictly the 84 Val-sequence images.
Exports a compact fp16 checkpoint (<15 MB) for fast CPU inference.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

warnings.filterwarnings("ignore", message="An output with one or more elements was resized")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt
from torch.utils.data import DataLoader, Dataset

from kalman_rts import kalman_rts_reconstruct_2d
from metrics_utils import _spectrum_error
from pconv_model import LAPLACE_TO_GAUSS90, PConvUNetUnc


# ---------------------------------------------------------------------------
# Self-contained mask generator matching official scar.py primitives
# ---------------------------------------------------------------------------

def make_mask_primitive(shape: tuple[int, int], recipe: str, rng: np.random.Generator) -> np.ndarray:
    """Generate diverse scan-line and line-gap masks matching official scar.py primitives."""
    H, W = shape
    mask = np.zeros((H, W), dtype=bool)

    if recipe == "undersampled_2x":
        offset = int(rng.integers(0, 2))
        mask[offset::2, :] = True
    elif recipe == "undersampled_3x":
        offset = int(rng.integers(0, 3))
        keep = np.zeros(H, dtype=bool)
        keep[offset::3] = True
        mask[~keep, :] = True
    elif recipe == "undersampled_4x":
        offset = int(rng.integers(0, 4))
        keep = np.zeros(H, dtype=bool)
        keep[offset::4] = True
        mask[~keep, :] = True
    elif recipe == "random_rows_50":
        n = int(round(H * 0.50))
        rows = rng.choice(H, size=n, replace=False)
        mask[rows, :] = True
    elif recipe == "random_rows_75":
        n = int(round(H * 0.75))
        rows = rng.choice(H, size=n, replace=False)
        mask[rows, :] = True
    elif recipe == "random_rows_any":
        frac = float(rng.uniform(0.20, 0.80))
        n = max(1, min(H - 2, int(round(H * frac))))
        rows = rng.choice(H, size=n, replace=False)
        mask[rows, :] = True
    elif recipe == "line_gaps":
        # Matches starter_kit afm_scan: 10% random rows + 15 horizontal lines of thickness 3
        n = int(round(H * 0.10))
        mask[rng.choice(H, size=n, replace=False), :] = True
        n_lines = int(rng.integers(10, 20))
        for _ in range(n_lines):
            r = int(rng.integers(0, H))
            th = int(rng.integers(2, 5))
            r0 = max(0, r - th // 2)
            r1 = min(H, r0 + th)
            mask[r0:r1, :] = True
    elif recipe == "pixel_runs":
        n_lines = int(round(H * rng.uniform(0.35, 0.65)))
        rows = rng.choice(H, size=n_lines, replace=False)
        for r in rows:
            n_runs = int(rng.integers(2, 6))
            for _ in range(n_runs):
                L = int(rng.integers(6, 20))
                c0 = int(rng.integers(0, max(1, W - L)))
                mask[r, c0 : c0 + L] = True
    elif recipe == "mixed_hard":
        # Random rows + horizontal thick bands + partial runs
        frac = float(rng.uniform(0.25, 0.55))
        mask[rng.choice(H, size=int(round(H * frac)), replace=False), :] = True
        for _ in range(int(rng.integers(3, 8))):
            r = int(rng.integers(0, H - 3))
            mask[r : r + int(rng.integers(2, 5)), :] = True
    else:
        raise ValueError(f"Unknown recipe: {recipe}")

    # Guarantee at least 2 observed rows so reconstruction is well-posed
    if (~mask).mean() < 0.05:
        mask[0, :] = False
        mask[-1, :] = False
    return mask


TRAIN_RECIPES = [
    "undersampled_2x",
    "undersampled_4x",
    "random_rows_50",
    "random_rows_75",
    "line_gaps",
    "random_rows_any",
    "undersampled_3x",
    "pixel_runs",
    "mixed_hard",
]

VAL_RECIPES = [
    "undersampled_2x",
    "undersampled_4x",
    "random_rows_50",
    "random_rows_75",
    "line_gaps",
]


def _precompute_one_sample(args):
    """Worker function: compute Kalman-RTS prior and normalized arrays for one (img, mask) pair."""
    img_idx, arr_raw, recipe, seed = args
    rng = np.random.default_rng(seed)
    gt = arr_raw.astype(np.float64)
    H, W = gt.shape
    mask = make_mask_primitive((H, W), recipe, rng)
    obs = ~mask
    dmg = np.where(mask, 0.0, gt)

    obs_lo = float(np.min(gt[obs]))
    obs_hi = float(np.max(gt[obs]))
    obs_range = max(obs_hi - obs_lo, 1e-6)

    rts_mu, rts_std = kalman_rts_reconstruct_2d(dmg, mask)
    gt_n = ((gt - obs_lo) / obs_range).astype(np.float16)
    rts_mu_n = ((rts_mu - obs_lo) / obs_range).astype(np.float16)
    rts_std_n = (rts_std / obs_range).astype(np.float16)
    edt_n = np.clip(distance_transform_edt(mask) / 8.0, 0.0, 4.0).astype(np.float16)

    return {
        "img_idx": img_idx,
        "recipe": recipe,
        "gt_n": gt_n,
        "mask": mask,
        "rts_mu_n": rts_mu_n,
        "rts_std_n": rts_std_n,
        "edt_n": edt_n,
        "gt_data_range": float(gt.max() - gt.min()) or 1.0,
        "obs_range": float(obs_range),
    }


class PrecomputedInpaintDataset(Dataset):
    """In-memory dataset of precomputed (gt, mask, Kalman-RTS prior) samples with on-the-fly
    exact symmetry augmentations (hflip, vflip) and fixed-size crop/pad."""

    def __init__(self, samples: list[dict], crop_size: tuple[int, int] | None = (192, 256), augment: bool = True):
        self.samples = samples
        self.crop_size = crop_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        gt_n = s["gt_n"].astype(np.float32)
        mask = s["mask"].astype(np.float32)  # 1 = missing
        rts_mu = s["rts_mu_n"].astype(np.float32)
        rts_std = s["rts_std_n"].astype(np.float32)
        edt = s["edt_n"].astype(np.float32)

        H, W = gt_n.shape
        if self.crop_size is not None:
            ch, cw = self.crop_size
            # Pad with reflect if image smaller than crop
            pad_h = max(0, ch - H)
            pad_w = max(0, cw - W)
            if pad_h > 0 or pad_w > 0:
                gt_n = np.pad(gt_n, ((0, pad_h), (0, pad_w)), mode="reflect")
                mask = np.pad(mask, ((0, pad_h), (0, pad_w)), mode="reflect")
                rts_mu = np.pad(rts_mu, ((0, pad_h), (0, pad_w)), mode="reflect")
                rts_std = np.pad(rts_std, ((0, pad_h), (0, pad_w)), mode="reflect")
                edt = np.pad(edt, ((0, pad_h), (0, pad_w)), mode="reflect")
                H, W = gt_n.shape
            if self.augment:
                y0 = random.randint(0, H - ch)
                x0 = random.randint(0, W - cw)
            else:
                y0 = (H - ch) // 2
                x0 = (W - cw) // 2
            gt_n = gt_n[y0 : y0 + ch, x0 : x0 + cw]
            mask = mask[y0 : y0 + ch, x0 : x0 + cw]
            rts_mu = rts_mu[y0 : y0 + ch, x0 : x0 + cw]
            rts_std = rts_std[y0 : y0 + ch, x0 : x0 + cw]
            edt = edt[y0 : y0 + ch, x0 : x0 + cw]

        if self.augment:
            if random.random() < 0.5:
                gt_n = np.ascontiguousarray(gt_n[:, ::-1])
                mask = np.ascontiguousarray(mask[:, ::-1])
                rts_mu = np.ascontiguousarray(rts_mu[:, ::-1])
                rts_std = np.ascontiguousarray(rts_std[:, ::-1])
                edt = np.ascontiguousarray(edt[:, ::-1])
            if random.random() < 0.5:
                gt_n = np.ascontiguousarray(gt_n[::-1, :])
                mask = np.ascontiguousarray(mask[::-1, :])
                rts_mu = np.ascontiguousarray(rts_mu[::-1, :])
                rts_std = np.ascontiguousarray(rts_std[::-1, :])
                edt = np.ascontiguousarray(edt[::-1, :])

        obs_f = 1.0 - mask
        x_masked = gt_n * obs_f
        prior = np.stack([rts_mu, rts_std, obs_f, edt], axis=0)

        return (
            torch.from_numpy(x_masked[None]),
            torch.from_numpy(obs_f[None]),
            torch.from_numpy(prior),
            torch.from_numpy(gt_n[None]),
            torch.from_numpy(mask[None]),
        )


# ---------------------------------------------------------------------------
# Physics + Spectral + Probabilistic Composite Loss (V2)
# ---------------------------------------------------------------------------

def sobel_grads(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    gx = x[..., :, 1:] - x[..., :, :-1]
    gy = x[..., 1:, :] - x[..., :-1, :]
    return gx, gy


def laplacian_2d(x: torch.Tensor) -> torch.Tensor:
    d2y = x[..., 2:, 1:-1] - 2.0 * x[..., 1:-1, 1:-1] + x[..., :-2, 1:-1]
    d2x = x[..., 1:-1, 2:] - 2.0 * x[..., 1:-1, 1:-1] + x[..., 1:-1, :-2]
    return d2y + d2x


_RADIAL_MAT_CACHE: dict[tuple[int, int, str], torch.Tensor] = {}


def _get_radial_matrix(H: int, W: int, device: torch.device) -> torch.Tensor:
    key = (H, W, str(device))
    mat = _RADIAL_MAT_CACHE.get(key)
    if mat is not None:
        return mat
    fy = torch.fft.fftfreq(H, device=device) * H
    fx = torch.fft.fftfreq(W, device=device) * W
    r = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2).long()
    n = min(H, W) // 2
    n_bins = max(1, n - 1)
    w_rad = torch.zeros(H * W, n_bins, device=device, dtype=torch.float32)
    r_flat = r.reshape(-1)
    for b in range(n_bins):
        m = r_flat == (b + 1)
        cnt = int(m.sum().item())
        if cnt > 0:
            w_rad[m, b] = 1.0 / float(cnt)
    _RADIAL_MAT_CACHE[key] = w_rad
    return w_rad


def radial_psd_loss(comp: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """Exact differentiable radial log10 PSD L1 loss matching evaluate.py spectrum_error."""
    B, _, H, W = comp.shape
    c0 = comp - comp.mean(dim=(-2, -1), keepdim=True)
    g0 = gt - gt.mean(dim=(-2, -1), keepdim=True)
    fc = torch.fft.fft2(c0.float())
    fg = torch.fft.fft2(g0.float())
    pc = (fc.real ** 2 + fc.imag ** 2).reshape(B, -1)
    pg = (fg.real ** 2 + fg.imag ** 2).reshape(B, -1)
    w_rad = _get_radial_matrix(H, W, comp.device)
    psd_c = pc @ w_rad
    psd_g = pg @ w_rad
    eps = (1e-12 * psd_g.amax(dim=1, keepdim=True).clamp(min=1e-30)).detach()
    return F.l1_loss(torch.log10(psd_c + eps), torch.log10(psd_g + eps))


def masked_pearson_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Vectorized mean (1 - Pearson r) over missing pixels per image in batch (zero GPU-CPU syncs)."""
    w = (mask > 0.5).to(dtype=pred.dtype)
    cnt = w.sum(dim=(1, 2, 3), keepdim=True).clamp(min=1.0)
    p_mean = (pred * w).sum(dim=(1, 2, 3), keepdim=True) / cnt
    t_mean = (target * w).sum(dim=(1, 2, 3), keepdim=True) / cnt
    pm = (pred - p_mean) * w
    tm = (target - t_mean) * w
    num = (pm * tm).sum(dim=(1, 2, 3))
    den = torch.sqrt((pm * pm).sum(dim=(1, 2, 3)).clamp(min=1e-12) * (tm * tm).sum(dim=(1, 2, 3)).clamp(min=1e-12))
    return (1.0 - num / den).mean()


def compute_loss(
    mu: torch.Tensor,
    scale: torch.Tensor,
    gt: torch.Tensor,
    miss_mask: torch.Tensor,
    obs_mask: torch.Tensor,
    w_rad_psd: float = 0.022,
    w_fft: float = 0.05,
    w_grad: float = 0.55,
    w_lap: float = 0.08,
    w_unc: float = 0.12,
    w_corr: float = 0.03,
) -> tuple[torch.Tensor, dict]:
    # 1. Missing-pixel L1, per-image RMSE & bounded log-MSE (directly aligns with PSNR)
    diff = mu - gt
    abs_diff = torch.abs(diff)
    n_miss = miss_mask.sum(dim=(1, 2, 3)).clamp(min=1.0)

    l1_miss = ((abs_diff * miss_mask).sum(dim=(1, 2, 3)) / n_miss).mean()
    l1_obs = ((abs_diff * obs_mask).sum(dim=(1, 2, 3)) / obs_mask.sum(dim=(1, 2, 3)).clamp(min=1.0)).mean()
    mse_per = ((diff * diff * miss_mask).sum(dim=(1, 2, 3)) / n_miss)
    rmse_miss = torch.sqrt(mse_per + 1e-6).mean()
    l_log_mse = 0.02 * torch.log10(mse_per + 1e-5).mean()

    # 2. Composite image (observed pixels exact) for gradient sharpness, Laplacian & spectral fidelity
    comp = obs_mask * gt + miss_mask * mu
    gx_p, gy_p = sobel_grads(comp)
    gx_g, gy_g = sobel_grads(gt)
    l_grad = F.l1_loss(gx_p, gx_g) + F.l1_loss(gy_p, gy_g)
    l_lap = F.l1_loss(laplacian_2d(comp), laplacian_2d(gt)) if w_lap > 0.0 else mu.new_tensor(0.0)

    # 3. 2D FFT amplitude loss + exact differentiable radial log10-PSD consistency loss
    comp_zm = comp - comp.mean(dim=(-2, -1), keepdim=True)
    gt_zm = gt - gt.mean(dim=(-2, -1), keepdim=True)
    fp_c = torch.fft.rfft2(comp_zm.float(), norm="ortho")
    fg_c = torch.fft.rfft2(gt_zm.float(), norm="ortho")
    f_p = torch.log1p(torch.sqrt(fp_c.real**2 + fp_c.imag**2 + 1e-8))
    f_g = torch.log1p(torch.sqrt(fg_c.real**2 + fg_c.imag**2 + 1e-8))
    l_fft = F.l1_loss(f_p, f_g)
    l_rad = radial_psd_loss(comp, gt) if w_rad_psd > 0.0 else mu.new_tensor(0.0)

    # 4. Detached-residual Heteroscedastic Laplace NLL + Pearson correlation loss:
    #    Optimizes per-pixel scale `b` to exact conditional MAE without distorting mean-head PSNR gradients
    err_det = abs_diff.detach().clamp(min=1e-4, max=2.0)
    b = scale.clamp(min=1e-3, max=2.0)
    nll_map = (err_det / b) + torch.log(b)
    l_unc = ((nll_map * miss_mask).sum(dim=(1, 2, 3)) / n_miss).mean()
    l_corr = masked_pearson_loss(b, err_det, miss_mask) if w_corr > 0.0 else mu.new_tensor(0.0)

    total = (
        1.0 * l1_miss
        + 0.05 * l1_obs
        + 1.3 * rmse_miss
        + l_log_mse
        + w_grad * l_grad
        + w_lap * l_lap
        + w_fft * l_fft
        + w_rad_psd * l_rad
        + w_unc * l_unc
        + w_corr * l_corr
    )
    return total, {
        "l1": float(l1_miss.item()),
        "rmse": float(rmse_miss.item()),
        "grad": float(l_grad.item()),
        "lap": float(l_lap.item()),
        "fft": float(l_fft.item()),
        "rad_psd": float(l_rad.item()),
        "unc_nll": float(l_unc.item()),
        "unc_corr": float(l_corr.item()),
    }


@torch.no_grad()
def evaluate_val(
    model: nn.Module,
    val_samples: list[dict],
    device: torch.device,
    use_tta: bool = False,
) -> tuple[dict, float]:
    """Evaluate exact missing-pixel PSNR, radial spectrum_error, uncertainty Pearson r, and Val sigma scalar."""
    model.eval()
    psnrs, rts_psnrs, specs, urs, covs_raw = [], [], [], [], []
    all_ratios = []
    by_recipe: dict[str, list[float]] = {r: [] for r in VAL_RECIPES}

    for s in val_samples:
        gt_n = s["gt_n"].astype(np.float32)
        mask = s["mask"]
        obs_f = (~mask).astype(np.float32)
        x_m = gt_n * obs_f
        prior = np.stack(
            [
                s["rts_mu_n"].astype(np.float32),
                s["rts_std_n"].astype(np.float32),
                obs_f,
                s["edt_n"].astype(np.float32),
            ],
            axis=0,
        )
        H, W = gt_n.shape
        xt = torch.from_numpy(x_m[None, None]).to(device)
        mt = torch.from_numpy(obs_f[None, None]).to(device)
        pt = torch.from_numpy(prior[None]).to(device)

        pad_h = (16 - H % 16) % 16
        pad_w = (16 - W % 16) % 16
        if pad_h or pad_w:
            xt = F.pad(xt, (0, pad_w, 0, pad_h), mode="reflect")
            mt = F.pad(mt, (0, pad_w, 0, pad_h), mode="reflect")
            pt = F.pad(pt, (0, pad_w, 0, pad_h), mode="reflect")

        if use_tta:
            xt_c = torch.cat([xt, torch.flip(xt, [-1])], dim=0)
            mt_c = torch.cat([mt, torch.flip(mt, [-1])], dim=0)
            pt_c = torch.cat([pt, torch.flip(pt, [-1])], dim=0)
            mu_c, sc_c = model(xt_c, mt_c, pt_c)
            mu_n = 0.5 * (mu_c[0:1] + torch.flip(mu_c[1:2], [-1]))
            sc_n = 0.5 * (sc_c[0:1] + torch.flip(sc_c[1:2], [-1]))
            ep = 0.5 * torch.abs(mu_c[0:1] - torch.flip(mu_c[1:2], [-1]))
            sc_n = torch.sqrt(sc_n**2 + (0.5 * ep) ** 2)
        else:
            mu_n, sc_n = model(xt, mt, pt)

        pred_n = np.clip(mu_n[0, 0, :H, :W].cpu().numpy(), 0.0, 1.0)
        std_n = sc_n[0, 0, :H, :W].cpu().numpy() * LAPLACE_TO_GAUSS90

        dr_ratio = s["gt_data_range"] / max(s["obs_range"], 1e-6)
        err = np.abs(gt_n[mask] - pred_n[mask])
        mse = float(np.mean(err ** 2))
        psnr = float(10.0 * math.log10((dr_ratio ** 2) / max(mse, 1e-12)))
        psnrs.append(psnr)
        by_recipe[s["recipe"]].append(psnr)

        comp_n = np.where(mask, pred_n, gt_n).astype(np.float64)
        specs.append(_spectrum_error(gt_n.astype(np.float64), comp_n))

        rts_err = gt_n[mask] - s["rts_mu_n"].astype(np.float32)[mask]
        rts_psnr = float(10.0 * math.log10((dr_ratio ** 2) / max(float(np.mean(rts_err ** 2)), 1e-12)))
        rts_psnrs.append(rts_psnr)

        u = std_n[mask]
        if u.std() > 1e-12 and err.std() > 1e-12:
            urs.append(float(np.corrcoef(u, err)[0, 1]))
        else:
            urs.append(0.0)
        covs_raw.append(float(np.mean(err <= 1.645 * u)))
        # Subsample ratios for memory-efficient global quantile
        step = max(1, err.size // 400)
        all_ratios.append(err[::step] / np.maximum(u[::step], 1e-7))

    cat_ratios = np.concatenate(all_ratios)
    q90 = float(np.quantile(cat_ratios, 0.90))
    sigma_cal_factor = q90 / 1.645

    # Recompute val cov90 after scalar calibration
    covs_cal = [float(np.mean(r <= 1.645 * sigma_cal_factor)) for r in all_ratios]
    metrics = {
        "val_psnr": float(np.mean(psnrs)),
        "val_rts_psnr": float(np.mean(rts_psnrs)),
        "val_gain_over_rts": float(np.mean(psnrs) - np.mean(rts_psnrs)),
        "val_spec_err": float(np.mean(specs)),
        "val_u_r": float(np.mean(urs)),
        "val_cov90_raw": float(np.mean(covs_raw)),
        "val_cov90_cal": float(np.mean(covs_cal)),
        "sigma_cal_factor": float(sigma_cal_factor),
        "val_by_recipe": {k: float(np.mean(v)) for k, v in by_recipe.items()},
    }
    return metrics, sigma_cal_factor


def update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


def _file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-npz", required=True, help="Path to train_val_pack.npz (NO test images)")
    ap.add_argument("--init-ckpt", default=None, help="Optional checkpoint to warm-start V2 fine-tuning")
    ap.add_argument("--out-ckpt", default="pconv_unet_unc_best.pt")
    ap.add_argument("--out-log", default="train_log.json")
    ap.add_argument("--base-ch", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.10)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--crop-h", type=int, default=160)
    ap.add_argument("--crop-w", type=int, default=192)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--masks-per-train-img", type=int, default=8)
    ap.add_argument("--balanced-subgroups", action="store_true", help="Balance mask counts across train subgroups")
    ap.add_argument("--w-rad-psd", type=float, default=0.05)
    ap.add_argument("--w-fft", type=float, default=0.06)
    ap.add_argument("--w-grad", type=float, default=0.60)
    ap.add_argument("--w-lap", type=float, default=0.25)
    ap.add_argument("--w-unc", type=float, default=0.10)
    ap.add_argument("--w-corr", type=float, default=0.03)
    ap.add_argument("--stage2-unc-epochs", type=int, default=0, help="Frozen-backbone head_scale refinement epochs")
    ap.add_argument("--eval-every", type=int, default=3)
    ap.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    ap.add_argument("--workers", type=int, default=max(2, min(8, (os.cpu_count() or 4))))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true", help="Fast 1-epoch 4-image smoke test")
    args = ap.parse_args()

    t_start = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)
    hw_name = (
        torch.cuda.get_device_name(0)
        if device.type == "cuda"
        else ("Apple Silicon MPS" if device.type == "mps" else "CPU")
    )
    pack_sha256 = _file_sha256(args.data_npz)
    print(
        f"[train] Device: {device} ({hw_name}) | workers={args.workers} | base_ch={args.base_ch} | "
        f"crop=({args.crop_h},{args.crop_w}) | pack_sha256={pack_sha256[:12]}",
        flush=True,
    )

    # Load strictly train + val images
    pack = np.load(args.data_npz)
    meta = json.loads(str(pack["meta_json"]))
    train_meta = meta["train"][:4] if args.dry_run else meta["train"]
    val_meta = meta["val"][:4] if args.dry_run else meta["val"]
    train_imgs = [pack[m["key"]] for m in train_meta]
    val_imgs = [pack[m["key"]] for m in val_meta]
    print(f"[train] Loaded {len(train_imgs)} train images, {len(val_imgs)} val images (0 test images)", flush=True)

    # Precompute diverse training masks + Kalman-RTS priors in parallel
    t_pre = time.perf_counter()
    train_jobs = []
    for i, (m_info, arr) in enumerate(zip(train_meta, train_imgs)):
        if args.dry_run:
            n_masks = 2
        elif args.balanced_subgroups:
            seq = m_info["sequence"]
            if seq.startswith("seq_2022"):
                n_masks = 18
            elif seq == "seq_gwy_0xx_1":
                n_masks = 9
            else:
                n_masks = 5
        else:
            n_masks = args.masks_per_train_img
        for k in range(n_masks):
            # Weight the 5 core test mask families slightly higher while keeping full diversity
            recipe = TRAIN_RECIPES[k % 5] if (k % 3 != 2) else TRAIN_RECIPES[k % len(TRAIN_RECIPES)]
            train_jobs.append((i, arr, recipe, args.seed * 1000 + i * 53 + k))

    val_jobs = []
    for i, arr in enumerate(val_imgs):
        for k, recipe in enumerate(VAL_RECIPES):
            val_jobs.append((i, arr, recipe, 900000 + i * 17 + k))

    if args.dry_run or args.workers <= 1:
        train_samples = [_precompute_one_sample(j) for j in train_jobs]
        val_samples = [_precompute_one_sample(j) for j in val_jobs]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            train_samples = list(ex.map(_precompute_one_sample, train_jobs, chunksize=16))
            val_samples = list(ex.map(_precompute_one_sample, val_jobs, chunksize=8))

    print(
        f"[train] Precomputed {len(train_samples)} train + {len(val_samples)} val Kalman-RTS pairs "
        f"in {time.perf_counter() - t_pre:.1f}s",
        flush=True,
    )

    train_ds = PrecomputedInpaintDataset(train_samples, crop_size=(args.crop_h, args.crop_w), augment=True)
    train_loader = DataLoader(
        train_ds,
        batch_size=min(args.batch_size, len(train_ds)),
        shuffle=True,
        num_workers=0 if (args.dry_run or device.type == "mps") else min(4, args.workers),
        pin_memory=(device.type == "cuda"),
        drop_last=not args.dry_run,
    )

    model = PConvUNetUnc(base_ch=args.base_ch, dropout=args.dropout).to(device)
    if args.init_ckpt:
        init_payload = torch.load(args.init_ckpt, map_location=device, weights_only=True)
        model.load_state_dict({k: v.float() for k, v in init_payload["state_dict"].items()})
        print(f"[train] Warm-started weights from {args.init_ckpt}", flush=True)
    ema_model = copy.deepcopy(model).eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[train] Model params: {n_params:,} (~{n_params * 2 / 1e6:.2f} MB fp16)", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    epochs = 1 if args.dry_run else args.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1.5e-5)
    # Use autocast only on CUDA (Colab A100/L4/T4); run full float32 on Apple MPS for exact stability
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    best_score = -1e9
    best_val_psnr = -1e9
    best_state = None
    best_metrics = None
    best_sigma_cal = 1.0
    history = []
    global_step = 0
    warmup_steps = min(80 if args.init_ckpt else 150, max(10, len(train_loader)))

    # Baseline check before epoch 1 when warm-starting (diagnostic only; V2 selects best fine-tuned epoch)
    if args.init_ckpt and not args.dry_run:
        val_m0, sig_cal0 = evaluate_val(ema_model, val_samples, device, use_tta=False)
        print(
            f"[ep   0/{epochs}] INIT | val_PSNR={val_m0['val_psnr']:.3f} dB | "
            f"spec={val_m0['val_spec_err']:.4f} | u_r={val_m0['val_u_r']:.3f}",
            flush=True,
        )

    for ep in range(1, epochs + 1):
        model.train()
        ep_t0 = time.perf_counter()
        loss_sum = 0.0
        rad_sum = 0.0
        n_batches = 0
        for x_m, obs_f, prior, gt_n, miss_m in train_loader:
            global_step += 1
            if global_step <= warmup_steps:
                w_lr = args.lr * (0.15 + 0.85 * (global_step / float(warmup_steps)))
                for pg in opt.param_groups:
                    pg["lr"] = w_lr
            nb = device.type == "cuda"
            x_m = x_m.to(device, non_blocking=nb)
            obs_f = obs_f.to(device, non_blocking=nb)
            prior = prior.to(device, non_blocking=nb)
            gt_n = gt_n.to(device, non_blocking=nb)
            miss_m = miss_m.to(device, non_blocking=nb)

            opt.zero_grad(set_to_none=True)
            if use_amp:
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                    mu_p, sc_p = model(x_m, obs_f, prior)
            else:
                mu_p, sc_p = model(x_m, obs_f, prior)
            loss, ldict = compute_loss(
                mu_p.float(),
                sc_p.float(),
                gt_n,
                miss_m,
                obs_f,
                w_rad_psd=args.w_rad_psd,
                w_fft=args.w_fft,
                w_grad=args.w_grad,
                w_lap=args.w_lap,
                w_unc=args.w_unc,
                w_corr=args.w_corr,
            )

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss encountered at epoch {ep}, batch {n_batches + 1}")

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()

            update_ema(ema_model, model, decay=0.985 if (ep > 2 or args.init_ckpt) else 0.92)
            loss_sum += float(loss.item())
            rad_sum += ldict["rad_psd"]
            n_batches += 1

        sched.step()
        avg_loss = loss_sum / max(n_batches, 1)
        avg_rad = rad_sum / max(n_batches, 1)

        if ep == 1 or ep % args.eval_every == 0 or ep == epochs:
            val_m, sig_cal = evaluate_val(ema_model, val_samples, device, use_tta=False)
            # Composite Val selection criterion: rewards both higher PSNR and lower radial PSD error
            val_score = val_m["val_psnr"] - 2.0 * val_m["val_spec_err"]
            rec_row = {
                "epoch": ep,
                "train_loss": avg_loss,
                "train_rad_psd": avg_rad,
                "lr": float(opt.param_groups[0]["lr"]),
                "ep_sec": time.perf_counter() - ep_t0,
                "val_score": val_score,
                **val_m,
            }
            history.append(rec_row)
            is_best = val_score > best_score
            if is_best:
                best_score = val_score
                best_val_psnr = val_m["val_psnr"]
                best_state = {k: v.detach().cpu().half() for k, v in ema_model.state_dict().items()}
                best_metrics = val_m
                best_sigma_cal = sig_cal
            tag = " *BEST*" if is_best else ""
            print(
                f"[ep {ep:3d}/{epochs}] loss={avg_loss:.4f} rad={avg_rad:.4f} | val_PSNR={val_m['val_psnr']:.3f} dB "
                f"(+{val_m['val_gain_over_rts']:.3f} vs RTS) | spec={val_m['val_spec_err']:.4f} | "
                f"u_r={val_m['val_u_r']:.3f} | cov90_raw={val_m['val_cov90_raw']:.3f} "
                f"(sf={sig_cal:.3f}) | {time.perf_counter()-ep_t0:.1f}s{tag}",
                flush=True,
            )

    # Optional Stage-2: Freeze backbone & head_mu, refine ONLY head_scale for sharper uncertainty
    if args.stage2_unc_epochs > 0 and not args.dry_run:
        print(f"[train] Stage-2 frozen-backbone uncertainty refinement ({args.stage2_unc_epochs} epochs)...", flush=True)
        model.load_state_dict({k: v.float() for k, v in best_state.items()})
        for name, param in model.named_parameters():
            param.requires_grad = name.startswith("head_scale.")
        opt_u = torch.optim.AdamW(model.head_scale.parameters(), lr=5e-4, weight_decay=1e-4)
        best_u_r = best_metrics["val_u_r"]
        for uep in range(1, args.stage2_unc_epochs + 1):
            model.eval()
            model.head_scale.train()
            t_u0 = time.perf_counter()
            for x_m, obs_f, prior, gt_n, miss_m in train_loader:
                x_m = x_m.to(device)
                obs_f = obs_f.to(device)
                prior = prior.to(device)
                gt_n = gt_n.to(device)
                miss_m = miss_m.to(device)
                opt_u.zero_grad(set_to_none=True)
                mu_p, sc_p = model(x_m, obs_f, prior)
                err_det = torch.abs(mu_p.detach() - gt_n).clamp(min=1e-4, max=2.0)
                b = sc_p.clamp(min=1e-3, max=2.0)
                n_miss = miss_m.sum(dim=(1, 2, 3)).clamp(min=1.0)
                l_nll = ((((err_det / b) + torch.log(b)) * miss_m).sum(dim=(1, 2, 3)) / n_miss).mean()
                l_c = masked_pearson_loss(b, err_det, miss_m)
                l_u = l_nll + 0.35 * l_c
                l_u.backward()
                torch.nn.utils.clip_grad_norm_(model.head_scale.parameters(), 0.5)
                opt_u.step()
            vm_u, sc_u = evaluate_val(model, val_samples, device, use_tta=False)
            improved = vm_u["val_u_r"] > best_u_r
            if improved:
                best_u_r = vm_u["val_u_r"]
                best_state = {k: v.detach().cpu().half() for k, v in model.state_dict().items()}
                best_metrics = vm_u
                best_sigma_cal = sc_u
            print(
                f"  [unc ep {uep}/{args.stage2_unc_epochs}] val_PSNR={vm_u['val_psnr']:.3f} dB | "
                f"u_r={vm_u['val_u_r']:.4f} | cov90_raw={vm_u['val_cov90_raw']:.3f} | "
                f"{time.perf_counter()-t_u0:.1f}s{' *BEST_U*' if improved else ''}",
                flush=True,
            )

    # Final TTA validation check on best weights to calibrate exact TTA sigma_cal_factor
    best_model = PConvUNetUnc(base_ch=args.base_ch, dropout=args.dropout).to(device)
    best_model.load_state_dict({k: v.float() for k, v in best_state.items()})
    val_tta_m, sig_cal_tta = evaluate_val(best_model, val_samples, device, use_tta=True)
    print(
        f"[train] BEST EMA + TTA on Val ({len(val_samples)} cases): PSNR={val_tta_m['val_psnr']:.3f} dB "
        f"(+{val_tta_m['val_gain_over_rts']:.3f} vs RTS) | spec={val_tta_m['val_spec_err']:.4f} | "
        f"u_r={val_tta_m['val_u_r']:.4f} | cov90_cal={val_tta_m['val_cov90_cal']:.3f} (sf_tta={sig_cal_tta:.3f})",
        flush=True,
    )
    print(f"[train] Val PSNR by recipe (TTA): {val_tta_m['val_by_recipe']}", flush=True)

    total_sec = time.perf_counter() - t_start
    payload = {
        "config": {
            "arch": "PConvUNetUnc",
            "version": "v2_spectral_balanced",
            "base_ch": args.base_ch,
            "dropout": args.dropout,
            "n_params": n_params,
            "seed": args.seed,
            "epochs": epochs,
            "stage2_unc_epochs": args.stage2_unc_epochs,
            "init_ckpt": str(args.init_ckpt) if args.init_ckpt else None,
            "balanced_subgroups": bool(args.balanced_subgroups),
            "loss_weights": {
                "w_rad_psd": args.w_rad_psd,
                "w_fft": args.w_fft,
                "w_grad": args.w_grad,
                "w_lap": args.w_lap,
                "w_unc": args.w_unc,
                "w_corr": args.w_corr,
            },
            "train_images": len(train_imgs),
            "val_images": len(val_imgs),
            "test_images_seen": 0,
            "train_val_pack_sha256": pack_sha256,
        },
        "sigma_cal_factor_notta": float(best_sigma_cal),
        "sigma_cal_factor_tta": float(sig_cal_tta),
        "val_metrics_notta": best_metrics,
        "val_metrics_tta": val_tta_m,
        "train_wall_seconds": float(total_sec),
        "gpu_name": hw_name,
        "state_dict": best_state,
    }
    torch.save(payload, args.out_ckpt)
    ckpt_mb = Path(args.out_ckpt).stat().st_size / 1e6
    print(f"[train] Saved compact fp16 checkpoint -> {args.out_ckpt} ({ckpt_mb:.2f} MB) in {total_sec:.1f}s", flush=True)

    log_out = {
        "config": payload["config"],
        "gpu_name": payload["gpu_name"],
        "train_wall_seconds": float(total_sec),
        "ckpt_mb": float(ckpt_mb),
        "sigma_cal_factor_notta": float(best_sigma_cal),
        "sigma_cal_factor_tta": float(sig_cal_tta),
        "val_metrics_notta": best_metrics,
        "val_metrics_tta": val_tta_m,
        "history": history,
    }
    Path(args.out_log).write_text(json.dumps(log_out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
