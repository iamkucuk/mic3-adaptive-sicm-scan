#!/usr/bin/env python3
"""
Train 4 Specialist Fine-Tunes from ONE Shared Warm-Start (`theta_0`) on Apple Silicon MPS
for Weight-Space Merging (WSM) on Challenge 1.2 (Fill the Gaps, EPFL).

Zero-leakage guarantees:
  - Strictly loads `train_val_pack.npz` (380 Train images, 84 Val images, 0 Test images).
  - All gradient updates use ONLY the 380 Train images (`test_images_seen = 0`, `val_images_seen = 0`).
  - All 4 specialists branch from the exact same committed warm-start `theta_0`
    (`weights/pconv_unet_unc_best.pt`) with low LR + cosine decay + EMA to preserve
    linear mode connectivity (Wortsman et al. 2022; Ilharco et al. 2023).
  - Intermediate specialist checkpoints are saved to a git-ignored scratch directory
    (default: `tmp/wsm_specialists/`), NOT into git history.

Specialists:
  1. `ckpt_psnr`  : Pixel-fidelity objective (Charbonnier + RMSE + log-MSE + windowed SSIM).
  2. `ckpt_spec`  : Strong radial log10-PSD + 2D FFT log-amplitude + Laplacian/Sobel spectral loss.
  3. `ckpt_unc`   : Heteroscedastic Laplace NLL + Laplace CRPS + masked Pearson + pairwise rank loss
                    with differential LR on `dec1`/`head_scale` and active Dropout2d error supervision.
  4. `ckpt_heavy` : Heavy-scar mask distribution (`random_rows_75`, `undersampled_4x`, `line_gaps`,
                    `mixed_hard`) with balanced fidelity + spectral + uncertainty objective.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import sys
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
from torch.utils.data import DataLoader

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from calibrate_masked import make_exact_test_mask
from kalman_rts import kalman_rts_reconstruct_2d
from make_benchmark import TEST_MASK_RECIPES
from metrics_utils import _spectrum_error
from pconv_model import LAPLACE_TO_GAUSS90, PConvUNetUnc, load_pconv_checkpoint
from train_pconv_colab import (
    PrecomputedInpaintDataset,
    TRAIN_RECIPES,
    _precompute_one_sample,
    laplacian_2d,
    masked_pearson_loss,
    radial_psd_loss,
    sobel_grads,
    update_ema,
)

HEAVY_RECIPES = [
    "random_rows_75",
    "random_rows_75",
    "random_rows_75",
    "random_rows_75",
    "undersampled_4x",
    "undersampled_4x",
    "undersampled_4x",
    "line_gaps",
    "line_gaps",
    "mixed_hard",
]


def _file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Differentiable Windowed SSIM & Specialist Uncertainty Losses
# ---------------------------------------------------------------------------

_SSIM_KERNEL_CACHE: dict[str, torch.Tensor] = {}


def _get_ssim_kernel(device: torch.device) -> torch.Tensor:
    key = str(device)
    k = _SSIM_KERNEL_CACHE.get(key)
    if k is not None:
        return k
    coords = torch.arange(11, dtype=torch.float32, device=device) - 5.0
    g = torch.exp(-(coords ** 2) / (2.0 * 1.5 ** 2))
    g = g / g.sum()
    k2d = (g[:, None] * g[None, :])[None, None]
    _SSIM_KERNEL_CACHE[key] = k2d
    return k2d


def windowed_ssim_loss(comp: torch.Tensor, gt: torch.Tensor, miss_mask: torch.Tensor) -> torch.Tensor:
    """Differentiable 11x11 Gaussian SSIM loss weighted toward missing pixels."""
    k = _get_ssim_kernel(comp.device)
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    mu_x = F.conv2d(comp, k, padding=5)
    mu_y = F.conv2d(gt, k, padding=5)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y
    sig_x2 = (F.conv2d(comp * comp, k, padding=5) - mu_x2).clamp(min=0.0)
    sig_y2 = (F.conv2d(gt * gt, k, padding=5) - mu_y2).clamp(min=0.0)
    sig_xy = F.conv2d(comp * gt, k, padding=5) - mu_xy
    ssim_map = ((2.0 * mu_xy + c1) * (2.0 * sig_xy + c2)) / (
        (mu_x2 + mu_y2 + c1) * (sig_x2 + sig_y2 + c2) + 1e-8
    )
    loss_map = (1.0 - ssim_map).clamp(min=0.0)
    # Weight missing pixels 3x more than observed context
    w = 1.0 + 2.0 * miss_mask
    return (loss_map * w).sum() / w.sum().clamp(min=1.0)


def pairwise_rank_loss(
    scale: torch.Tensor,
    err: torch.Tensor,
    miss_mask: torch.Tensor,
    n_pairs: int = 512,
) -> torch.Tensor:
    """Error-weighted differentiable pairwise ranking loss on missing pixels (targets u_r / rank order)."""
    B = scale.shape[0]
    losses = []
    for i in range(B):
        m = miss_mask[i, 0] > 0.5
        e = err[i, 0][m]
        s = scale[i, 0][m]
        n = e.numel()
        if n < 32:
            continue
        idx1 = torch.randint(0, n, (n_pairs,), device=scale.device)
        idx2 = torch.randint(0, n, (n_pairs,), device=scale.device)
        de = e[idx1] - e[idx2]
        ds = s[idx1] - s[idx2]
        sgn = torch.sign(de)
        abs_de = torch.abs(de)
        valid = abs_de > 1e-4
        if not valid.any():
            continue
        e_std = e.std().clamp(min=1e-4)
        s_std = s.std().clamp(min=1e-4)
        margin = sgn[valid] * (ds[valid] / s_std)
        weights = (abs_de[valid] / e_std).clamp(max=4.0)
        l_i = (F.softplus(-2.0 * margin) * weights).sum() / weights.sum().clamp(min=1e-6)
        losses.append(l_i)
    if not losses:
        return scale.new_tensor(0.0)
    return torch.stack(losses).mean()


def laplace_crps_loss(scale: torch.Tensor, err: torch.Tensor, miss_mask: torch.Tensor) -> torch.Tensor:
    """Closed-form strictly proper CRPS for zero-mean Laplace(0, b): CRPS(b, e) = e + b * (exp(-e/b) - 3/4)."""
    ratio = (err / scale).clamp(max=20.0)
    crps = err + scale * (torch.exp(-ratio) - 0.75)
    n_miss = miss_mask.sum(dim=(1, 2, 3)).clamp(min=1.0)
    return ((crps * miss_mask).sum(dim=(1, 2, 3)) / n_miss).mean()


def compute_specialist_loss(
    spec_name: str,
    mu: torch.Tensor,
    scale: torch.Tensor,
    gt: torch.Tensor,
    miss_mask: torch.Tensor,
    obs_mask: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute specialist-specific composite loss."""
    diff = mu - gt
    abs_diff = torch.abs(diff)
    n_miss = miss_mask.sum(dim=(1, 2, 3)).clamp(min=1.0)
    n_obs = obs_mask.sum(dim=(1, 2, 3)).clamp(min=1.0)

    l1_miss = ((abs_diff * miss_mask).sum(dim=(1, 2, 3)) / n_miss).mean()
    charb_miss = ((torch.sqrt(diff * diff + 1e-6) * miss_mask).sum(dim=(1, 2, 3)) / n_miss).mean()
    l1_obs = ((abs_diff * obs_mask).sum(dim=(1, 2, 3)) / n_obs).mean()
    mse_per = (diff * diff * miss_mask).sum(dim=(1, 2, 3)) / n_miss
    rmse_miss = torch.sqrt(mse_per + 1e-6).mean()
    l_log_mse = torch.log10(mse_per + 1e-5).mean()

    comp = obs_mask * gt + miss_mask * mu
    gx_p, gy_p = sobel_grads(comp)
    gx_g, gy_g = sobel_grads(gt)
    l_grad = F.l1_loss(gx_p, gx_g) + F.l1_loss(gy_p, gy_g)

    err_det = abs_diff.detach().clamp(min=1e-4, max=2.0)
    b = scale.clamp(min=1e-3, max=2.0)
    l_nll = ((((err_det / b) + torch.log(b)) * miss_mask).sum(dim=(1, 2, 3)) / n_miss).mean()
    l_corr = masked_pearson_loss(b, err_det, miss_mask)

    l_rad = mu.new_tensor(0.0)
    l_fft = mu.new_tensor(0.0)
    l_lap = mu.new_tensor(0.0)
    l_ssim = mu.new_tensor(0.0)
    l_rank = mu.new_tensor(0.0)
    l_crps = mu.new_tensor(0.0)

    if spec_name == "ckpt_psnr":
        l_ssim = windowed_ssim_loss(comp, gt, miss_mask)
        total = (
            1.1 * charb_miss
            + 0.05 * l1_obs
            + 1.6 * rmse_miss
            + 0.03 * l_log_mse
            + 0.35 * l_ssim
            + 0.25 * l_grad
            + 0.06 * l_nll
            + 0.02 * l_corr
        )
    elif spec_name == "ckpt_spec":
        l_lap = F.l1_loss(laplacian_2d(comp), laplacian_2d(gt))
        comp_zm = comp - comp.mean(dim=(-2, -1), keepdim=True)
        gt_zm = gt - gt.mean(dim=(-2, -1), keepdim=True)
        fp_c = torch.fft.rfft2(comp_zm.float(), norm="ortho")
        fg_c = torch.fft.rfft2(gt_zm.float(), norm="ortho")
        f_p = torch.log1p(torch.sqrt(fp_c.real ** 2 + fp_c.imag ** 2 + 1e-8))
        f_g = torch.log1p(torch.sqrt(fg_c.real ** 2 + fg_c.imag ** 2 + 1e-8))
        l_fft = F.l1_loss(f_p, f_g)
        l_rad = radial_psd_loss(comp, gt)
        total = (
            1.0 * l1_miss
            + 0.05 * l1_obs
            + 1.0 * rmse_miss
            + 0.015 * l_log_mse
            + 0.65 * l_grad
            + 0.30 * l_lap
            + 0.18 * l_fft
            + 0.22 * l_rad
            + 0.06 * l_nll
            + 0.02 * l_corr
        )
    elif spec_name == "ckpt_unc":
        l_rad = radial_psd_loss(comp, gt)
        l_crps = laplace_crps_loss(b, err_det, miss_mask)
        l_rank = pairwise_rank_loss(b, err_det, miss_mask, n_pairs=512)
        l_log_b = ((F.smooth_l1_loss(torch.log(b), torch.log(err_det), reduction="none") * miss_mask).sum(dim=(1, 2, 3)) / n_miss).mean()
        # Keep gentle mean-fidelity anchor while strongly optimizing uncertainty ranking & calibration
        total = (
            1.0 * l1_miss
            + 0.05 * l1_obs
            + 1.3 * rmse_miss
            + 0.02 * l_log_mse
            + 0.55 * l_grad
            + 0.025 * l_rad
            + 0.35 * l_nll
            + 2.50 * l_crps
            + 0.85 * l_corr
            + 0.35 * l_rank
            + 0.20 * l_log_b
        )
    elif spec_name == "ckpt_heavy":
        l_lap = F.l1_loss(laplacian_2d(comp), laplacian_2d(gt))
        comp_zm = comp - comp.mean(dim=(-2, -1), keepdim=True)
        gt_zm = gt - gt.mean(dim=(-2, -1), keepdim=True)
        fp_c = torch.fft.rfft2(comp_zm.float(), norm="ortho")
        fg_c = torch.fft.rfft2(gt_zm.float(), norm="ortho")
        f_p = torch.log1p(torch.sqrt(fp_c.real ** 2 + fp_c.imag ** 2 + 1e-8))
        f_g = torch.log1p(torch.sqrt(fg_c.real ** 2 + fg_c.imag ** 2 + 1e-8))
        l_fft = F.l1_loss(f_p, f_g)
        l_rad = radial_psd_loss(comp, gt)
        total = (
            1.0 * charb_miss
            + 0.05 * l1_obs
            + 1.4 * rmse_miss
            + 0.025 * l_log_mse
            + 0.55 * l_grad
            + 0.16 * l_lap
            + 0.08 * l_fft
            + 0.08 * l_rad
            + 0.14 * l_nll
            + 0.08 * l_corr
        )
    else:
        raise ValueError(f"Unknown specialist: {spec_name}")

    return total, {
        "l1": float(l1_miss.item()),
        "rmse": float(rmse_miss.item()),
        "rad_psd": float(l_rad.item()),
        "ssim": float(l_ssim.item()),
        "unc_nll": float(l_nll.item()),
        "unc_corr": float(l_corr.item()),
        "unc_rank": float(l_rank.item()),
        "unc_crps": float(l_crps.item()),
    }


# ---------------------------------------------------------------------------
# Fast Batched Exact-Mask Val Evaluator (Zero Leakage, Sequence-Balanced + Full)
# ---------------------------------------------------------------------------

def _precompute_val_exact(args):
    """Precompute exact calibrate_masked.py real-scar Val sample."""
    img_idx, m_info, arr_raw, r_idx, r_name, seed = args
    gt = arr_raw.astype(np.float64)
    H, W = gt.shape
    mask = make_exact_test_mask((H, W), r_name, seed=seed, scar_mod=None)
    obs = ~mask
    dmg = np.where(mask, 0.0, gt)
    obs_lo = float(np.min(gt[obs]))
    obs_hi = float(np.max(gt[obs]))
    obs_range = max(obs_hi - obs_lo, 1e-6)
    rts_mu, rts_std = kalman_rts_reconstruct_2d(dmg, mask)
    gt_n = ((gt - obs_lo) / obs_range).astype(np.float32)
    rts_mu_n = ((rts_mu - obs_lo) / obs_range).astype(np.float32)
    rts_std_n = (rts_std / obs_range).astype(np.float32)
    edt_n = np.clip(distance_transform_edt(mask) / 8.0, 0.0, 4.0).astype(np.float32)
    return {
        "img_idx": img_idx,
        "filename": m_info["filename"],
        "sequence": m_info["sequence"],
        "recipe": r_name,
        "shape": (H, W),
        "gt_n": gt_n,
        "mask": mask,
        "rts_mu_n": rts_mu_n,
        "rts_std_n": rts_std_n,
        "edt_n": edt_n,
        "gt_data_range": float(gt.max() - gt.min()) or 1.0,
        "obs_range": float(obs_range),
    }


def build_batched_val_groups(val_samples: list[dict], batch_size: int = 24) -> list[dict]:
    """Group precomputed Val samples by (H, W) into padded tensor batches for fast MPS eval."""
    by_shape: dict[tuple[int, int], list[dict]] = {}
    for s in val_samples:
        by_shape.setdefault(s["shape"], []).append(s)

    batches = []
    for (H, W), items in by_shape.items():
        pad_h = (16 - H % 16) % 16
        pad_w = (16 - W % 16) % 16
        for start in range(0, len(items), batch_size):
            chunk = items[start : start + batch_size]
            xs, ms, ps = [], [], []
            for s in chunk:
                obs_f = (~s["mask"]).astype(np.float32)
                xs.append((s["gt_n"] * obs_f)[None])
                ms.append(obs_f[None])
                ps.append(np.stack([s["rts_mu_n"], s["rts_std_n"], obs_f, s["edt_n"]], axis=0))
            xt = torch.from_numpy(np.stack(xs, axis=0))
            mt = torch.from_numpy(np.stack(ms, axis=0))
            pt = torch.from_numpy(np.stack(ps, axis=0))
            if pad_h or pad_w:
                xt = F.pad(xt, (0, pad_w, 0, pad_h), mode="reflect")
                mt = F.pad(mt, (0, pad_w, 0, pad_h), mode="reflect")
                pt = F.pad(pt, (0, pad_w, 0, pad_h), mode="reflect")
            batches.append({
                "H": H,
                "W": W,
                "xt": xt,
                "mt": mt,
                "pt": pt,
                "items": chunk,
            })
    return batches


@torch.no_grad()
def evaluate_val_batched(
    model: nn.Module,
    val_batches: list[dict],
    device: torch.device,
    use_tta: bool = False,
) -> tuple[dict, float]:
    """Fast batched exact-mask Val evaluation reporting both unweighted (all cases) and
    sequence-balanced metrics across all 4 Val sequences."""
    model.eval()
    psnrs, specs, urs, covs_raw = [], [], [], []
    seqs, recipes = [], []
    all_ratios = []
    by_recipe: dict[str, dict[str, list[float]]] = {
        r: {"psnr": [], "spec": [], "ur": []} for r in TEST_MASK_RECIPES.keys()
    }

    for b in val_batches:
        H, W = b["H"], b["W"]
        xt = b["xt"].to(device)
        mt = b["mt"].to(device)
        pt = b["pt"].to(device)
        if use_tta:
            xt_c = torch.cat([xt, torch.flip(xt, [-1])], dim=0)
            mt_c = torch.cat([mt, torch.flip(mt, [-1])], dim=0)
            pt_c = torch.cat([pt, torch.flip(pt, [-1])], dim=0)
            mu_c, sc_c = model(xt_c, mt_c, pt_c)
            bsz = xt.shape[0]
            mu1, sc1 = mu_c[:bsz], sc_c[:bsz]
            mu2f = torch.flip(mu_c[bsz:], [-1])
            sc2f = torch.flip(sc_c[bsz:], [-1])
            mu_n = 0.5 * (mu1 + mu2f)
            sc_n = 0.5 * (sc1 + sc2f)
            ep = 0.5 * torch.abs(mu1 - mu2f)
            sc_n = torch.sqrt(sc_n ** 2 + (0.5 * ep) ** 2)
        else:
            mu_n, sc_n = model(xt, mt, pt)

        mu_np = np.clip(mu_n[:, 0, :H, :W].cpu().numpy(), 0.0, 1.0)
        sc_np = sc_n[:, 0, :H, :W].cpu().numpy() * LAPLACE_TO_GAUSS90

        for j, s in enumerate(b["items"]):
            gt_n = s["gt_n"]
            mask = s["mask"]
            pred_n = mu_np[j]
            std_n = sc_np[j]
            dr_ratio = s["gt_data_range"] / max(s["obs_range"], 1e-6)
            err = np.abs(gt_n[mask] - pred_n[mask])
            mse = float(np.mean(err ** 2))
            psnr = float(10.0 * math.log10((dr_ratio ** 2) / max(mse, 1e-12)))
            comp_n = np.where(mask, pred_n, gt_n).astype(np.float64)
            sp = _spectrum_error(gt_n.astype(np.float64), comp_n)
            u = std_n[mask]
            ur = float(np.corrcoef(u, err)[0, 1]) if (u.std() > 1e-12 and err.std() > 1e-12) else 0.0
            cov_r = float(np.mean(err <= 1.645 * u))

            psnrs.append(psnr)
            specs.append(sp)
            urs.append(ur)
            covs_raw.append(cov_r)
            seqs.append(s["sequence"])
            recipes.append(s["recipe"])
            by_recipe[s["recipe"]]["psnr"].append(psnr)
            by_recipe[s["recipe"]]["spec"].append(sp)
            by_recipe[s["recipe"]]["ur"].append(ur)

            step = max(1, err.size // 400)
            all_ratios.append(err[::step] / np.maximum(u[::step], 1e-7))

    # Sequence-balanced weights across Val sequences
    seq_counts: dict[str, int] = {}
    for sq in seqs:
        seq_counts[sq] = seq_counts.get(sq, 0) + 1
    n_seq = len(seq_counts)
    sw = np.array([1.0 / (n_seq * seq_counts[sq]) for sq in seqs], dtype=np.float64)
    sw = sw / sw.sum()

    psnr_arr = np.asarray(psnrs, dtype=np.float64)
    spec_arr = np.asarray(specs, dtype=np.float64)
    ur_arr = np.asarray(urs, dtype=np.float64)

    # Heavy-scar subset metrics (random_rows_75, undersampled_4x, line_gaps)
    heavy_mask = np.array([r in ("random_rows_75", "undersampled_4x", "line_gaps") for r in recipes], dtype=bool)
    sw_h = sw[heavy_mask]
    sw_h = sw_h / max(sw_h.sum(), 1e-12)

    cat_ratios = np.concatenate(all_ratios)
    q90 = float(np.quantile(cat_ratios, 0.90))
    sigma_cal_factor = q90 / 1.645

    metrics = {
        "val_psnr": float(np.mean(psnr_arr)),
        "val_spec_err": float(np.mean(spec_arr)),
        "val_u_r": float(np.mean(ur_arr)),
        "val_cov90_raw": float(np.mean(covs_raw)),
        "val_bal_psnr": float(np.sum(sw * psnr_arr)),
        "val_bal_spec_err": float(np.sum(sw * spec_arr)),
        "val_bal_u_r": float(np.sum(sw * ur_arr)),
        "val_heavy_bal_psnr": float(np.sum(sw_h * psnr_arr[heavy_mask])) if heavy_mask.any() else float("nan"),
        "val_heavy_bal_spec": float(np.sum(sw_h * spec_arr[heavy_mask])) if heavy_mask.any() else float("nan"),
        "val_heavy_bal_ur": float(np.sum(sw_h * ur_arr[heavy_mask])) if heavy_mask.any() else float("nan"),
        "sigma_cal_factor": float(sigma_cal_factor),
        "val_by_recipe": {
            k: {
                "psnr": float(np.mean(v["psnr"])) if v["psnr"] else float("nan"),
                "spec": float(np.mean(v["spec"])) if v["spec"] else float("nan"),
                "u_r": float(np.mean(v["ur"])) if v["ur"] else float("nan"),
            }
            for k, v in by_recipe.items()
        },
    }
    return metrics, sigma_cal_factor


def specialist_selection_score(spec_name: str, m: dict, base_m: dict) -> float:
    """Val-only checkpoint selection score tailored to each specialist (with safety penalty against collapse)."""
    psnr_drop = max(0.0, base_m["val_bal_psnr"] - m["val_bal_psnr"])
    if spec_name == "ckpt_psnr":
        return m["val_bal_psnr"] + 0.5 * m["val_psnr"]
    if spec_name == "ckpt_spec":
        # Strongly minimize SpecErr while preventing severe PSNR collapse (>0.35 dB)
        penalty = max(0.0, psnr_drop - 0.35) * 0.5
        return -m["val_bal_spec_err"] - 0.5 * m["val_spec_err"] - penalty
    if spec_name == "ckpt_unc":
        # Strongly maximize u_r while keeping PSNR within 0.25 dB of theta_0
        penalty = max(0.0, psnr_drop - 0.25) * 0.5
        return m["val_bal_u_r"] + 0.5 * m["val_u_r"] - penalty
    if spec_name == "ckpt_heavy":
        return m["val_heavy_bal_psnr"] - 3.0 * m["val_heavy_bal_spec"] + 1.5 * m["val_heavy_bal_ur"]
    raise ValueError(f"Unknown specialist: {spec_name}")


def train_one_specialist(
    spec_name: str,
    init_payload: dict,
    train_samples: list[dict],
    val_batches: list[dict],
    base_val_m: dict,
    device: torch.device,
    out_dir: Path,
    pack_sha256: str,
    epochs: int = 6,
    batch_size: int = 24,
    crop_hw: tuple[int, int] = (160, 192),
    seed: int = 1001,
    dry_run: bool = False,
) -> dict:
    t0 = time.perf_counter()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    cfg = init_payload["config"]
    base_ch = int(cfg["base_ch"])
    dropout = float(cfg.get("dropout", 0.10))

    model = PConvUNetUnc(base_ch=base_ch, dropout=dropout).to(device)
    model.load_state_dict({k: v.float() for k, v in init_payload["state_dict"].items()})
    ema_model = copy.deepcopy(model).eval()

    train_ds = PrecomputedInpaintDataset(train_samples, crop_size=crop_hw, augment=True)
    train_loader = DataLoader(
        train_ds,
        batch_size=min(batch_size, len(train_ds)),
        shuffle=True,
        num_workers=0,  # MPS-safe
        pin_memory=False,
        drop_last=not dry_run,
    )

    # Low LR to remain in linear mode-connectivity basin around theta_0
    if spec_name == "ckpt_psnr":
        base_lr = 8e-5
        param_groups = [{"params": list(model.parameters()), "lr": base_lr}]
    elif spec_name == "ckpt_spec":
        base_lr = 9e-5
        param_groups = [{"params": list(model.parameters()), "lr": base_lr}]
    elif spec_name == "ckpt_unc":
        # Differential LR: gentle backbone + faster dec1/head_scale specialization
        base_lr = 2.5e-5
        unc_lr = 2.5e-4
        unc_params, back_params = [], []
        for name, p in model.named_parameters():
            if name.startswith(("head_scale.", "dec1_proj.", "dec1a.", "dec1b.")):
                unc_params.append(p)
            else:
                back_params.append(p)
        param_groups = [
            {"params": back_params, "lr": base_lr},
            {"params": unc_params, "lr": unc_lr},
        ]
    elif spec_name == "ckpt_heavy":
        base_lr = 8e-5
        param_groups = [{"params": list(model.parameters()), "lr": base_lr}]
    else:
        raise ValueError(spec_name)

    opt = torch.optim.AdamW(param_groups, weight_decay=1e-4)
    n_ep = 1 if dry_run else epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_ep, eta_min=1e-5)

    best_sel = -1e18
    best_state = None
    best_metrics = None
    best_sf = 1.0
    best_ep = 0
    history = []

    print(f"\n==================== Training {spec_name} ({n_ep} epochs, seed={seed}) ====================", flush=True)
    for ep in range(1, n_ep + 1):
        model.train()
        ep_t0 = time.perf_counter()
        loss_sum = 0.0
        n_batches = 0
        for x_m, obs_f, prior, gt_n, miss_m in train_loader:
            # MPS fix: non_blocking=False strictly on MPS
            x_m = x_m.to(device, non_blocking=False)
            obs_f = obs_f.to(device, non_blocking=False)
            prior = prior.to(device, non_blocking=False)
            gt_n = gt_n.to(device, non_blocking=False)
            miss_m = miss_m.to(device, non_blocking=False)

            opt.zero_grad(set_to_none=True)
            mu_p, sc_p = model(x_m, obs_f, prior)
            loss, _ = compute_specialist_loss(spec_name, mu_p.float(), sc_p.float(), gt_n, miss_m, obs_f)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss in {spec_name} at ep {ep}, batch {n_batches + 1}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt.step()

            update_ema(ema_model, model, decay=0.97)
            loss_sum += float(loss.item())
            n_batches += 1

        sched.step()
        avg_loss = loss_sum / max(n_batches, 1)

        val_m, sf = evaluate_val_batched(ema_model, val_batches, device, use_tta=False)
        sel = specialist_selection_score(spec_name, val_m, base_val_m)
        is_best = sel > best_sel
        if is_best:
            best_sel = sel
            best_ep = ep
            best_state = {k: v.detach().cpu().half() for k, v in ema_model.state_dict().items()}
            best_metrics = val_m
            best_sf = sf
        ep_sec = time.perf_counter() - ep_t0
        history.append({
            "epoch": ep,
            "train_loss": avg_loss,
            "sel_score": sel,
            "ep_sec": ep_sec,
            "val_psnr": val_m["val_psnr"],
            "val_spec_err": val_m["val_spec_err"],
            "val_u_r": val_m["val_u_r"],
            "val_bal_psnr": val_m["val_bal_psnr"],
            "val_bal_spec_err": val_m["val_bal_spec_err"],
            "val_bal_u_r": val_m["val_bal_u_r"],
        })
        print(
            f"  [{spec_name:10s} ep {ep:2d}/{n_ep}] loss={avg_loss:+.4f} | "
            f"bal(PSNR={val_m['val_bal_psnr']:6.3f}, Spec={val_m['val_bal_spec_err']:.4f}, u_r={val_m['val_bal_u_r']:.4f}) | "
            f"all(PSNR={val_m['val_psnr']:6.3f}, Spec={val_m['val_spec_err']:.4f}, u_r={val_m['val_u_r']:.4f}) | "
            f"{ep_sec:.1f}s{' *BEST*' if is_best else ''}",
            flush=True,
        )

    # Evaluate best specialist checkpoint with exact 2-way flip TTA on full Val
    best_model = PConvUNetUnc(base_ch=base_ch, dropout=dropout).to(device)
    best_model.load_state_dict({k: v.float() for k, v in best_state.items()})
    val_tta_m, sf_tta = evaluate_val_batched(best_model, val_batches, device, use_tta=True)

    # Measure L2 task-vector norm ||theta_k - theta_0||_2 / ||theta_0||_2 (basin proximity check)
    sq_diff = 0.0
    sq_base = 0.0
    for k, v0 in init_payload["state_dict"].items():
        d = best_state[k].float() - v0.float()
        sq_diff += float(torch.sum(d * d).item())
        sq_base += float(torch.sum(v0.float() * v0.float()).item())
    rel_l2 = math.sqrt(sq_diff / max(sq_base, 1e-12))

    print(
        f"  --> [{spec_name}] BEST ep={best_ep} (TTA Val) | "
        f"bal(PSNR={val_tta_m['val_bal_psnr']:.3f}, Spec={val_tta_m['val_bal_spec_err']:.4f}, u_r={val_tta_m['val_bal_u_r']:.4f}) | "
        f"all(PSNR={val_tta_m['val_psnr']:.3f}, Spec={val_tta_m['val_spec_err']:.4f}, u_r={val_tta_m['val_u_r']:.4f}) | "
        f"rel_L2_drift={rel_l2:.4f}",
        flush=True,
    )

    out_ckpt = out_dir / f"{spec_name}.pt"
    payload = {
        "config": {
            "arch": "PConvUNetUnc",
            "version": f"wsm_specialist_{spec_name}",
            "specialist": spec_name,
            "base_ch": base_ch,
            "dropout": dropout,
            "n_params": sum(p.numel() for p in model.parameters()),
            "seed": seed,
            "epochs": n_ep,
            "best_epoch": best_ep,
            "init_ckpt": "spikes/1.2-epfl-inpainting/weights/pconv_unet_unc_best.pt",
            "train_images": 380 if not dry_run else 4,
            "val_images": 84 if not dry_run else 4,
            "test_images_seen": 0,
            "val_images_seen_in_grad": 0,
            "train_val_pack_sha256": pack_sha256,
            "rel_l2_drift_from_theta0": rel_l2,
        },
        "sigma_cal_factor_notta": float(best_sf),
        "sigma_cal_factor_tta": float(sf_tta),
        "val_metrics_notta": best_metrics,
        "val_metrics_tta": val_tta_m,
        "train_wall_seconds": time.perf_counter() - t0,
        "gpu_name": "Apple Silicon MPS" if device.type == "mps" else str(device),
        "state_dict": best_state,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_ckpt)
    return {
        "specialist": spec_name,
        "ckpt_path": str(out_ckpt),
        "best_epoch": best_ep,
        "rel_l2_drift_from_theta0": rel_l2,
        "train_wall_seconds": payload["train_wall_seconds"],
        "val_metrics_notta": best_metrics,
        "val_metrics_tta": val_tta_m,
        "history": history,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-npz", default="/tmp/mic3-spike-102/bench_v2/train_val_pack.npz")
    ap.add_argument("--init-ckpt", default="spikes/1.2-epfl-inpainting/weights/pconv_unet_unc_best.pt")
    ap.add_argument("--out-dir", default="tmp/wsm_specialists")
    ap.add_argument("--out-log", default="spikes/1.2-epfl-inpainting/logs/wsm_specialists_log.json")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--device", default="mps", choices=["mps", "cpu", "cuda"])
    ap.add_argument("--workers", type=int, default=min(10, os.cpu_count() or 4))
    ap.add_argument("--specialists", nargs="+", default=["ckpt_psnr", "ckpt_spec", "ckpt_unc", "ckpt_heavy"])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    t_all = time.perf_counter()
    device = torch.device(args.device)
    pack_sha = _file_sha256(args.data_npz)
    init_payload = torch.load(args.init_ckpt, map_location="cpu", weights_only=True)
    print(
        f"[wsm_train] Shared warm-start theta_0={args.init_ckpt} | device={device} | "
        f"epochs={args.epochs} | bs={args.batch_size} | pack_sha256={pack_sha[:12]}",
        flush=True,
    )

    pack = np.load(args.data_npz)
    meta = json.loads(str(pack["meta_json"]))
    train_meta = meta["train"][:4] if args.dry_run else meta["train"]
    val_meta = meta["val"][:4] if args.dry_run else meta["val"]
    train_imgs = [pack[m["key"]] for m in train_meta]
    val_imgs = [pack[m["key"]] for m in val_meta]
    print(
        f"[wsm_train] Loaded {len(train_imgs)} train images, {len(val_imgs)} val images (0 test images)",
        flush=True,
    )

    # Precompute Train pools (standard subgroup-balanced + heavy-scar subgroup-balanced) and exact Val pool
    t_pre = time.perf_counter()
    std_jobs, heavy_jobs = [], []
    for i, (m_info, arr) in enumerate(zip(train_meta, train_imgs)):
        if args.dry_run:
            n_masks = 2
        else:
            seq = m_info["sequence"]
            if seq.startswith("seq_2022"):
                n_masks = 18
            elif seq == "seq_gwy_0xx_1":
                n_masks = 9
            else:
                n_masks = 5
        for k in range(n_masks):
            r_std = TRAIN_RECIPES[k % 5] if (k % 3 != 2) else TRAIN_RECIPES[k % len(TRAIN_RECIPES)]
            std_jobs.append((i, arr, r_std, 2026 * 1000 + i * 53 + k))
            r_hvy = HEAVY_RECIPES[(i + k) % len(HEAVY_RECIPES)]
            heavy_jobs.append((i, arr, r_hvy, 3026 * 1000 + i * 53 + k))

    recipes = list(TEST_MASK_RECIPES.keys())
    val_jobs = []
    for img_idx, (m_info, arr) in enumerate(zip(val_meta, val_imgs)):
        for r_idx, r_name in enumerate(recipes):
            item_seed = 42 + 50000 + img_idx * 100 + r_idx
            val_jobs.append((img_idx, m_info, arr, r_idx, r_name, item_seed))

    if args.dry_run or args.workers <= 1:
        std_samples = [_precompute_one_sample(j) for j in std_jobs]
        heavy_samples = [_precompute_one_sample(j) for j in heavy_jobs]
        val_samples = [_precompute_val_exact(j) for j in val_jobs]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            std_samples = list(ex.map(_precompute_one_sample, std_jobs, chunksize=16))
            heavy_samples = list(ex.map(_precompute_one_sample, heavy_jobs, chunksize=16))
            val_samples = list(ex.map(_precompute_val_exact, val_jobs, chunksize=8))

    val_batches = build_batched_val_groups(val_samples, batch_size=24)
    print(
        f"[wsm_train] Precomputed std={len(std_samples)}, heavy={len(heavy_samples)}, "
        f"val={len(val_samples)} pairs in {time.perf_counter() - t_pre:.1f}s",
        flush=True,
    )

    # Evaluate theta_0 baseline on exact Val
    base_model, _ = load_pconv_checkpoint(args.init_ckpt, device=device)
    base_val_notta, _ = evaluate_val_batched(base_model, val_batches, device, use_tta=False)
    base_val_tta, _ = evaluate_val_batched(base_model, val_batches, device, use_tta=True)
    print(
        f"[wsm_train] theta_0 (745ceeb) Val noTTA: bal(PSNR={base_val_notta['val_bal_psnr']:.3f}, "
        f"Spec={base_val_notta['val_bal_spec_err']:.4f}, u_r={base_val_notta['val_bal_u_r']:.4f}) | "
        f"all(PSNR={base_val_notta['val_psnr']:.3f}, Spec={base_val_notta['val_spec_err']:.4f}, u_r={base_val_notta['val_u_r']:.4f})",
        flush=True,
    )
    print(
        f"[wsm_train] theta_0 (745ceeb) Val TTA  : bal(PSNR={base_val_tta['val_bal_psnr']:.3f}, "
        f"Spec={base_val_tta['val_bal_spec_err']:.4f}, u_r={base_val_tta['val_bal_u_r']:.4f}) | "
        f"all(PSNR={base_val_tta['val_psnr']:.3f}, Spec={base_val_tta['val_spec_err']:.4f}, u_r={base_val_tta['val_u_r']:.4f})",
        flush=True,
    )

    out_dir = Path(args.out_dir)
    spec_seeds = {"ckpt_psnr": 1101, "ckpt_spec": 1202, "ckpt_unc": 1303, "ckpt_heavy": 1404}
    summary = {
        "init_ckpt": args.init_ckpt,
        "pack_sha256": pack_sha,
        "train_images": len(train_imgs),
        "val_images": len(val_imgs),
        "test_images_seen": 0,
        "theta_0_val_notta": base_val_notta,
        "theta_0_val_tta": base_val_tta,
        "specialists": {},
    }

    for sp_name in args.specialists:
        pool = heavy_samples if sp_name == "ckpt_heavy" else std_samples
        res = train_one_specialist(
            spec_name=sp_name,
            init_payload=init_payload,
            train_samples=pool,
            val_batches=val_batches,
            base_val_m=base_val_notta,
            device=device,
            out_dir=out_dir,
            pack_sha256=pack_sha,
            epochs=args.epochs,
            batch_size=args.batch_size,
            seed=spec_seeds[sp_name],
            dry_run=args.dry_run,
        )
        summary["specialists"][sp_name] = res

    summary["total_wall_seconds"] = time.perf_counter() - t_all
    if not args.dry_run:
        log_path = Path(args.out_log)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(json.dumps(summary, indent=2))
        print(f"\n[wsm_train] Saved specialist log -> {log_path} ({summary['total_wall_seconds']:.1f}s total)", flush=True)
    else:
        print(f"\n[wsm_train] DRY RUN passed in {summary['total_wall_seconds']:.1f}s!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
