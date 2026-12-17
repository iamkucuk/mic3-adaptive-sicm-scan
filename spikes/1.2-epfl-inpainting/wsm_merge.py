#!/usr/bin/env python3
"""
Fresh MIT Weight-Space Merging (WSM) Engine for Challenge 1.2 (Fill the Gaps, EPFL).

Implements three standard published gradient-free weight-merging algorithms strictly from
scratch using pure NumPy + PyTorch (zero external private code):
  1. Uniform Weight Soup (Wortsman et al., ICML 2022)
  2. DARE-TIES Merging (Yadav et al., NeurIPS 2023; Yu et al., ICML 2024):
     seeded Drop-And-REscale + magnitude trimming + sign election + disjoint mean.
  3. Layer-Wise CMA-ES Evolutionary Merging (Akiba et al., Nature Machine Intelligence 2025;
     Hansen 2016 pure-NumPy CMA-ES) over 7 semantic layer groups of `PConvUNetUnc`,
     optimizing a Val-only multi-objective Pareto score (missing-px PSNR, -SpecErr, +u_r)
     strictly on real-scar Val images (0 Test images ever touched).

Also includes automatic BatchNorm layer detection and Train-batch running-stat refresh
(verified: `PConvUNetUnc` uses 22 GroupNorm layers and 0 BatchNorm layers).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from make_benchmark import TEST_MASK_RECIPES
from pconv_model import LAPLACE_TO_GAUSS90, PConvUNetUnc, load_pconv_checkpoint
from train_wsm_specialists import (
    _precompute_val_exact,
    build_batched_val_groups,
    evaluate_val_batched,
)


# ---------------------------------------------------------------------------
# Semantic Layer Groups for PConvUNetUnc (100% parameter coverage asserted)
# ---------------------------------------------------------------------------

LAYER_GROUPS: list[tuple[str, tuple[str, ...]]] = [
    ("encoder_shallow", ("pconv1", "prior_stem", "fuse1", "enc1", "pconv2", "enc2")),
    ("encoder_deep", ("pconv3", "enc3", "pconv4", "enc4")),
    ("bottleneck", ("pconv_bot", "bot1", "bot2")),
    ("decoder_deep", ("dec4_proj", "dec4", "dec3_proj", "dec3")),
    ("decoder_shallow", ("dec2_proj", "dec2", "dec1_proj", "dec1a", "dec1b")),
    ("head_mu", ("head_mu",)),
    ("head_scale", ("head_scale",)),
]


def map_keys_to_groups(state_keys: list[str]) -> dict[str, int]:
    """Map every state_dict key to its semantic layer group index and assert 100% coverage."""
    prefix_to_gid: dict[str, int] = {}
    for gid, (_, prefixes) in enumerate(LAYER_GROUPS):
        for pref in prefixes:
            prefix_to_gid[pref] = gid

    key_to_gid: dict[str, int] = {}
    unmapped = []
    for k in state_keys:
        top = k.split(".")[0]
        if top in prefix_to_gid:
            key_to_gid[k] = prefix_to_gid[top]
        else:
            unmapped.append(k)
    if unmapped:
        raise ValueError(f"Unmapped state_dict keys in LAYER_GROUPS: {unmapped}")
    return key_to_gid


# ---------------------------------------------------------------------------
# BatchNorm Detection & Running-Stats Refresh Helper
# ---------------------------------------------------------------------------

def inspect_and_refresh_batchnorm(
    model: nn.Module,
    train_batches: list[dict] | None = None,
    device: torch.device | str = "cpu",
    verbose: bool = True,
) -> dict[str, int]:
    """Check for BatchNorm layers; if any exist, refresh running stats with 1 Train pass."""
    bn_mods = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    gn_mods = [m for m in model.modules() if isinstance(m, nn.GroupNorm)]
    if bn_mods:
        if not train_batches:
            raise RuntimeError("BatchNorm layers present but no train_batches supplied for stat refresh.")
        for m in bn_mods:
            m.reset_running_stats()
        model.train()
        with torch.no_grad():
            for b in train_batches:
                model(b["xt"].to(device), b["mt"].to(device), b["pt"].to(device))
        model.eval()
        if verbose:
            print(f"[wsm_bn] Refreshed running stats for {len(bn_mods)} BatchNorm layers over {len(train_batches)} train batches.", flush=True)
    else:
        if verbose:
            print(f"[wsm_bn] Verified 0 BatchNorm layers ({len(gn_mods)} GroupNorm layers) -> no running-stat refresh needed.", flush=True)
    return {"n_batchnorm": len(bn_mods), "n_groupnorm": len(gn_mods)}


# ---------------------------------------------------------------------------
# WSM Method 1: Uniform Weight Soup (Wortsman et al., ICML 2022)
# ---------------------------------------------------------------------------

def merge_uniform_soup(
    base_sd: dict[str, torch.Tensor],
    task_vectors: list[dict[str, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    """Uniform average of K fine-tuned specialist checkpoints: theta_0 + (1/K) * sum_k tau_k."""
    k_inv = 1.0 / float(len(task_vectors))
    merged: dict[str, torch.Tensor] = {}
    for key, base_t in base_sd.items():
        acc = base_t.clone()
        for tv in task_vectors:
            acc.add_(tv[key], alpha=k_inv)
        merged[key] = acc
    return merged


# ---------------------------------------------------------------------------
# WSM Method 2: DARE-TIES (Yadav et al. NeurIPS 2023; Yu et al. ICML 2024)
# ---------------------------------------------------------------------------

def merge_dare_ties(
    base_sd: dict[str, torch.Tensor],
    task_vectors: list[dict[str, torch.Tensor]],
    drop_p: float = 0.20,
    density: float = 0.70,
    scale_lam: float = 1.0,
    seed: int = 42,
    specialist_weights: list[float] | None = None,
) -> dict[str, torch.Tensor]:
    """Fresh MIT DARE-TIES merging:
      1. DARE: Bernoulli drop with prob `drop_p` and rescale by `1 / (1 - drop_p)` (seeded).
      2. TIES Trim: Keep top `density` fraction by magnitude per tensor.
      3. TIES Elect Sign: Coordinate-wise dominant sign by weighted signed sum.
      4. TIES Disjoint Merge: Mean of non-zero trimmed entries agreeing with elected sign.
      5. Scale by `scale_lam` and add to `base_sd`.
    """
    if not (0.0 <= drop_p < 1.0):
        raise ValueError(f"drop_p must be in [0, 1), got {drop_p}")
    if not (0.0 < density <= 1.0):
        raise ValueError(f"density must be in (0, 1], got {density}")

    n_k = len(task_vectors)
    sw = [1.0] * n_k if specialist_weights is None else list(specialist_weights)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    merged: dict[str, torch.Tensor] = {}
    keep_p = 1.0 - drop_p

    for key, base_t in base_sd.items():
        if not base_t.is_floating_point():
            merged[key] = base_t.clone()
            continue

        trimmed_list = []
        for k_idx, tv in enumerate(task_vectors):
            t = tv[key].float() * float(sw[k_idx])
            # Step 1: DARE drop & rescale
            if drop_p > 0.0:
                mask = (torch.rand(t.shape, generator=gen, dtype=torch.float32) < keep_p).to(torch.float32)
                t = (t * mask) / keep_p
            # Step 2: TIES magnitude trim (keep top `density` fraction)
            if density < 1.0 and t.numel() > 1:
                flat_abs = t.abs().reshape(-1)
                k_keep = max(1, int(math.ceil(density * flat_abs.numel())))
                if k_keep < flat_abs.numel():
                    # kthvalue finds the (N - k_keep + 1)-th smallest element
                    thresh = torch.kthvalue(flat_abs, flat_abs.numel() - k_keep + 1).values
                    t = torch.where(t.abs() >= thresh, t, torch.zeros_like(t))
            trimmed_list.append(t)

        stacked = torch.stack(trimmed_list, dim=0)  # (K, ...)
        # Step 3: Elect dominant sign per coordinate via sum of trimmed weighted deltas
        signed_sum = stacked.sum(dim=0)
        elected_sign = torch.sign(signed_sum)  # -1, 0, +1

        # Step 4: Disjoint merge (average only non-zero entries agreeing with elected sign)
        agree = (torch.sign(stacked) == elected_sign.unsqueeze(0)) & (stacked != 0.0)
        agree_f = agree.to(torch.float32)
        denom = agree_f.sum(dim=0).clamp(min=1.0)
        disjoint_mean = (stacked * agree_f).sum(dim=0) / denom

        # Step 5: Add scaled merged task vector to theta_0
        merged[key] = base_t.float() + float(scale_lam) * disjoint_mean

    return merged


# ---------------------------------------------------------------------------
# WSM Method 3: Layer-Wise Linear Task Arithmetic + Pure-NumPy Hansen CMA-ES
# ---------------------------------------------------------------------------

def merge_layerwise(
    base_sd: dict[str, torch.Tensor],
    task_vectors: list[dict[str, torch.Tensor]],
    key_to_gid: dict[str, int],
    weights_matrix: np.ndarray,
) -> dict[str, torch.Tensor]:
    """Compute layer-group weighted task arithmetic:
    theta_merged(g) = theta_0(g) + sum_{k=0}^{K-1} W[g, k] * tau_k(g).
    """
    n_k = len(task_vectors)
    merged: dict[str, torch.Tensor] = {}
    for key, base_t in base_sd.items():
        if not base_t.is_floating_point():
            merged[key] = base_t.clone()
            continue
        gid = key_to_gid[key]
        acc = base_t.clone()
        for k in range(n_k):
            wk = float(weights_matrix[gid, k])
            if abs(wk) > 1e-12:
                acc.add_(task_vectors[k][key], alpha=wk)
        merged[key] = acc
    return merged


class PureNumpyCMAES:
    """Pure-NumPy Covariance Matrix Adaptation Evolution Strategy (Hansen 2016 Tutorial).

    Minimizes f(x) over R^d with optional box clipping [low, high].
    """

    def __init__(
        self,
        x0: np.ndarray,
        sigma0: float = 0.20,
        popsize: int | None = None,
        bounds: tuple[float, float] = (-0.35, 1.35),
        seed: int = 42,
    ) -> None:
        self.mean = np.asarray(x0, dtype=np.float64).copy()
        self.dim = self.mean.size
        self.sigma = float(sigma0)
        self.low, self.high = float(bounds[0]), float(bounds[1])
        self.rng = np.random.default_rng(seed)

        # Population & recombination weights (Hansen 2016, Table 1)
        self.lam = int(popsize) if popsize is not None else int(4 + math.floor(3.0 * math.log(self.dim)))
        self.mu = self.lam // 2
        raw_w = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1, dtype=np.float64))
        self.weights = raw_w / np.sum(raw_w)
        self.mu_eff = float(1.0 / np.sum(self.weights ** 2))

        # Step-size control (CSA) parameters
        n = float(self.dim)
        self.c_sigma = (self.mu_eff + 2.0) / (n + self.mu_eff + 5.0)
        self.d_sigma = 1.0 + 2.0 * max(0.0, math.sqrt((self.mu_eff - 1.0) / (n + 1.0)) - 1.0) + self.c_sigma
        self.chi_n = math.sqrt(n) * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n))

        # Covariance matrix adaptation parameters
        self.c_c = (4.0 + self.mu_eff / n) / (n + 4.0 + 2.0 * self.mu_eff / n)
        self.c_1 = 2.0 / ((n + 1.3) ** 2 + self.mu_eff)
        self.c_mu = min(
            1.0 - self.c_1,
            2.0 * (self.mu_eff - 2.0 + 1.0 / self.mu_eff) / ((n + 2.0) ** 2 + self.mu_eff),
        )

        # Dynamic state
        self.p_c = np.zeros(self.dim, dtype=np.float64)
        self.p_sigma = np.zeros(self.dim, dtype=np.float64)
        self.C = np.eye(self.dim, dtype=np.float64)
        self.B = np.eye(self.dim, dtype=np.float64)
        self.D = np.ones(self.dim, dtype=np.float64)
        self.gen = 0
        self.best_x: np.ndarray | None = None
        self.best_f: float = float("inf")

    def _update_eigen(self) -> None:
        self.C = 0.5 * (self.C + self.C.T)
        eigvals, eigvecs = np.linalg.eigh(self.C)
        eigvals = np.maximum(eigvals, 1e-12)
        self.D = np.sqrt(eigvals)
        self.B = eigvecs

    def ask(self) -> list[np.ndarray]:
        """Sample `lam` candidate vectors from N(mean, sigma^2 C), clipped to [low, high]."""
        candidates = []
        for _ in range(self.lam):
            z = self.rng.standard_normal(self.dim)
            y = self.B @ (self.D * z)
            x = np.clip(self.mean + self.sigma * y, self.low, self.high)
            candidates.append(x)
        return candidates

    def tell(self, candidates: list[np.ndarray], fitnesses: list[float]) -> None:
        """Update mean, step-size sigma, and covariance matrix C from evaluated candidates."""
        fit = np.asarray(fitnesses, dtype=np.float64)
        order = np.argsort(fit)
        if float(fit[order[0]]) < self.best_f:
            self.best_f = float(fit[order[0]])
            self.best_x = candidates[int(order[0])].copy()

        self.gen += 1
        old_mean = self.mean.copy()
        sel_x = np.stack([candidates[int(i)] for i in order[: self.mu]], axis=0)  # (mu, d)
        self.mean = np.clip(self.weights @ sel_x, self.low, self.high)

        y_w = (self.mean - old_mean) / max(self.sigma, 1e-12)
        inv_sqrt_C_yw = self.B @ ((self.B.T @ y_w) / np.maximum(self.D, 1e-12))

        # Evolution path for step-size control
        self.p_sigma = (1.0 - self.c_sigma) * self.p_sigma + math.sqrt(
            self.c_sigma * (2.0 - self.c_sigma) * self.mu_eff
        ) * inv_sqrt_C_yw
        norm_ps = float(np.linalg.norm(self.p_sigma))

        # Heaviside stall indicator h_sigma
        denom_h = math.sqrt(max(1.0 - (1.0 - self.c_sigma) ** (2 * self.gen), 1e-12))
        h_sig = 1.0 if (norm_ps / denom_h) < (1.4 + 2.0 / (self.dim + 1.0)) * self.chi_n else 0.0

        # Evolution path for covariance matrix
        self.p_c = (1.0 - self.c_c) * self.p_c + h_sig * math.sqrt(
            self.c_c * (2.0 - self.c_c) * self.mu_eff
        ) * y_w

        # Rank-one and rank-mu covariance update
        ys = (sel_x - old_mean[None, :]) / max(self.sigma, 1e-12)  # (mu, d)
        rank_mu = (ys.T * self.weights[None, :]) @ ys
        delta_h = (1.0 - h_sig) * self.c_c * (2.0 - self.c_c)
        self.C = (
            (1.0 - self.c_1 - self.c_mu + self.c_1 * delta_h) * self.C
            + self.c_1 * np.outer(self.p_c, self.p_c)
            + self.c_mu * rank_mu
        )

        # Step-size update
        self.sigma *= math.exp((self.c_sigma / self.d_sigma) * (norm_ps / self.chi_n - 1.0))
        self.sigma = float(np.clip(self.sigma, 1e-4, 1.0))
        self._update_eigen()


# ---------------------------------------------------------------------------
# Fast GPU-Accelerated Exact Val Pareto Evaluator for CMA-ES Search
# ---------------------------------------------------------------------------

def _build_radial_matrix_exact(H: int, W: int, device: torch.device) -> torch.Tensor:
    """Exact match to metrics_utils._radial_psd using integer radius binning around (H//2, W//2)."""
    y = torch.arange(H, device=device, dtype=torch.float32) - (H // 2)
    x = torch.arange(W, device=device, dtype=torch.float32) - (W // 2)
    r = torch.sqrt(y[:, None] ** 2 + x[None, :] ** 2).long()
    n = min(H, W) // 2
    n_bins = max(1, n - 1)
    w_rad = torch.zeros(H * W, n_bins, device=device, dtype=torch.float32)
    r_flat = r.reshape(-1)
    for b in range(n_bins):
        m = r_flat == (b + 1)
        cnt = int(m.sum().item())
        if cnt > 0:
            w_rad[m, b] = 1.0 / float(cnt)
    return w_rad


def prepare_fast_gpu_val_batches(
    val_samples: list[dict],
    device: torch.device,
    batch_size: int = 32,
) -> list[dict]:
    """Pre-stage sequence-balanced Val subset on MPS GPU for ~2s exact-metric evaluation."""
    seq_counts: dict[str, int] = {}
    for s in val_samples:
        seq_counts[s["sequence"]] = seq_counts.get(s["sequence"], 0) + 1
    n_seq = len(seq_counts)

    by_shape: dict[tuple[int, int], list[dict]] = {}
    for s in val_samples:
        by_shape.setdefault(s["shape"], []).append(s)

    gpu_batches = []
    for (H, W), items in by_shape.items():
        pad_h = (16 - H % 16) % 16
        pad_w = (16 - W % 16) % 16
        w_rad = _build_radial_matrix_exact(H, W, device)

        for start in range(0, len(items), batch_size):
            chunk = items[start : start + batch_size]
            xs, ms, ps, gts, m_bools, drs, sws = [], [], [], [], [], [], []
            for s in chunk:
                obs_f = (~s["mask"]).astype(np.float32)
                xs.append((s["gt_n"] * obs_f)[None])
                ms.append(obs_f[None])
                ps.append(np.stack([s["rts_mu_n"], s["rts_std_n"], obs_f, s["edt_n"]], axis=0))
                gts.append(s["gt_n"])
                m_bools.append(s["mask"].astype(np.float32))
                drs.append(s["gt_data_range"] / max(s["obs_range"], 1e-6))
                sws.append(1.0 / (n_seq * seq_counts[s["sequence"]]))

            xt = torch.from_numpy(np.stack(xs, axis=0)).to(device)
            mt = torch.from_numpy(np.stack(ms, axis=0)).to(device)
            pt = torch.from_numpy(np.stack(ps, axis=0)).to(device)
            if pad_h or pad_w:
                xt = F.pad(xt, (0, pad_w, 0, pad_h), mode="reflect")
                mt = F.pad(mt, (0, pad_w, 0, pad_h), mode="reflect")
                pt = F.pad(pt, (0, pad_w, 0, pad_h), mode="reflect")

            gt_t = torch.from_numpy(np.stack(gts, axis=0)).to(device)      # (B, H, W)
            miss_t = torch.from_numpy(np.stack(m_bools, axis=0)).to(device)  # (B, H, W)
            dr_t = torch.tensor(drs, dtype=torch.float32, device=device)
            sw_t = torch.tensor(sws, dtype=torch.float32, device=device)

            # Precompute GT radial PSD once on GPU
            gt_zm = gt_t - gt_t.mean(dim=(-2, -1), keepdim=True)
            fg = torch.fft.fftshift(torch.fft.fft2(gt_zm), dim=(-2, -1))
            pg = (fg.real ** 2 + fg.imag ** 2).reshape(len(chunk), -1)
            psd_g = pg @ w_rad
            eps_g = 1e-12 * psd_g.amax(dim=1, keepdim=True).clamp(min=1e-30)
            log_psd_g = torch.log10(psd_g + eps_g)

            gpu_batches.append({
                "H": H,
                "W": W,
                "xt": xt,
                "mt": mt,
                "pt": pt,
                "gt": gt_t,
                "miss": miss_t,
                "dr": dr_t,
                "sw": sw_t,
                "w_rad": w_rad,
                "eps_g": eps_g,
                "log_psd_g": log_psd_g,
            })

    # Normalize sw across all batches so sum == 1.0
    total_sw = sum(float(b["sw"].sum().item()) for b in gpu_batches)
    for b in gpu_batches:
        b["sw"] = b["sw"] / max(total_sw, 1e-12)
    return gpu_batches


@torch.no_grad()
def fast_eval_gpu_pareto(
    model: nn.Module,
    gpu_batches: list[dict],
) -> dict[str, float]:
    """Exact batched MPS evaluation of sequence-balanced (PSNR, SpecErr, u_r) in ~1.8s."""
    model.eval()
    psnr_acc = 0.0
    spec_acc = 0.0
    ur_acc = 0.0

    for b in gpu_batches:
        H, W = b["H"], b["W"]
        mu_n, sc_n = model(b["xt"], b["mt"], b["pt"])
        pred = mu_n[:, 0, :H, :W].clamp(0.0, 1.0)
        u_map = sc_n[:, 0, :H, :W] * LAPLACE_TO_GAUSS90
        gt = b["gt"]
        miss = b["miss"]
        sw = b["sw"]

        err = torch.abs(gt - pred)
        n_miss = miss.sum(dim=(-2, -1)).clamp(min=1.0)
        mse = ((err * err) * miss).sum(dim=(-2, -1)) / n_miss
        psnr = 10.0 * torch.log10((b["dr"] ** 2) / mse.clamp(min=1e-12))

        comp = gt * (1.0 - miss) + pred * miss
        comp_zm = comp - comp.mean(dim=(-2, -1), keepdim=True)
        fc = torch.fft.fftshift(torch.fft.fft2(comp_zm), dim=(-2, -1))
        pc = (fc.real ** 2 + fc.imag ** 2).reshape(pred.shape[0], -1)
        psd_c = pc @ b["w_rad"]
        spec = torch.abs(b["log_psd_g"] - torch.log10(psd_c + b["eps_g"])).mean(dim=1)

        # Exact masked Pearson correlation per image
        u_mean = (u_map * miss).sum(dim=(-2, -1), keepdim=True) / n_miss[:, None, None]
        e_mean = (err * miss).sum(dim=(-2, -1), keepdim=True) / n_miss[:, None, None]
        um = (u_map - u_mean) * miss
        em = (err - e_mean) * miss
        num = (um * em).sum(dim=(-2, -1))
        den = torch.sqrt((um * um).sum(dim=(-2, -1)).clamp(min=1e-18) * (em * em).sum(dim=(-2, -1)).clamp(min=1e-18))
        ur = num / den

        psnr_acc += float((sw * psnr).sum().item())
        spec_acc += float((sw * spec).sum().item())
        ur_acc += float((sw * ur).sum().item())

    return {"bal_psnr": psnr_acc, "bal_spec": spec_acc, "bal_ur": ur_acc}


def pareto_fitness(
    m: dict[str, float],
    base_m: dict[str, float],
    scale_psnr: float = 0.05,
    scale_spec: float = 0.015,
    scale_ur: float = 0.005,
) -> float:
    """Multi-objective Val Pareto score (higher is better) with asymmetric regression penalties.

    Balanced to the Val specialist dynamic range (+0.05 dB PSNR ~ -0.015 SpecErr ~ +0.005 u_r).
    Rewards simultaneous gains on all 3 axes over `theta_0` while strongly penalizing any
    regression below `theta_0`.
    """
    dp = (m["bal_psnr"] - base_m["bal_psnr"]) / scale_psnr
    ds = (base_m["bal_spec"] - m["bal_spec"]) / scale_spec
    du = (m["bal_ur"] - base_m["bal_ur"]) / scale_ur

    pen = 3.0 * max(0.0, -dp) + 2.0 * max(0.0, -ds) + 2.5 * max(0.0, -du)
    return float(dp + ds + du - pen)


def select_balanced_val_subset(val_samples: list[dict], max_per_seq: int = 8) -> list[dict]:
    """Select an evenly-spaced sequence-balanced subset of Val images (all 5 recipes per image)."""
    by_seq_imgs: dict[str, list[int]] = {}
    for s in val_samples:
        lst = by_seq_imgs.setdefault(s["sequence"], [])
        if s["img_idx"] not in lst:
            lst.append(s["img_idx"])
    keep_img_idxs: set[int] = set()
    for sq, img_idxs in sorted(by_seq_imgs.items()):
        img_idxs = sorted(img_idxs)
        if len(img_idxs) <= max_per_seq:
            keep_img_idxs.update(img_idxs)
        else:
            picks = np.linspace(0, len(img_idxs) - 1, max_per_seq, dtype=int)
            keep_img_idxs.update(img_idxs[int(i)] for i in picks)
    return [s for s in val_samples if s["img_idx"] in keep_img_idxs]


def save_merged_checkpoint(
    out_path: Path,
    merged_sd: dict[str, torch.Tensor],
    base_payload: dict,
    version_tag: str,
    val_notta: dict,
    val_tta: dict,
    sf_notta: float,
    sf_tta: float,
    merge_meta: dict,
) -> None:
    cfg = dict(base_payload["config"])
    cfg["version"] = version_tag
    cfg["test_images_seen"] = 0
    cfg["wsm_merge"] = merge_meta
    payload = {
        "config": cfg,
        "sigma_cal_factor_notta": float(sf_notta),
        "sigma_cal_factor_tta": float(sf_tta),
        "val_metrics_notta": val_notta,
        "val_metrics_tta": val_tta,
        "train_wall_seconds": float(base_payload.get("train_wall_seconds", 0.0)),
        "gpu_name": "Apple Silicon MPS (WSM)",
        "state_dict": {k: v.detach().cpu().half() for k, v in merged_sd.items()},
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-npz", default="/tmp/mic3-spike-102/bench_v2/train_val_pack.npz")
    ap.add_argument("--base-ckpt", default="spikes/1.2-epfl-inpainting/weights/pconv_unet_unc_best.pt")
    ap.add_argument("--spec-dir", default="tmp/wsm_specialists")
    ap.add_argument("--out-dir", default="tmp/wsm_merged")
    ap.add_argument("--out-recipe", default="spikes/1.2-epfl-inpainting/artifacts/wsm_merge_recipe.json")
    ap.add_argument("--cma-gens", type=int, default=28)
    ap.add_argument("--cma-pop", type=int, default=12)
    ap.add_argument("--cma-sigma", type=float, default=0.22)
    ap.add_argument("--device", default="mps", choices=["mps", "cpu", "cuda"])
    ap.add_argument("--workers", type=int, default=min(10, os.cpu_count() or 4))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    device = torch.device(args.device)
    spec_names = ["ckpt_psnr", "ckpt_spec", "ckpt_unc", "ckpt_heavy"]
    spec_dir = Path(args.spec_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load theta_0 and all 4 specialist checkpoints on CPU float32
    base_payload = torch.load(args.base_ckpt, map_location="cpu", weights_only=True)
    base_sd = {k: v.float() for k, v in base_payload["state_dict"].items()}
    cfg = base_payload["config"]
    key_to_gid = map_keys_to_groups(list(base_sd.keys()))

    task_vectors: list[dict[str, torch.Tensor]] = []
    spec_sds: dict[str, dict[str, torch.Tensor]] = {}
    for sn in spec_names:
        sp = spec_dir / f"{sn}.pt"
        if not sp.exists():
            raise FileNotFoundError(f"Missing specialist checkpoint: {sp}")
        pl = torch.load(sp, map_location="cpu", weights_only=True)
        sd = {k: v.float() for k, v in pl["state_dict"].items()}
        spec_sds[sn] = sd
        tv = {k: (sd[k] - base_sd[k]) if sd[k].is_floating_point() else torch.zeros_like(sd[k]) for k in base_sd}
        task_vectors.append(tv)
    print(f"[wsm] Loaded theta_0 + {len(spec_names)} specialists ({len(LAYER_GROUPS)} layer groups)", flush=True)

    # 2. Check BatchNorm vs GroupNorm on model
    eval_model = PConvUNetUnc(base_ch=int(cfg["base_ch"]), dropout=float(cfg.get("dropout", 0.10))).to(device)
    eval_model.load_state_dict(base_sd)
    eval_model.eval()
    bn_info = inspect_and_refresh_batchnorm(eval_model, train_batches=None, device=device, verbose=True)

    # 3. Precompute strictly Val-only exact real-mask evaluation set (0 Test images)
    pack = np.load(args.data_npz)
    meta = json.loads(str(pack["meta_json"]))
    val_meta = meta["val"]
    val_imgs = [pack[m["key"]] for m in val_meta]
    recipes = list(TEST_MASK_RECIPES.keys())
    val_jobs = []
    for img_idx, (m_info, arr) in enumerate(zip(val_meta, val_imgs)):
        for r_idx, r_name in enumerate(recipes):
            item_seed = 42 + 50000 + img_idx * 100 + r_idx
            val_jobs.append((img_idx, m_info, arr, r_idx, r_name, item_seed))

    t_pre = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        val_samples = list(ex.map(_precompute_val_exact, val_jobs, chunksize=8))
    full_val_batches = build_batched_val_groups(val_samples, batch_size=24)

    sub_val_samples = select_balanced_val_subset(val_samples, max_per_seq=8)
    gpu_val_batches = prepare_fast_gpu_val_batches(sub_val_samples, device=device, batch_size=32)
    print(
        f"[wsm] Prepared Val-only eval: full={len(val_samples)} cases (84 imgs x 5 masks), "
        f"fast-search={len(sub_val_samples)} balanced cases across 4 Val seqs (0 test images) in {time.perf_counter()-t_pre:.1f}s",
        flush=True,
    )

    def _eval_sd_fast(sd: dict[str, torch.Tensor]) -> dict[str, float]:
        eval_model.load_state_dict(sd)
        return fast_eval_gpu_pareto(eval_model, gpu_val_batches)

    # Baseline anchors on fast Val search set
    base_fast = _eval_sd_fast(base_sd)
    print(
        f"[wsm] Fast Val (110 balanced) theta_0: PSNR={base_fast['bal_psnr']:.3f} | "
        f"SpecErr={base_fast['bal_spec']:.4f} | u_r={base_fast['bal_ur']:.4f} | Pareto=0.000",
        flush=True,
    )
    anchor_fast = {"theta_0": {**base_fast, "pareto": 0.0}}
    for sn in spec_names:
        mf = _eval_sd_fast(spec_sds[sn])
        pf = pareto_fitness(mf, base_fast)
        anchor_fast[sn] = {**mf, "pareto": pf}
        print(
            f"[wsm] Fast Val {sn:12s}: PSNR={mf['bal_psnr']:.3f} ({mf['bal_psnr']-base_fast['bal_psnr']:+.3f}) | "
            f"SpecErr={mf['bal_spec']:.4f} ({mf['bal_spec']-base_fast['bal_spec']:+.4f}) | "
            f"u_r={mf['bal_ur']:.4f} ({mf['bal_ur']-base_fast['bal_ur']:+.4f}) | Pareto={pf:+.3f}",
            flush=True,
        )

    # 4. WSM Method 1: Uniform Weight Soup
    soup_sd = merge_uniform_soup(base_sd, task_vectors)
    soup_fast = _eval_sd_fast(soup_sd)
    soup_pareto = pareto_fitness(soup_fast, base_fast)
    anchor_fast["uniform_soup"] = {**soup_fast, "pareto": soup_pareto}
    print(
        f"[wsm] Fast Val uniform_soup: PSNR={soup_fast['bal_psnr']:.3f} ({soup_fast['bal_psnr']-base_fast['bal_psnr']:+.3f}) | "
        f"SpecErr={soup_fast['bal_spec']:.4f} ({soup_fast['bal_spec']-base_fast['bal_spec']:+.4f}) | "
        f"u_r={soup_fast['bal_ur']:.4f} ({soup_fast['bal_ur']-base_fast['bal_ur']:+.4f}) | Pareto={soup_pareto:+.3f}",
        flush=True,
    )

    # 5. WSM Method 2: DARE-TIES (Val-only grid sweep)
    print("\n[wsm] Running DARE-TIES Val-only hyperparameter sweep...", flush=True)
    dt_grid = []
    best_dt_pareto = -1e18
    best_dt_cfg = None
    best_dt_sd = None
    for drop_p in (0.0, 0.20, 0.40):
        for density in (0.50, 0.75, 1.00):
            for scale_lam in (0.50, 0.80, 1.00):
                sd_dt = merge_dare_ties(
                    base_sd, task_vectors, drop_p=drop_p, density=density, scale_lam=scale_lam, seed=args.seed
                )
                mf = _eval_sd_fast(sd_dt)
                pf = pareto_fitness(mf, base_fast)
                row = {"drop_p": drop_p, "density": density, "scale_lam": scale_lam, **mf, "pareto": pf}
                dt_grid.append(row)
                if pf > best_dt_pareto:
                    best_dt_pareto = pf
                    best_dt_cfg = row
                    best_dt_sd = sd_dt
    print(
        f"[wsm] Best DARE-TIES on Val: drop_p={best_dt_cfg['drop_p']}, density={best_dt_cfg['density']}, "
        f"lam={best_dt_cfg['scale_lam']} | PSNR={best_dt_cfg['bal_psnr']:.3f} | "
        f"Spec={best_dt_cfg['bal_spec']:.4f} | u_r={best_dt_cfg['bal_ur']:.4f} | Pareto={best_dt_pareto:+.3f}",
        flush=True,
    )

    # 6. WSM Method 3: Layer-Wise CMA-ES Evolutionary Merging
    n_g = len(LAYER_GROUPS)
    n_k = len(spec_names)
    dim = n_g * n_k
    x0 = np.full(dim, 1.0 / n_k, dtype=np.float64)

    cma = PureNumpyCMAES(
        x0=x0,
        sigma0=args.cma_sigma,
        popsize=args.cma_pop,
        bounds=(-0.35, 1.35),
        seed=args.seed,
    )
    print(
        f"\n[wsm] Running Layer-Wise CMA-ES ({args.cma_gens} gens x pop {args.cma_pop} = {args.cma_gens*args.cma_pop} evals, "
        f"dim={dim} = {n_g} groups x {n_k} specialists) strictly on Val...",
        flush=True,
    )

    cma_history = []
    best_cma_pareto = -1e18
    best_cma_w = x0.copy()
    best_cma_metrics = None

    # Evaluate initial seed x0 directly so best is always >= initial seed
    init_sd = merge_layerwise(base_sd, task_vectors, key_to_gid, x0.reshape(n_g, n_k))
    init_m = _eval_sd_fast(init_sd)
    init_p = pareto_fitness(init_m, base_fast)
    best_cma_pareto = init_p
    best_cma_metrics = init_m
    print(
        f"  [CMA gen  0/{args.cma_gens}] init x0 | PSNR={init_m['bal_psnr']:.3f} | "
        f"Spec={init_m['bal_spec']:.4f} | u_r={init_m['bal_ur']:.4f} | Pareto={init_p:+.3f}",
        flush=True,
    )

    for gen in range(1, args.cma_gens + 1):
        tg0 = time.perf_counter()
        cands = cma.ask()
        fits = []
        gen_best_p = -1e18
        gen_best_m = None
        for x in cands:
            w_mat = x.reshape(n_g, n_k)
            sd_c = merge_layerwise(base_sd, task_vectors, key_to_gid, w_mat)
            mc = _eval_sd_fast(sd_c)
            pc = pareto_fitness(mc, base_fast)
            fits.append(-pc)  # CMA-ES minimizes
            if pc > gen_best_p:
                gen_best_p = pc
                gen_best_m = mc
            if pc > best_cma_pareto:
                best_cma_pareto = pc
                best_cma_w = x.copy()
                best_cma_metrics = mc

        cma.tell(cands, fits)
        dt_g = time.perf_counter() - tg0
        cma_history.append({
            "gen": gen,
            "sigma": float(cma.sigma),
            "gen_best_pareto": float(gen_best_p),
            "gen_mean_pareto": float(-np.mean(fits)),
            "overall_best_pareto": float(best_cma_pareto),
            "best_bal_psnr": float(best_cma_metrics["bal_psnr"]),
            "best_bal_spec": float(best_cma_metrics["bal_spec"]),
            "best_bal_ur": float(best_cma_metrics["bal_ur"]),
            "gen_sec": dt_g,
        })
        print(
            f"  [CMA gen {gen:2d}/{args.cma_gens}] sigma={cma.sigma:.3f} | gen_best={gen_best_p:+.3f} | "
            f"BEST={best_cma_pareto:+.3f} (PSNR={best_cma_metrics['bal_psnr']:.3f}, "
            f"Spec={best_cma_metrics['bal_spec']:.4f}, u_r={best_cma_metrics['bal_ur']:.4f}) | {dt_g:.1f}s",
            flush=True,
        )

    best_cma_w_mat = best_cma_w.reshape(n_g, n_k)
    cma_sd = merge_layerwise(base_sd, task_vectors, key_to_gid, best_cma_w_mat)

    print("\n[wsm] Learned Layer-Wise CMA-ES Merge Coefficients (theta_0 + sum_k w[g,k] * tau_k):")
    w_table = {}
    for gid, (gname, _) in enumerate(LAYER_GROUPS):
        row_w = {spec_names[k]: round(float(best_cma_w_mat[gid, k]), 4) for k in range(n_k)}
        w_table[gname] = row_w
        print(f"  {gname:16s}: {row_w}", flush=True)

    # 7. Full 420-Case Exact Val + TTA Verification for ALL Merged Candidates & Anchors
    print("\n[wsm] Evaluating ALL candidates on FULL 420-case Val (84 Val imgs x 5 exact masks, TTA=True)...", flush=True)
    full_val_summary: dict[str, dict[str, Any]] = {}
    candidates_to_verify = [
        ("theta_0", base_sd),
        ("ckpt_psnr", spec_sds["ckpt_psnr"]),
        ("ckpt_spec", spec_sds["ckpt_spec"]),
        ("ckpt_unc", spec_sds["ckpt_unc"]),
        ("ckpt_heavy", spec_sds["ckpt_heavy"]),
        ("uniform_soup", soup_sd),
        ("dare_ties", best_dt_sd),
        ("cma_es_layerwise", cma_sd),
    ]

    full_base_tta = None
    for cname, csd in candidates_to_verify:
        eval_model.load_state_dict(csd)
        m_notta, sf_notta = evaluate_val_batched(eval_model, full_val_batches, device, use_tta=False)
        m_tta, sf_tta = evaluate_val_batched(eval_model, full_val_batches, device, use_tta=True)
        if cname == "theta_0":
            full_base_tta = {"bal_psnr": m_tta["val_bal_psnr"], "bal_spec": m_tta["val_bal_spec_err"], "bal_ur": m_tta["val_bal_u_r"]}
        pf_tta = pareto_fitness(
            {"bal_psnr": m_tta["val_bal_psnr"], "bal_spec": m_tta["val_bal_spec_err"], "bal_ur": m_tta["val_bal_u_r"]},
            full_base_tta,
        )
        full_val_summary[cname] = {
            "val_notta": m_notta,
            "val_tta": m_tta,
            "sigma_cal_factor_notta": float(sf_notta),
            "sigma_cal_factor_tta": float(sf_tta),
            "full_val_tta_pareto": float(pf_tta),
        }
        print(
            f"  [{cname:16s}] FULL Val TTA | bal(PSNR={m_tta['val_bal_psnr']:6.3f}, Spec={m_tta['val_bal_spec_err']:.4f}, "
            f"u_r={m_tta['val_bal_u_r']:.4f}) | all(PSNR={m_tta['val_psnr']:6.3f}, Spec={m_tta['val_spec_err']:.4f}, "
            f"u_r={m_tta['val_u_r']:.4f}) | Pareto={pf_tta:+.3f}",
            flush=True,
        )

        # Save the 3 WSM merged checkpoints into git-ignored tmp/wsm_merged/
        if cname in ("uniform_soup", "dare_ties", "cma_es_layerwise"):
            meta_m = (
                {"method": "uniform_soup", "weights": 0.25}
                if cname == "uniform_soup"
                else (
                    {"method": "dare_ties", **best_dt_cfg}
                    if cname == "dare_ties"
                    else {"method": "cma_es_layerwise", "layer_weights": w_table, "cma_gens": args.cma_gens, "cma_pop": args.cma_pop}
                )
            )
            save_merged_checkpoint(
                out_dir / f"{cname}.pt",
                csd,
                base_payload,
                f"v2_wsm_{cname}",
                m_notta,
                m_tta,
                sf_notta,
                sf_tta,
                meta_m,
            )

    # Pick Val-only WSM winner strictly BEFORE touching Test
    wsm_candidates = ("uniform_soup", "dare_ties", "cma_es_layerwise")
    val_winner = max(wsm_candidates, key=lambda c: full_val_summary[c]["full_val_tta_pareto"])
    print(
        f"\n[wsm] VAL-SELECTED WSM WINNER (strictly 0 test images seen): {val_winner} "
        f"(Full Val TTA Pareto={full_val_summary[val_winner]['full_val_tta_pareto']:+.3f})",
        flush=True,
    )

    recipe_out = {
        "base_ckpt": args.base_ckpt,
        "specialists": spec_names,
        "layer_groups": [{"name": g, "modules": list(mods)} for g, mods in LAYER_GROUPS],
        "batchnorm_check": bn_info,
        "test_images_seen": 0,
        "val_images_used": len(val_meta),
        "fast_val_subset_cases": len(sub_val_samples),
        "anchor_fast_val": anchor_fast,
        "dare_ties_best_config": best_dt_cfg,
        "dare_ties_grid_top5": sorted(dt_grid, key=lambda r: r["pareto"], reverse=True)[:5],
        "cma_es_config": {
            "gens": args.cma_gens,
            "popsize": args.cma_pop,
            "sigma0": args.cma_sigma,
            "dim": dim,
            "bounds": [-0.35, 1.35],
            "seed": args.seed,
        },
        "cma_es_learned_weights": w_table,
        "cma_es_history": cma_history,
        "full_val_tta_comparison": {
            k: {
                "val_bal_psnr": v["val_tta"]["val_bal_psnr"],
                "val_bal_spec_err": v["val_tta"]["val_bal_spec_err"],
                "val_bal_u_r": v["val_tta"]["val_bal_u_r"],
                "val_psnr": v["val_tta"]["val_psnr"],
                "val_spec_err": v["val_tta"]["val_spec_err"],
                "val_u_r": v["val_tta"]["val_u_r"],
                "full_val_tta_pareto": v["full_val_tta_pareto"],
                "sigma_cal_factor_tta": v["sigma_cal_factor_tta"],
                "sigma_cal_factor_notta": v["sigma_cal_factor_notta"],
            }
            for k, v in full_val_summary.items()
        },
        "val_selected_wsm_winner": val_winner,
        "wall_seconds": time.perf_counter() - t0,
    }
    recipe_path = Path(args.out_recipe)
    recipe_path.parent.mkdir(parents=True, exist_ok=True)
    recipe_path.write_text(json.dumps(recipe_out, indent=2))
    print(f"[wsm] Saved merge recipe -> {recipe_path} in {recipe_out['wall_seconds']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
