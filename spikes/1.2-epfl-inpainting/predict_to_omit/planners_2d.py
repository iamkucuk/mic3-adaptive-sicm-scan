#!/usr/bin/env python3
"""
Predict-to-Omit 2D Hopping-Mode SICM Planners, Baselines, Causality Verifier,
and Finite-Sample Conformal Omission Audit Certificate.

All sampling strategies enforce the EXACT SAME total pixel-hop budget:
    N_hops = int(round(keep_frac * H * W))

Implements:
  1. Matched-budget baselines:
     - `make_uniform_1d_row_mask` (uniform 1D row skipping)
     - `make_uniform_2d_grid_mask` (uniform 2D checkerboard / 2x2 grid)
  2. Mode 1 (`run_mode1_online_2d_scan`):
     - Online 0-revisit 2D hopping-mode skip-predictable planner.
     - Strictly monotone top-to-bottom left-to-right lexicographic raster order
       (`revisits == 0`), adapting BOTH horizontal stride `dx in {1, 2, 4, 8}`
       and vertical stride `dy in {1, 2, 3, 4}` strictly causally from already-measured
       left/above pixels + optional drift-gated `prev_rec` 2D risk.
     - Optional in-pass exchangeable omission-audit probes (`revisits == 0`).
  3. Mode 2 (`run_mode2_scout_zoom_scan`):
     - Two-stage coarse-to-fine Scout-Omit-Zoom (`revisits == 1` coarse pass).
     - Pass 1 = ~6.25% 4x4 coarse grid -> bicubic/bilinear reconstruction + `u_scout`.
     - Omit predictable pixels where `u_scout <= tau`; Pass 2 = 1x1 zoom on highest
       `u_scout` ROI + optional exchangeable omission-audit probes inside omitted set.
  4. `certify_omission_audit_2d`:
     - Exact per-frame finite-sample conformal bound on omitted-pixel error from
       strictly withheld uniformly random audit probes (`5%` of `N_hops`).
  5. `verify_mode1_causality_scrambles`:
     - >=100 pixel/row future-scramble causality tests verifying 0 violations.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.ndimage import distance_transform_edt, gaussian_filter, gaussian_filter1d


DEFAULT_MODE1_PARAMS: dict[str, float] = {
    "beta_ff_base": 0.55,
    "gamma_x": 1.15,
    "gamma_y": 0.90,
    "floor_x": 0.12,
    "floor_y": 0.20,
    "ema_alpha": 0.65,
    "above_weight": 0.85,
    "excess_weight": 0.35,
}


def exact_hop_budget(shape: tuple[int, int], keep_frac: float) -> int:
    H, W = shape[:2]
    return int(round(float(keep_frac) * H * W))


def make_uniform_1d_row_mask(shape: tuple[int, int], keep_frac: float) -> np.ndarray:
    """Matched-budget uniform 1D row-skipping mask (True = omitted, False = measured)."""
    H, W = shape[:2]
    n_hops = exact_hop_budget((H, W), keep_frac)
    n_keep_rows = max(2, int(round(n_hops / float(W))))
    keep_rows = np.linspace(0, H - 1, n_keep_rows, dtype=int)
    mask = np.ones((H, W), dtype=bool)
    mask[keep_rows, :] = False
    cur = int((~mask).sum())
    if cur != n_hops:
        # Deterministic exact-count adjustment only if H*keep_frac is non-integer
        diff = n_hops - cur
        if diff > 0:
            avail = np.flatnonzero(mask.ravel())
            pick = avail[np.linspace(0, avail.size - 1, diff, dtype=int)]
            mask.ravel()[pick] = False
        else:
            avail = np.flatnonzero((~mask).ravel())
            drop = avail[np.linspace(0, avail.size - 1, -diff, dtype=int)]
            mask.ravel()[drop] = True
    assert int((~mask).sum()) == n_hops, f"uniform_1d budget mismatch: {(~mask).sum()} != {n_hops}"
    return mask


def make_uniform_2d_grid_mask(shape: tuple[int, int], keep_frac: float) -> np.ndarray:
    """Matched-budget uniform 2D grid mask (50% checkerboard, 25% 2x2 grid)."""
    H, W = shape[:2]
    n_hops = exact_hop_budget((H, W), keep_frac)
    yy, xx = np.indices((H, W))
    if abs(keep_frac - 0.50) < 1e-6:
        obs = ((yy + xx) % 2) == 0
    elif abs(keep_frac - 0.25) < 1e-6:
        obs = (yy % 2 == 0) & (xx % 2 == 0)
    else:
        stride = max(1, int(round(1.0 / math.sqrt(max(keep_frac, 1e-6)))))
        obs = (yy % stride == 0) & (xx % stride == 0)

    mask = ~obs
    cur = int((~mask).sum())
    if cur != n_hops:
        diff = n_hops - cur
        if diff > 0:
            avail = np.flatnonzero(mask.ravel())
            pick = avail[np.linspace(0, avail.size - 1, diff, dtype=int)]
            mask.ravel()[pick] = False
        else:
            avail = np.flatnonzero((~mask).ravel())
            drop = avail[np.linspace(0, avail.size - 1, -diff, dtype=int)]
            mask.ravel()[drop] = True
    assert int((~mask).sum()) == n_hops, f"uniform_2d budget mismatch: {(~mask).sum()} != {n_hops}"
    return mask


def compute_4x4_scout(gt: np.ndarray) -> dict[str, Any]:
    """Pass 1: Measure ~6.25% 4x4 coarse grid (including all 4 borders) and compute
    zero-leakage coarse reconstructions + physics scout uncertainty `u_scout`.
    """
    img = np.asarray(gt, dtype=np.float64)
    if img.ndim == 3:
        img = img.mean(axis=-1)
    H, W = img.shape

    ny = max(4, int(round(H / 4.0)))
    nx = max(4, int(round(W / 4.0)))
    ys = np.unique(np.round(np.linspace(0, H - 1, ny)).astype(int))
    xs = np.unique(np.round(np.linspace(0, W - 1, nx)).astype(int))

    mask_p1 = np.ones((H, W), dtype=bool)
    mask_p1[np.ix_(ys, xs)] = False

    # Strictly observed Pass 1 values ONLY
    sub = img[np.ix_(ys, xs)]
    sub_lo, sub_hi = float(sub.min()), float(sub.max())

    # 1) Bicubic spline reconstruction from Pass 1 coarse grid
    spl = RectBivariateSpline(ys, xs, sub, kx=min(3, ys.size - 1), ky=min(3, xs.size - 1))
    rec_cub = np.clip(spl(np.arange(H), np.arange(W)), sub_lo, sub_hi)
    rec_cub[~mask_p1] = img[~mask_p1]

    # 2) Separable bilinear reconstruction from Pass 1 coarse grid
    xa = np.arange(W, dtype=np.float64)
    ya = np.arange(H, dtype=np.float64)
    tmp = np.empty((ys.size, W), dtype=np.float64)
    for i in range(ys.size):
        tmp[i] = np.interp(xa, xs, sub[i])
    rec_lin = np.empty((H, W), dtype=np.float64)
    for j in range(W):
        rec_lin[:, j] = np.interp(ya, ys, tmp[:, j])
    rec_lin[~mask_p1] = img[~mask_p1]

    # 3) Zero-leakage physics scout uncertainty `u_scout`:
    #    local gradient + discrete 2D curvature + bicubic-vs-bilinear Taylor discrepancy,
    #    modulated by sqrt(distance to nearest Pass 1 coarse node).
    dis = np.abs(rec_cub - rec_lin)
    gy, gx = np.gradient(rec_cub)
    grad = np.hypot(gy, gx)
    d2y = np.zeros_like(rec_cub)
    d2x = np.zeros_like(rec_cub)
    d2y[1:-1] = np.abs(rec_cub[2:] - 2.0 * rec_cub[1:-1] + rec_cub[:-2])
    d2x[:, 1:-1] = np.abs(rec_cub[:, 2:] - 2.0 * rec_cub[:, 1:-1] + rec_cub[:, :-2])
    curv = np.hypot(d2y, d2x)
    dist = distance_transform_edt(mask_p1)

    u_scout = (
        0.35 * gaussian_filter(grad, sigma=1.2)
        + 0.35 * gaussian_filter(curv, sigma=1.2)
        + 0.30 * gaussian_filter(dis, sigma=1.0)
    ) * np.sqrt(np.maximum(dist, 0.25))
    u_scout[~mask_p1] = 0.0

    return {
        "ys": ys,
        "xs": xs,
        "mask_pass1": mask_p1,
        "n_pass1": int((~mask_p1).sum()),
        "rec_cub": rec_cub,
        "rec_lin": rec_lin,
        "u_scout": u_scout,
    }


def _compute_2d_ff_risk(
    prev_rec: np.ndarray,
    prev_prev_rec: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Strictly causal 2D feedforward risk map (mean 1.0) from past reconstructions (t-1, t-2)."""
    pr = np.asarray(prev_rec, dtype=np.float64)
    if pr.ndim == 3:
        pr = pr.mean(axis=-1)
    img = gaussian_filter(pr, sigma=0.8)
    gy, gx = np.gradient(img)
    grad = np.hypot(gy, gx)
    scale_g = float(np.mean(grad)) + 1e-12

    d2y = np.zeros_like(img)
    d2x = np.zeros_like(img)
    d2y[1:-1] = np.abs(img[2:] - 2.0 * img[1:-1] + img[:-2])
    d2x[:, 1:-1] = np.abs(img[:, 2:] - 2.0 * img[:, 1:-1] + img[:, :-2])
    curv = np.hypot(d2y, d2x)

    r = 0.55 * (grad / scale_g) + 0.45 * (curv / (float(np.mean(curv)) + 1e-12))
    if prev_prev_rec is not None:
        ppr = np.asarray(prev_prev_rec, dtype=np.float64)
        if ppr.ndim == 3:
            ppr = ppr.mean(axis=-1)
        mot = gaussian_filter(np.abs(pr - ppr), sigma=3.0)
        r = 0.80 * r + 0.20 * (mot / (float(np.mean(mot)) + 1e-12))

    r = gaussian_filter(r, sigma=2.0)
    r = r / (float(np.mean(r)) + 1e-12)
    return r, scale_g


def run_mode1_online_2d_scan(
    gt_frame: np.ndarray,
    keep_frac: float = 0.50,
    prev_rec: np.ndarray | None = None,
    prev_prev_rec: np.ndarray | None = None,
    params: dict[str, float] | None = None,
    n_audit: int = 0,
    rng_audit: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Mode 1: Online 0-Revisit 2D Hopping-Mode Skip-Predictable planner.

    Guarantees:
      1. Strictly monotone lexicographic raster order `(y_{k+1}, x_{k+1}) > (y_k, x_k)`,
         `revisits == 0`.
      2. Adapts BOTH horizontal stride `dx in {1, 2, 4, 8}` and vertical stride
         `dy in {1, 2, 3, 4}` causally from already-measured left/above pixels +
         optional drift-gated `prev_rec` 2D risk.
      3. Exact total hop budget `N_hops = round(keep_frac * H * W)`.
      4. When `n_audit > 0`, draws `n_audit` uniformly random skip positions from
         `{0, ..., H*W - N_plan - 1}` BEFORE scanning and measures them in-pass
         (`revisits == 0`) without revealing them to the planner.
    """
    cfg = {**DEFAULT_MODE1_PARAMS, **(params or {})}
    img = np.asarray(gt_frame, dtype=np.float64)
    if img.ndim == 3:
        img = img.mean(axis=-1)
    H, W = img.shape

    n_hops = exact_hop_budget((H, W), keep_frac)
    n_aud = int(max(0, n_audit))
    n_plan = n_hops - n_aud
    n_omit_plan = H * W - n_plan
    if n_aud > n_omit_plan:
        raise ValueError(f"n_audit={n_aud} exceeds planned omitted pixels {n_omit_plan}")

    STRIDES_X = (1, 2, 4, 8)
    MAX_DY = 4
    min_row_hops = int(math.ceil((W - 1) / 8.0)) + 4
    if n_plan < (int(math.ceil((H - 1) / float(MAX_DY))) + 1) * min_row_hops:
        raise ValueError(f"n_plan={n_plan} below minimum feasible 8x4 coarse skeleton")

    beta_ff_base = float(cfg["beta_ff_base"]) if prev_rec is not None else 0.0
    gamma_x = float(cfg["gamma_x"])
    gamma_y = float(cfg["gamma_y"])
    floor_x = float(cfg["floor_x"])
    floor_y = float(cfg["floor_y"])
    ema_a = float(cfg["ema_alpha"])
    above_w = float(cfg["above_weight"])
    excess_w = float(cfg["excess_weight"])

    if prev_rec is not None:
        R_ff, scale_g_init = _compute_2d_ff_risk(prev_rec, prev_prev_rec)
        # Precompute 4-pixel forward max along x for R_ff (strictly from prev_rec t-1)
        R_ff_la = R_ff.copy()
        for sh in (1, 2, 3):
            R_ff_la[:, :-sh] = np.maximum(R_ff_la[:, :-sh], R_ff[:, sh:])
        R_ff_row_means = R_ff.mean(axis=1)
        R_ff_row_p90 = np.percentile(R_ff, 90, axis=1)
        # Suffix means of R_ff[y:, :] in O(H)
        suffix_sum = np.cumsum(R_ff_row_means[::-1])[::-1]
        suffix_cnt = np.arange(H, 0, -1, dtype=np.float64)
        R_ff_suffix_mean = suffix_sum / suffix_cnt
    else:
        R_ff = np.ones((H, W), dtype=np.float64)
        R_ff_la = R_ff
        R_ff_row_means = np.ones(H, dtype=np.float64)
        R_ff_row_p90 = np.ones(H, dtype=np.float64)
        R_ff_suffix_mean = np.ones(H, dtype=np.float64)
        scale_g_init = None

    if n_aud > 0:
        if rng_audit is None:
            raise ValueError("rng_audit must be provided when n_audit > 0")
        aud_sorted = np.sort(rng_audit.choice(n_omit_plan, size=n_aud, replace=False)).tolist()
    else:
        aud_sorted = []
    aud_ptr = 0
    skip_counter = 0

    plan_obs = np.zeros((H, W), dtype=bool)
    full_obs = np.zeros((H, W), dtype=bool)
    audit_pixels: list[tuple[int, int]] = []
    sweep_order: list[tuple[int, int]] = []
    dx_counts = {1: 0, 2: 0, 4: 0, 8: 0, "border": 0}
    dy_counts = {1: 0, 2: 0, 3: 0, 4: 0}

    B_rem = n_plan
    last_flat = -1

    prev_row_interp_list: list[float] | None = None
    prev_row_interp_arr: np.ndarray | None = None
    prev_row_y: int | None = None
    prev_row_act_la_list: list[float] | None = None

    # O(1) running causal gradient statistics
    g_sum = 0.0
    g_cnt = 0
    in_row_hist: list[float] = []
    ff_row_hist: list[float] = []
    in_row_sum = 0.0

    xs_grid = np.arange(W, dtype=np.float64)
    LOG2 = math.log(2.0)
    LOG4 = math.log(4.0)
    LOG8 = math.log(8.0)

    y = 0
    while True:
        rem_y = (H - 1) - y
        if rem_y == 0:
            min_after = 0
            max_after = 0
        else:
            min_future_rows = int(math.ceil(rem_y / float(MAX_DY)))
            max_future_rows = rem_y
            min_after = min_future_rows * min_row_hops
            max_after = max_future_rows * W

        b_row_lo = max(min_row_hops, B_rem - max_after)
        b_row_hi = min(W, B_rem - min_after)
        if rem_y == 0:
            b_row_lo = b_row_hi = B_rem

        beta_eff = beta_ff_base
        if beta_ff_base > 0.0 and len(in_row_hist) >= 8:
            av = np.asarray(in_row_hist[-24:], dtype=np.float64)
            bv = np.asarray(ff_row_hist[-24:], dtype=np.float64)
            if np.std(av) > 1e-8 and np.std(bv) > 1e-8:
                corr = float(np.corrcoef(av, bv)[0, 1])
                beta_eff = beta_ff_base * float(np.clip((corr - 0.05) / 0.65, 0.05, 1.0))

        if rem_y > 0:
            ff_rem_mean = float(R_ff_suffix_mean[y]) if beta_eff > 0.0 else 1.0
            rho_rem = B_rem / float(max((H - y) * W, 1))
            row_visit_rate = min(1.0, max(0.25, math.sqrt(rho_rem * 1.6)))
            target_row_frac = min(1.0, max(min_row_hops / float(W), rho_rem / row_visit_rate))
            base_dx_row = 1.0 / max(target_row_frac, 1e-6)
        else:
            ff_rem_mean = 1.0
            base_dx_row = W / float(max(B_rem, 1))

        # Local Python lists for O(1) inner pixel access
        row_img_list = img[y].tolist()
        ff_la_list = R_ff_la[y].tolist() if beta_eff > 0.0 else None
        e_ref_row = (1.0 - beta_eff) * 1.0 + beta_eff * ff_rem_mean if beta_eff > 0.0 else 1.0
        e_ref_plus_fx = e_ref_row + floor_x
        inv_dy_prev = (1.0 / float(y - prev_row_y)) if prev_row_y is not None else 0.0
        one_minus_beta = 1.0 - beta_eff
        one_minus_ema = 1.0 - ema_a
        yW = y * W

        x = 0
        row_xs: list[int] = []
        row_zs: list[float] = []
        x_prev = -1
        z_prev = 0.0
        row_hops_used = 0
        a_ema = 1.0

        if scale_g_init is not None and g_cnt < 200:
            cur_scale = scale_g_init
        elif g_cnt >= 20:
            cur_scale = (g_sum / float(g_cnt)) + 1e-12
        else:
            cur_scale = 1.0
        inv_scale = 1.0 / max(cur_scale, 1e-12)

        while True:
            cur_flat = yW + x
            n_sk = cur_flat - last_flat - 1
            if n_sk > 0:
                end_skip = skip_counter + n_sk
                while aud_ptr < n_aud and aud_sorted[aud_ptr] < end_skip:
                    off = aud_sorted[aud_ptr] - skip_counter
                    af = last_flat + 1 + off
                    ay, ax = divmod(af, W)
                    full_obs[ay, ax] = True
                    audit_pixels.append((ay, ax))
                    sweep_order.append((ay, ax))
                    aud_ptr += 1
                skip_counter = end_skip

            # Measure ONLY planned pixel (y, x)
            z = row_img_list[x]
            plan_obs[y, x] = True
            full_obs[y, x] = True
            sweep_order.append((y, x))
            last_flat = cur_flat

            row_xs.append(x)
            row_zs.append(z)
            row_hops_used += 1

            gx_c = abs(z - z_prev) / float(x - x_prev) if x_prev >= 0 else 0.0
            gy_c = abs(z - prev_row_interp_list[x]) * inv_dy_prev if prev_row_interp_list is not None else 0.0
            g_loc = math.hypot(gx_c, gy_c)
            if x_prev >= 0 or prev_row_interp_list is not None:
                g_sum += g_loc
                g_cnt += 1
                if g_cnt >= 20 and (scale_g_init is None or g_cnt >= 200):
                    cur_scale = (g_sum / float(g_cnt)) + 1e-12
                    inv_scale = 1.0 / cur_scale

            a_in = g_loc * inv_scale
            if a_in > 12.0:
                a_in = 12.0
            a_above = prev_row_act_la_list[x] if prev_row_act_la_list is not None else 1.0
            a_ema = ema_a * a_in + one_minus_ema * a_ema
            a_in_mix = 0.55 * a_in + 0.45 * a_ema
            a_ab_mix = above_w * a_above
            a_causal = a_in_mix if a_in_mix >= a_ab_mix else a_ab_mix

            if x == W - 1:
                break

            if ff_la_list is not None:
                ff_x = ff_la_list[x]
                exc = a_causal - ff_x
                a_comb = one_minus_beta * a_causal + beta_eff * ff_x + (excess_w * exc if exc > 0.0 else 0.0)
            else:
                a_comb = a_causal

            rem_x = (W - 1) - x
            rem_lo = b_row_lo - row_hops_used
            if rem_lo < 1:
                rem_lo = 1
            rem_hi = b_row_hi - row_hops_used
            if rem_hi < 1:
                rem_hi = 1

            ratio = e_ref_plus_fx / (a_comb + floor_x)
            if rem_y == 0:
                dx_star = (rem_x / float(rem_lo)) * (ratio ** 0.70)
            else:
                dx_star = base_dx_row * (ratio ** gamma_x)

            max_dx_feas = rem_x - (rem_lo - 1)
            if max_dx_feas > rem_x:
                max_dx_feas = rem_x
            min_dx_feas = rem_x - (rem_hi - 1) * 8
            if min_dx_feas < 1:
                min_dx_feas = 1

            # Fast scalar selection over STRIDES_X = (1, 2, 4, 8)
            log_star = math.log(dx_star if dx_star > 0.5 else 0.5)
            best_s = 0
            best_d = 1e9
            if min_dx_feas <= 1 <= max_dx_feas:
                d = abs(log_star)
                if d < best_d:
                    best_d, best_s = d, 1
            if min_dx_feas <= 2 <= max_dx_feas:
                d = abs(LOG2 - log_star)
                if d < best_d:
                    best_d, best_s = d, 2
            if min_dx_feas <= 4 <= max_dx_feas:
                d = abs(LOG4 - log_star)
                if d < best_d:
                    best_d, best_s = d, 4
            if min_dx_feas <= 8 <= max_dx_feas:
                d = abs(LOG8 - log_star)
                if d < best_d:
                    best_d, best_s = d, 8

            if best_s == 0:
                dx = int(round(dx_star))
                if dx < min_dx_feas:
                    dx = min_dx_feas
                elif dx > max_dx_feas:
                    dx = max_dx_feas
                dx_counts["border"] += 1
            else:
                dx = best_s
                if x + dx > W - 1:
                    dx = W - 1 - x
                    dx_counts["border"] += 1
                else:
                    dx_counts[dx] += 1

            x_prev, z_prev = x, z
            x += dx

        B_rem -= row_hops_used

        # Update strictly causal row-above state from completed row y
        rxs = np.asarray(row_xs, dtype=np.float64)
        rzs = np.asarray(row_zs, dtype=np.float64)
        cur_row_interp = np.interp(xs_grid, rxs, rzs)
        gx_row = np.abs(np.gradient(gaussian_filter1d(cur_row_interp, sigma=0.8)))
        gy_row = (
            np.abs(cur_row_interp - prev_row_interp_arr) / float(y - prev_row_y)
            if prev_row_interp_arr is not None and prev_row_y is not None
            else np.zeros(W, dtype=np.float64)
        )
        g_row = np.hypot(gx_row, gy_row)
        act_row_profile = gaussian_filter1d(g_row / max(cur_scale, 1e-12), sigma=1.5)
        # Precompute 8-pixel forward max along x for causal row-above lookahead
        act_la = act_row_profile.copy()
        for sh in range(1, 8):
            act_la[:-sh] = np.maximum(act_la[:-sh], act_row_profile[sh:])

        prev_row_interp_arr = cur_row_interp
        prev_row_interp_list = cur_row_interp.tolist()
        prev_row_y = y
        prev_row_act_la_list = act_la.tolist()

        e_row_in = 0.50 * float(np.percentile(act_row_profile, 90)) + 0.50 * float(np.mean(act_row_profile))
        in_row_hist.append(e_row_in)
        in_row_sum += e_row_in
        ff_row_hist.append(float(R_ff_row_means[y]))

        if y == H - 1:
            break

        feas_dys = []
        for d in range(1, MAX_DY + 1):
            yn = y + d
            if yn > H - 1:
                continue
            rem_yn = (H - 1) - yn
            if rem_yn == 0:
                mn_b, mx_b = min_row_hops, W
            else:
                mn_b = (int(math.ceil(rem_yn / float(MAX_DY))) + 1) * min_row_hops
                mx_b = (rem_yn + 1) * W
            if mn_b <= B_rem <= mx_b:
                feas_dys.append(d)
        assert feas_dys, f"No feasible dy at y={y}, B_rem={B_rem}"

        if beta_eff > 0.0:
            y_la = min(H - 1, y + 1)
            ff_row_la = 0.50 * float(R_ff_row_p90[y_la]) + 0.50 * float(R_ff_row_means[y_la])
        else:
            ff_row_la = 1.0
        e_row_comb = (1.0 - beta_eff) * e_row_in + beta_eff * ff_row_la + 0.30 * max(0.0, e_row_in - ff_row_la)

        rho_now = B_rem / float(max((H - 1 - y) * W, 1))
        base_dy = float(np.clip(1.0 / math.sqrt(max(rho_now * 1.6, 0.06)), 1.0, 4.0))
        in_mean = in_row_sum / float(len(in_row_hist))
        e_row_ref = (1.0 - beta_eff) * in_mean + beta_eff * float(R_ff_suffix_mean[y + 1])
        dy_star = base_dy * ((e_row_ref + floor_y) / (e_row_comb + floor_y)) ** gamma_y
        dy = min(feas_dys, key=lambda d: abs(d - dy_star))
        dy_counts[dy] += 1
        y += dy

    # Final integrity assertions
    assert B_rem == 0, f"Budget leftover B_rem={B_rem}"
    assert skip_counter == n_omit_plan, f"skip_counter={skip_counter} != n_omit_plan={n_omit_plan}"
    assert aud_ptr == n_aud, f"aud_ptr={aud_ptr} != n_aud={n_aud}"
    assert int(plan_obs.sum()) == n_plan
    assert int(full_obs.sum()) == n_hops
    assert len(sweep_order) == n_hops

    # Strict lexicographic monotonicity check (revisits == 0)
    revisits = sum(1 for i in range(len(sweep_order) - 1) if sweep_order[i + 1] <= sweep_order[i])
    assert revisits == 0, f"Mode 1 monotonicity violated: {revisits} revisits!"

    return {
        "mask_plan": ~plan_obs,
        "mask_full": ~full_obs,
        "audit_pixels": audit_pixels,
        "sweep_order": sweep_order,
        "revisits": revisits,
        "n_hops": n_hops,
        "n_plan": n_plan,
        "n_audit": n_aud,
        "dx_counts": dx_counts,
        "dy_counts": dy_counts,
    }


def run_mode2_scout_zoom_scan(
    gt_frame: np.ndarray,
    keep_frac: float = 0.50,
    n_audit: int = 0,
    rng_audit: np.random.Generator | None = None,
    pass2_gt: np.ndarray | None = None,
) -> dict[str, Any]:
    """Mode 2: Two-Stage Coarse-to-Fine Scout-Omit-Zoom (`revisits == 1` coarse pass).

    - Pass 1 measures ~6.25% 4x4 coarse grid on `gt_frame` and predicts calibrated `u_scout`.
    - Omits predictable pixels where `u_scout <= tau` (top `N_zoom` pixels chosen for 1x1).
    - Pass 2 measures `N_zoom` ROI pixels (+ optional `n_audit` uniformly random probes
      drawn from the omitted set `O_plan`) on `pass2_gt` (defaults to `gt_frame`; differs
      in inter-pass lateral cell-drift experiments).
    """
    gt1 = np.asarray(gt_frame, dtype=np.float64)
    if gt1.ndim == 3:
        gt1 = gt1.mean(axis=-1)
    gt2 = gt1 if pass2_gt is None else np.asarray(pass2_gt, dtype=np.float64)
    if gt2.ndim == 3:
        gt2 = gt2.mean(axis=-1)
    H, W = gt1.shape

    n_hops = exact_hop_budget((H, W), keep_frac)
    n_aud = int(max(0, n_audit))
    n_plan = n_hops - n_aud

    scout = compute_4x4_scout(gt1)
    mask_p1 = scout["mask_pass1"]
    n_p1 = scout["n_pass1"]
    u_scout = scout["u_scout"]

    n_zoom = n_plan - n_p1
    if n_zoom < 0:
        raise ValueError(f"Pass 1 hops ({n_p1}) exceed n_plan ({n_plan})")

    unm_idx = np.flatnonzero(mask_p1.ravel())
    u_unm = u_scout.ravel()[unm_idx]
    if n_zoom > 0:
        # Deterministic selection of top n_zoom pixels by u_scout (break ties stably)
        order = np.argsort(-u_unm, kind="mergesort")
        top_local = order[:n_zoom]
        zoom_idx = unm_idx[top_local]
        tau = float(u_unm[order[n_zoom]]) if n_zoom < unm_idx.size else 0.0
    else:
        zoom_idx = np.empty(0, dtype=np.int64)
        tau = float("inf")

    mask_plan = mask_p1.copy()
    mask_plan.ravel()[zoom_idx] = False
    assert int((~mask_plan).sum()) == n_plan

    audit_pixels: list[tuple[int, int]] = []
    mask_full = mask_plan.copy()
    if n_aud > 0:
        if rng_audit is None:
            raise ValueError("rng_audit must be provided when n_audit > 0")
        omit_idx = np.flatnonzero(mask_plan.ravel())
        aud_flat = np.sort(rng_audit.choice(omit_idx, size=n_aud, replace=False))
        mask_full.ravel()[aud_flat] = False
        audit_pixels = [divmod(int(f), W) for f in aud_flat]

    assert int((~mask_full).sum()) == n_hops

    # Construct physically observed composite arrays (Pass 1 from gt1, Pass 2 from gt2)
    obs_img_plan = np.zeros((H, W), dtype=np.float64)
    obs_img_plan[~mask_p1] = gt1[~mask_p1]
    pass2_plan_mask = mask_p1 & (~mask_plan)
    obs_img_plan[pass2_plan_mask] = gt2[pass2_plan_mask]

    obs_img_full = obs_img_plan.copy()
    if n_aud > 0:
        pass2_aud_mask = mask_plan & (~mask_full)
        obs_img_full[pass2_aud_mask] = gt2[pass2_aud_mask]

    return {
        "mask_pass1": mask_p1,
        "mask_plan": mask_plan,
        "mask_full": mask_full,
        "obs_img_plan": obs_img_plan,
        "obs_img_full": obs_img_full,
        "u_scout": u_scout,
        "tau": tau,
        "audit_pixels": audit_pixels,
        "revisits": 1,
        "n_hops": n_hops,
        "n_pass1": n_p1,
        "n_zoom": n_zoom,
        "n_plan": n_plan,
        "n_audit": n_aud,
    }


def certify_omission_audit_2d(
    gt_frame: np.ndarray,
    rec_cert: np.ndarray,
    u_cert: np.ndarray,
    mask_plan: np.ndarray,
    audit_pixels: list[tuple[int, int]],
    alpha: float = 0.10,
) -> dict[str, Any]:
    """Compute exact per-frame finite-sample conformal bound on omitted-pixel error.

    Audit probes `A` are a uniformly random subset of the planned omitted set `O_plan`
    (`mask_plan == True`), strictly withheld from the planner and `rec_cert`.
    Setting `k = ceil((|A| + 1) * (1 - alpha))` guarantees by exact exchangeability:
      - Absolute normalized error bound:
            P(|z(p*) - rec_cert(p*)| / obs_range <= q_abs_cert) >= k / (|A| + 1) >= 1 - alpha
      - Heteroscedastic adaptive error bound:
            P(|z(p*) - rec_cert(p*)| <= lambda_cert * u_cert(p*)) >= k / (|A| + 1) >= 1 - alpha
    for a uniformly drawn unmeasured omitted pixel `p* in O_plan \\ A`.
    """
    gt = np.asarray(gt_frame, dtype=np.float64)
    if gt.ndim == 3:
        gt = gt.mean(axis=-1)
    rec = np.asarray(rec_cert, dtype=np.float64)
    u_safe = np.maximum(np.asarray(u_cert, dtype=np.float64), 1e-8)
    m_plan = np.asarray(mask_plan, dtype=bool)
    H, W = gt.shape

    n = len(audit_pixels)
    k_1idx = int(math.ceil((n + 1) * (1.0 - alpha)))
    if n < 1 or k_1idx > n:
        return {"certified": False, "n_audit": n, "k_idx": k_1idx}

    obs = ~m_plan
    obs_range = max(float(gt[obs].max() - gt[obs].min()), 1e-6)

    aud_ys = np.array([p[0] for p in audit_pixels], dtype=int)
    aud_xs = np.array([p[1] for p in audit_pixels], dtype=int)
    assert np.all(m_plan[aud_ys, aud_xs]), "Audit pixel was NOT withheld from mask_plan!"

    e_aud = np.abs(gt[aud_ys, aud_xs] - rec[aud_ys, aud_xs]) / obs_range
    r_aud = np.abs(gt[aud_ys, aud_xs] - rec[aud_ys, aud_xs]) / u_safe[aud_ys, aud_xs]

    q_abs_cert = float(np.sort(e_aud)[k_1idx - 1])
    lam_cert = float(np.sort(r_aud)[k_1idx - 1])

    # Unmeasured omitted pixels: O_plan \ A
    unm_mask = m_plan.copy()
    unm_mask[aud_ys, aud_xs] = False
    e_unm = np.abs(gt[unm_mask] - rec[unm_mask]) / obs_range
    r_unm = np.abs(gt[unm_mask] - rec[unm_mask]) / u_safe[unm_mask]

    oracle_q_abs = float(np.quantile(e_unm, 1.0 - alpha))
    oracle_lam = float(np.quantile(r_unm, 1.0 - alpha))
    width_ratio_abs = float(q_abs_cert / max(oracle_q_abs, 1e-12))
    width_ratio_het = float(lam_cert / max(oracle_lam, 1e-12))

    # Mean heteroscedastic half-width on unmeasured omitted pixels as % of obs_range
    het_mean_hw_pct = float(np.mean(lam_cert * u_safe[unm_mask]) / obs_range * 100.0)

    return {
        "certified": True,
        "alpha": float(alpha),
        "n_audit": int(n),
        "k_idx": int(k_1idx),
        "guaranteed_prob": float(k_1idx / float(n + 1)),
        "n_unmeas_omitted": int(unm_mask.sum()),
        "q_abs_cert_pct": float(q_abs_cert * 100.0),
        "oracle_q_abs_pct": float(oracle_q_abs * 100.0),
        "width_ratio_abs": width_ratio_abs,
        "unmeas_abs_cov": float(np.mean(e_unm <= q_abs_cert + 1e-12)),
        "lambda_cert": lam_cert,
        "width_ratio_het": width_ratio_het,
        "het_mean_hw_pct": het_mean_hw_pct,
        "unmeas_het_cov": float(np.mean(r_unm <= lam_cert + 1e-12)),
        "unmeas_frac_lt_0p5pct": float(np.mean(e_unm < 0.005)),
    }


def verify_mode1_causality_scrambles(
    frames: list[np.ndarray],
    prev_frames: list[np.ndarray | None] | None = None,
    keep_fracs: tuple[float, ...] = (0.50, 0.25),
    n_tests: int = 120,
    seed: int = 2026,
    params: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Verify strict pixel/row future-scramble causality of Mode 1 (`revisits == 0`).

    For each test:
      1. Run Mode 1 cleanly on `gt` to obtain `sweep_order` and planned hops.
      2. Pick a random planned decision index `k` at pixel `(y_k, x_k)`.
      3. Scramble ALL strictly future pixels `{(y', x') : y'*W + x' > y_k*W + x_k}`
         (both remaining pixels on row `y_k` AND all rows `y' > y_k`) with extreme
         adversarial random perturbations.
      4. Re-run Mode 1 on `gt_scrambled` with the exact same `prev_rec` and `rng_audit`
         seed, and verify that the entire hop trajectory up to AND including the
         decision made at `(y_k, x_k)` (i.e. next planned pixel `(y_{k+1}, x_{k+1})`)
         is bit-for-bit identical!
    """
    rng = np.random.default_rng(seed)
    n_frames = len(frames)
    violations = 0
    pixel_scrambles = 0
    row_scrambles = 0

    for t_idx in range(n_tests):
        fi = t_idx % n_frames
        gt = np.asarray(frames[fi], dtype=np.float64)
        prev = None if (prev_frames is None or t_idx % 2 == 0) else prev_frames[fi]
        kf = keep_fracs[t_idx % len(keep_fracs)]
        H, W = gt.shape
        n_hops = exact_hop_budget((H, W), kf)
        use_audit = (t_idx % 3 == 0)
        n_aud = int(round(0.05 * n_hops)) if use_audit else 0
        aud_seed = 90000 + t_idx

        base = run_mode1_online_2d_scan(
            gt,
            keep_frac=kf,
            prev_rec=prev,
            params=params,
            n_audit=n_aud,
            rng_audit=np.random.default_rng(aud_seed) if use_audit else None,
        )
        # Extract planned-pixel sequence (excluding audit pixels)
        plan_mask_obs = ~base["mask_plan"]
        plan_seq = [p for p in base["sweep_order"] if plan_mask_obs[p[0], p[1]]]
        k = int(rng.integers(5, len(plan_seq) - 2))
        yk, xk = plan_seq[k]
        flat_k = yk * W + xk

        gt_scr = gt.copy()
        if t_idx % 2 == 0:
            # Strict pixel-level future scramble: every pixel strictly after (yk, xk)
            pixel_scrambles += 1
            flat_view = gt_scr.ravel()
            n_fut = H * W - (flat_k + 1)
            flat_view[flat_k + 1 :] = rng.uniform(-1e5, 1e5, size=n_fut)
        else:
            # Whole-row future scramble: every row strictly below yk (plus right of xk on yk)
            row_scrambles += 1
            if xk + 1 < W:
                gt_scr[yk, xk + 1 :] = rng.uniform(-1e5, 1e5, size=W - (xk + 1))
            if yk + 1 < H:
                gt_scr[yk + 1 :, :] = rng.uniform(-1e5, 1e5, size=(H - (yk + 1), W))

        scr = run_mode1_online_2d_scan(
            gt_scr,
            keep_frac=kf,
            prev_rec=prev,
            params=params,
            n_audit=n_aud,
            rng_audit=np.random.default_rng(aud_seed) if use_audit else None,
        )
        scr_plan_obs = ~scr["mask_plan"]
        scr_plan_seq = [p for p in scr["sweep_order"] if scr_plan_obs[p[0], p[1]]]

        # Prefix up to and including decision made AT (yk, xk) -> plan_seq[:k+2] must match!
        if plan_seq[: k + 2] != scr_plan_seq[: k + 2]:
            violations += 1

    return {
        "n_tests": int(n_tests),
        "pixel_scrambles": int(pixel_scrambles),
        "row_scrambles": int(row_scrambles),
        "violations": int(violations),
        "passed": bool(violations == 0 and n_tests >= 100),
    }
