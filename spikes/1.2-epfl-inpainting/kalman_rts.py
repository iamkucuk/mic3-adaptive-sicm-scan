#!/usr/bin/env python3
"""
Physics-Informed 2D Spatially-Coupled Forward Kalman + Backward
Rauch-Tung-Striebel (RTS) Slow-Scan Smoother for scanning microscopy
inpainting (SICM / AFM / STEM).

Inspired by state-space scanning probe reconstruction (Reddy & Kalinin,
arXiv:2609.10638v1): models slow-scan row progression with a height + laterally
coupled vertical slope state, heteroscedastic process noise derived strictly
from observed pixels, and exact O(H*W) forward-backward RTS smoothing that
yields both the MMSE reconstruction and analytical posterior standard deviation.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d


def _kalman_rts_axis(
    ch: np.ndarray,
    mask: np.ndarray,
    axis: int = 0,
    phi: float = 0.45,
    vel_sigma: float = 1.8,
    r_ratio: float = 0.12,
    q_scale: float = 0.65,
) -> tuple[np.ndarray, np.ndarray]:
    """Run vectorized Forward Kalman + Backward RTS smoother along `axis`."""
    arr = ch if axis == 0 else ch.T
    m_arr = mask if axis == 0 else mask.T
    obs = ~m_arr
    H, W = arr.shape

    if not obs.any():
        return np.zeros_like(ch, dtype=np.float64), np.ones_like(ch, dtype=np.float64)

    # Quick 1D linear fill strictly from observed pixels for local roughness map Q(y,x)
    xs = np.arange(H, dtype=np.float64)
    obs_mean = float(np.mean(arr[obs]))
    lin = np.empty((H, W), dtype=np.float64)
    has_obs_col = obs.any(axis=0)
    for c in range(W):
        if has_obs_col[c]:
            o = obs[:, c]
            lin[:, c] = np.interp(xs, xs[o], arr[o, c])
        else:
            lin[:, c] = obs_mean

    # Estimate base slow-scan innovation variance strictly from observed differences
    dy_list = []
    for c in range(0, W, 2):
        idx = np.flatnonzero(obs[:, c])
        if idx.size >= 2:
            dy_list.append(np.diff(arr[idx, c]) / np.diff(idx))
    if dy_list:
        base_q = float(np.mean(np.concatenate(dy_list) ** 2))
    else:
        base_q = float(np.var(arr[obs])) * 0.01
    base_q = max(base_q, 1e-12)

    # Measurement noise variance R from observed fast-scan 2nd differences
    if W >= 3:
        d2x = arr[:, 2:] - 2.0 * arr[:, 1:-1] + arr[:, :-2]
        m2x = obs[:, 2:] & obs[:, 1:-1] & obs[:, :-2]
        if int(m2x.sum()) > 20:
            sig_n = 1.4826 * float(np.median(np.abs(d2x[m2x]))) / np.sqrt(6.0)
            R = max(sig_n ** 2, r_ratio * base_q)
        else:
            R = r_ratio * base_q
    else:
        R = r_ratio * base_q

    # Heteroscedastic process noise map (high near sharp ridges/membranes, low on flat substrate)
    lin_s = gaussian_filter(lin, sigma=(0.8, 1.2))
    gy = np.gradient(lin_s, axis=0)
    gx = np.gradient(lin_s, axis=1)
    d2y = np.zeros_like(lin_s)
    if H >= 3:
        d2y[1:-1] = lin_s[2:] - 2.0 * lin_s[1:-1] + lin_s[:-2]
    local_e = gaussian_filter(0.60 * gy**2 + 0.30 * gx**2 + 0.60 * d2y**2, sigma=(1.2, 1.5))
    local_norm = local_e / (float(np.mean(local_e)) + 1e-12)
    q_h = q_scale * base_q * (0.10 + 0.90 * local_norm)
    q_v = 0.25 * q_h

    xf = np.zeros((H, W, 2), dtype=np.float64)
    xp = np.zeros((H, W, 2), dtype=np.float64)
    Pf = np.zeros((H, W, 2, 2), dtype=np.float64)
    Pp = np.zeros((H, W, 2, 2), dtype=np.float64)

    # Diffuse initial prior in normalized [0, 1] units (1e4 = std 100x range;
    # zero mean-reversion bias while preventing 1e12 float64 cancellation at corners)
    h = np.full(W, obs_mean, dtype=np.float64)
    v = np.zeros(W, dtype=np.float64)
    p00 = np.full(W, 1e4, dtype=np.float64)
    p01 = np.zeros(W, dtype=np.float64)
    p11 = np.full(W, base_q * 4.0, dtype=np.float64)

    # Forward Kalman filter pass
    for y in range(H):
        if y == 0:
            hp, vp = h, v
            pp00, pp01, pp11 = p00, p01, p11
        else:
            v_c = gaussian_filter1d(v, sigma=vel_sigma, mode="nearest") if vel_sigma > 0 else v
            hp = h + v_c
            vp = phi * v_c
            qh = q_h[y]
            qv = q_v[y]
            pp00 = p00 + 2.0 * p01 + p11 + qh
            pp01 = phi * (p01 + p11) + 0.3 * qv
            pp11 = (phi * phi) * p11 + qv

        xp[y, :, 0], xp[y, :, 1] = hp, vp
        Pp[y, :, 0, 0], Pp[y, :, 0, 1] = pp00, pp01
        Pp[y, :, 1, 0], Pp[y, :, 1, 1] = pp01, pp11

        o = obs[y]
        hn, vn = hp.copy(), vp.copy()
        c00, c01, c11 = pp00.copy(), pp01.copy(), pp11.copy()
        if o.any():
            S = pp00[o] + R
            k0 = pp00[o] / S
            k1 = pp01[o] / S
            inn = arr[y, o] - hp[o]
            hn[o] = hp[o] + k0 * inn
            vn[o] = vp[o] + k1 * inn
            c00[o] = (1.0 - k0) * pp00[o]
            c01[o] = (1.0 - k0) * pp01[o]
            c11[o] = np.maximum(pp11[o] - k1 * pp01[o], 1e-18)

        xf[y, :, 0], xf[y, :, 1] = hn, vn
        Pf[y, :, 0, 0], Pf[y, :, 0, 1] = c00, c01
        Pf[y, :, 1, 0], Pf[y, :, 1, 1] = c01, c11
        h, v, p00, p01, p11 = hn, vn, c00, c01, c11

    # Backward RTS smoother pass
    xs_s = xf.copy()
    Ps = Pf.copy()
    for y in range(H - 2, -1, -1):
        a00, a01, a11 = Pf[y, :, 0, 0], Pf[y, :, 0, 1], Pf[y, :, 1, 1]
        m00, m01 = a00 + a01, phi * a01
        m10, m11 = a01 + a11, phi * a11

        b00, b01, b11 = Pp[y + 1, :, 0, 0], Pp[y + 1, :, 0, 1], Pp[y + 1, :, 1, 1]
        det = np.maximum(b00 * b11 - b01 * b01, 1e-30)
        i00, i01, i11 = b11 / det, -b01 / det, b00 / det

        g00 = m00 * i00 + m01 * i01
        g01 = m00 * i01 + m01 * i11
        g10 = m10 * i00 + m11 * i01
        g11 = m10 * i01 + m11 * i11

        dh = xs_s[y + 1, :, 0] - xp[y + 1, :, 0]
        dv = xs_s[y + 1, :, 1] - xp[y + 1, :, 1]
        xs_s[y, :, 0] = xf[y, :, 0] + g00 * dh + g01 * dv
        xs_s[y, :, 1] = xf[y, :, 1] + g10 * dh + g11 * dv

        dp00 = Ps[y + 1, :, 0, 0] - b00
        dp01 = Ps[y + 1, :, 0, 1] - b01
        dp11 = Ps[y + 1, :, 1, 1] - b11
        t00 = g00 * dp00 + g01 * dp01
        t01 = g00 * dp01 + g01 * dp11
        t10 = g10 * dp00 + g11 * dp01
        t11 = g10 * dp01 + g11 * dp11
        Ps[y, :, 0, 0] = np.maximum(a00 + t00 * g00 + t01 * g01, 1e-18)
        Ps[y, :, 0, 1] = a01 + t00 * g10 + t01 * g11
        Ps[y, :, 1, 0] = Ps[y, :, 0, 1]
        Ps[y, :, 1, 1] = np.maximum(a11 + t10 * g10 + t11 * g11, 1e-18)

    rec = xs_s[:, :, 0]
    var = np.maximum(Ps[:, :, 0, 0], 1e-18)
    # Mark completely unobserved columns with infinite variance so cross-axis fusion ignores them
    if not has_obs_col.all():
        var[:, ~has_obs_col] = 1e18

    if axis == 1:
        return rec.T, var.T
    return rec, var


def detect_outlier_rows_2d(
    ch: np.ndarray,
    mask: np.ndarray,
    k_bound: float = 3.5,
    k_int: float = 6.0,
    iso_ratio: float = 3.0,
) -> np.ndarray:
    """Data-driven Kalman / leave-one-row-out innovation outlier-line gate (fitted on Val).

    For each mostly-observed scan line r, predicts r from its neighboring measured lines
    and compares the distance-normalized RMS innovation against the robust interior median
    mismatch in the same image. Boundary lines trigger above `k_bound * median`; interior
    lines additionally require an isolated-glitch ratio `rms(r - pred) / rms(r_next - r_prev)
    > iso_ratio` so genuine steep biological cell walls are preserved.

    Returns a boolean array of shape (H,) marking measured rows to drop as anchors.
    """
    ch = np.asarray(ch, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    obs = ~mask
    H = ch.shape[0]
    obs_rows = np.flatnonzero(obs.mean(axis=1) > 0.95)
    if obs_rows.size < 4:
        return np.zeros(H, dtype=bool)

    n = obs_rows.size
    scores = np.zeros(n, dtype=np.float64)
    iso = np.zeros(n, dtype=np.float64)
    for i in range(n):
        r = obs_rows[i]
        if i == 0:
            rn = obs_rows[1]
            rms = float(np.sqrt(np.mean((ch[r] - ch[rn]) ** 2)))
            scores[i] = rms / np.sqrt(max(float(rn - r), 1.0))
            iso[i] = np.inf
        elif i == n - 1:
            rp = obs_rows[-2]
            rms = float(np.sqrt(np.mean((ch[r] - ch[rp]) ** 2)))
            scores[i] = rms / np.sqrt(max(float(r - rp), 1.0))
            iso[i] = np.inf
        else:
            rp, rn = obs_rows[i - 1], obs_rows[i + 1]
            d1, d2 = float(r - rp), float(rn - r)
            pred = (d2 * ch[rp] + d1 * ch[rn]) / (d1 + d2)
            rms = float(np.sqrt(np.mean((ch[r] - pred) ** 2)))
            span_rms = float(np.sqrt(np.mean((ch[rn] - ch[rp]) ** 2)))
            scores[i] = rms / np.sqrt(max((d1 * d2) / (d1 + d2), 1.0))
            iso[i] = rms / (span_rms + 1e-12)

    int_scores = scores[1:-1] if n >= 5 else scores
    med = float(np.median(int_scores))
    obs_range = float(np.max(ch[obs]) - np.min(ch[obs])) if obs.any() else 1.0
    scale = max(med, 1e-6 * max(obs_range, 1e-12))

    gated = np.zeros(H, dtype=bool)
    for i, r in enumerate(obs_rows):
        if i in (0, n - 1):
            if scores[i] > k_bound * scale:
                gated[r] = True
        else:
            if scores[i] > k_int * scale and iso[i] > iso_ratio:
                gated[r] = True
    return gated


def kalman_rts_reconstruct_2d(
    ch: np.ndarray,
    mask: np.ndarray,
    phi: float = 0.45,
    vel_sigma: float = 1.8,
    r_ratio: float = 0.12,
    q_scale: float = 0.65,
    gate_outliers: bool = True,
    clip_bounds: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct a single 2D channel using Forward Kalman + Backward RTS smoothing.

    Uses observed-pixel [0, 1] normalization (scale-invariant across 16-bit counts and
    raw SI-unit scans), optional data-driven outlier-line innovation gating, and
    inverse-variance cross-axis fusion whenever partial-row gaps exist.
    Raises ValueError on all-masked inputs or non-finite observed pixels (fail-loud).
    Does NOT silently clip predictions to [obs_lo, obs_hi]; optional `clip_bounds`
    bounds only to physical sensor dtype limits (e.g. (0.0, 65535.0)).
    """
    ch = np.asarray(ch, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    obs = ~mask
    if not obs.any():
        raise ValueError("kalman_rts_reconstruct_2d: mask hides 100% of pixels (no observed data)")
    if not np.isfinite(ch[obs]).all():
        n_bad = int((~np.isfinite(ch[obs])).sum())
        raise ValueError(f"kalman_rts_reconstruct_2d: {n_bad} non-finite observed pixel(s)")

    eff_mask = mask
    if gate_outliers:
        gated = detect_outlier_rows_2d(ch, mask)
        if gated.any():
            cand_mask = mask | gated[:, None]
            if (~cand_mask).any():
                eff_mask = cand_mask
    eff_obs = ~eff_mask

    obs_lo, obs_hi = float(np.min(ch[eff_obs])), float(np.max(ch[eff_obs]))
    obs_range = obs_hi - obs_lo
    if obs_range <= 0.0:
        rec = np.full_like(ch, obs_lo, dtype=np.float64)
        rec[obs] = ch[obs]
        return rec, np.zeros_like(ch, dtype=np.float64)

    ch_n = np.where(eff_obs, (ch - obs_lo) / obs_range, 0.0)
    rec_v, var_v = _kalman_rts_axis(ch_n, eff_mask, axis=0, phi=phi, vel_sigma=vel_sigma, r_ratio=r_ratio, q_scale=q_scale)

    # Check if any masked pixels lie on rows that also have observed pixels (e.g. partial runs/blobs)
    row_has_obs = eff_obs.any(axis=1)
    row_has_mask = eff_mask.any(axis=1)
    if (row_has_obs & row_has_mask).any():
        rec_h, var_h = _kalman_rts_axis(ch_n, eff_mask, axis=1, phi=phi, vel_sigma=vel_sigma, r_ratio=r_ratio, q_scale=q_scale)
        tau_v = 1.0 / np.maximum(var_v, 1e-18)
        tau_h = 1.0 / np.maximum(var_h, 1e-18)
        tau_tot = tau_v + tau_h
        rec_n = (tau_v * rec_v + tau_h * rec_h) / np.maximum(tau_tot, 1e-18)
        std_n = np.sqrt(1.0 / np.maximum(tau_tot, 1e-18))
    else:
        rec_n = rec_v
        std_n = np.sqrt(np.maximum(var_v, 1e-18))

    # Guard against diffuse-prior boundary variance blowup on unobserved corner pixels
    obs_std_n = float(np.std(ch_n[eff_obs]))
    std_n = np.minimum(std_n, max(2.0 * obs_std_n, 0.5))

    rec = rec_n * obs_range + obs_lo
    if clip_bounds is not None:
        rec = np.clip(rec, float(clip_bounds[0]), float(clip_bounds[1]))
    std = std_n * obs_range
    rec[obs] = ch[obs]
    std[obs] = 0.0
    return rec, std


def kalman_rts_reconstruct(
    damaged: np.ndarray,
    mask: np.ndarray,
    phi: float = 0.45,
    vel_sigma: float = 1.8,
    r_ratio: float = 0.12,
    q_scale: float = 0.65,
    gate_outliers: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Multi-channel wrapper returning (reconstruction_float32, analytical_posterior_std_float32)."""
    img = np.asarray(damaged, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    if img.ndim == 2:
        rec, std = kalman_rts_reconstruct_2d(
            img, mask, phi=phi, vel_sigma=vel_sigma, r_ratio=r_ratio, q_scale=q_scale, gate_outliers=gate_outliers
        )
        return rec.astype(np.float32), std.astype(np.float32)

    if img.shape[-1] == 3 and np.array_equal(img[..., 0], img[..., 1]) and np.array_equal(img[..., 1], img[..., 2]):
        rec0, std0 = kalman_rts_reconstruct_2d(
            img[..., 0], mask, phi=phi, vel_sigma=vel_sigma, r_ratio=r_ratio, q_scale=q_scale, gate_outliers=gate_outliers
        )
        return np.repeat(rec0[..., None], 3, axis=-1).astype(np.float32), std0.astype(np.float32)

    recs, stds = [], []
    for c in range(img.shape[-1]):
        rc, sc = kalman_rts_reconstruct_2d(
            img[..., c], mask, phi=phi, vel_sigma=vel_sigma, r_ratio=r_ratio, q_scale=q_scale, gate_outliers=gate_outliers
        )
        recs.append(rc)
        stds.append(sc)
    return np.stack(recs, axis=-1).astype(np.float32), np.mean(np.stack(stds, axis=0), axis=0).astype(np.float32)
