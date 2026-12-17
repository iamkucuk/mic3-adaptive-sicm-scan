#!/usr/bin/env python3
"""
pvs.py - Predict-Verify-Skip (PVS) scan policies, equal-time uniform baselines, fill and
audit-calibrated uncertainty for Challenge 1.2. Fixed design in PREREG.md Section 5.

Policies plug into hw_generator.simulate_raster / simulate_hopping and only ever receive measured
values. run_sequence() scans a time-lapse frame by frame and returns, per frame, the scan record,
the reconstruction, the uncertainty map (std units, as evaluate.py expects) and diagnostics.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.ndimage import uniform_filter1d, maximum_filter1d, maximum_filter, minimum_filter, uniform_filter

import hw_generator as hg

Z90 = 1.645


# ----------------------------------------------------------------------------- small helpers

def win_max_mean(a, w=9, axis=-1):
    """Largest w-px moving mean of a along `axis` (the windowed statistic of PREREG step 1-2)."""
    return uniform_filter1d(np.asarray(a, float), w, axis=axis, mode="nearest").max(axis=axis)


def gap_error_table(P, dy_max):
    """E[y, g] = largest 9-px moving mean of |P - linear bridge of P between y and y+g| over the
    skipped lines. E[:, 0] and E[:, 1] = 0. Lines with y+g > H-1 get +inf."""
    H, W = P.shape
    E = np.full((H, dy_max + 1), np.inf)
    E[:, :2] = 0.0
    for g in range(2, dy_max + 1):
        if g > H - 1:
            break
        top, bot = P[:H - g], P[g:]
        m = np.zeros(H - g)
        for j in range(1, g):
            br = (1 - j / g) * top + (j / g) * bot
            m = np.maximum(m, win_max_mean(np.abs(P[j:H - g + j] - br)))
        E[:H - g, g] = m
    return E


def x_gap_error_row(p, dx_max):
    """Ex[x, g] = max |p - bridge| over the pixels skipped by an x-stride g from x (one row)."""
    W = p.shape[0]
    Ex = np.full((W, dx_max + 1), np.inf)
    Ex[:, :2] = 0.0
    for g in range(2, dx_max + 1):
        if g > W - 1:
            break
        a, b = p[:W - g], p[g:]
        m = np.zeros(W - g)
        for j in range(1, g):
            m = np.maximum(m, np.abs(p[j:W - g + j] - ((1 - j / g) * a + (j / g) * b)))
        Ex[:W - g, g] = m
    return Ex


def _interp_axis(V, usable, axis):
    """Linear interpolation of V along `axis` from usable pixels. Returns (est, span, jump, pos, ok)
    where span = distance between the bracketing usable pixels (0 if usable), jump = |V_hi - V_lo|,
    pos = 4u(1-u) (u = position in the gap), ok = a bracket on both sides exists."""
    Vt = V if axis == 0 else V.T
    Ut = usable if axis == 0 else usable.T
    n, m = Vt.shape
    est = np.full((n, m), np.nan)
    span = np.full((n, m), np.inf)
    jump = np.zeros((n, m))
    pos = np.zeros((n, m))
    ok = np.zeros((n, m), bool)
    idx = np.arange(n)
    for c in range(m):
        r = np.flatnonzero(Ut[:, c])
        if r.size == 0:
            continue
        v = Vt[r, c]
        est[:, c] = np.interp(idx, r, v)
        k = np.searchsorted(r, idx)                 # first usable >= idx
        hi = np.clip(k, 0, r.size - 1)
        lo = np.clip(k - 1, 0, r.size - 1)
        exact = (k < r.size) & (r[hi] == idx)
        inside = (k > 0) & (k < r.size)
        lo_i, hi_i = r[lo], r[hi]
        sp = np.where(inside, hi_i - lo_i, np.where(k == 0, 2 * (r[0] - idx) + 1, 2 * (idx - r[-1]) + 1))
        sp = np.where(exact, 0, sp).astype(float)
        u = np.where(inside & ~exact, (idx - lo_i) / np.maximum(hi_i - lo_i, 1), 0.0)
        span[:, c] = sp
        jump[:, c] = np.where(inside & ~exact, np.abs(v[hi] - v[lo]), 0.0)
        pos[:, c] = 4 * u * (1 - u)
        ok[:, c] = inside | exact
    if axis == 1:
        return est.T, span.T, jump.T, pos.T, ok.T
    return est, span, jump, pos, ok


def bridge(V, usable, rho):
    """Pitch-aware spatial bridge: inverse-squared-span weighting of the direct y-bridge (span x rho),
    the direct x-bridge, and (on unmeasured rows of 2D hopping scans) the 2D separable bridge
    (y-interpolation of x-bridged measured rows, weighted by 1 / ((sy_row * rho)^2 + sx_brack^2)).
    Returns S, jump, pos (all (H, W)); usable pixels are returned exactly."""
    ey, sy, jy, py, oky = _interp_axis(V, usable, 0)
    ex, sx, jx, px, okx = _interp_axis(V, usable, 1)
    wy = np.where(np.isfinite(ey), 1.0 / np.maximum(sy * rho, 1e-9) ** 2, 0.0)
    wx = np.where(np.isfinite(ex), 1.0 / np.maximum(sx, 1e-9) ** 2, 0.0)
    wy = np.where(oky | ~okx, wy, wy * 1e-3)        # prefer a two-sided bracket
    wx = np.where(okx | ~oky, wx, wx * 1e-3)

    num_S = wy * np.nan_to_num(ey) + wx * np.nan_to_num(ex)
    num_j = wy * jy + wx * jx
    num_p = wy * py + wx * px
    tot = wy + wx

    # 2D separable bridge on unmeasured rows when measured rows are sparse (hopping)
    row_ok = np.isfinite(ex)
    unmeas_rows = ~row_ok
    if np.any(unmeas_rows) and np.any(row_ok & ~usable):
        exy, sy2, jy2, py2, oky2 = _interp_axis(np.nan_to_num(ex), row_ok, 0)
        sx_y, _, _, _, _ = _interp_axis(np.nan_to_num(sx), row_ok, 0)
        jx_y, _, _, _, _ = _interp_axis(np.nan_to_num(jx), row_ok, 0)
        px_y, _, _, _, _ = _interp_axis(np.nan_to_num(px), row_ok, 0)
        eff_sp2 = (sy2 * rho) ** 2 + np.nan_to_num(sx_y) ** 2
        wxy = np.where(unmeas_rows & np.isfinite(exy), 1.0 / np.maximum(eff_sp2, 1e-9), 0.0)
        wxy = np.where(oky2, wxy, wxy * 1e-3)
        j2d = np.hypot(jy2, np.nan_to_num(jx_y))
        p2d = np.maximum(py2, np.nan_to_num(px_y))
        num_S = num_S + wxy * np.nan_to_num(exy)
        num_j = num_j + wxy * j2d
        num_p = num_p + wxy * p2d
        tot = tot + wxy

    if np.any(tot == 0):
        raise RuntimeError("bridge: pixel with no usable neighbour in 2D")
    S = num_S / tot
    jump = num_j / tot
    pos = num_p / tot
    S = np.where(usable, V, S)
    return S, np.where(usable, 0.0, jump), np.where(usable, 0.0, pos)


def estimate_rho(V, usable, default=1.5):
    """Row pitch / column pitch: the x-lag whose median |dz| equals the median |dz| of adjacent rows."""
    vy = usable[1:] & usable[:-1]
    if vy.sum() < 200:
        return default, False
    dy = float(np.median(np.abs(V[1:][vy] - V[:-1][vy])))
    dx = []
    for l in range(1, 9):
        vx = usable[:, l:] & usable[:, :-l]
        if vx.sum() < 200:
            return default, False
        dx.append(float(np.median(np.abs(V[:, l:][vx] - V[:, :-l][vx]))))
    dx = np.maximum.accumulate(np.array(dx))
    if dy <= dx[0]:
        return 1.0, True
    if dy >= dx[-1]:
        return 8.0, True
    return float(np.interp(dy, dx, np.arange(1, 9))), True


def gp_kriging_fill(V, usable, rho):
    """Exact 2D anisotropic separable Matern-3/2 Gaussian Process (Kriging) reconstructor
    for Cartesian grid masks (uniform raster 1D or uniform hopping 2D grids).
    Returns (mean_rec, gp_std) with exact analytical GP posterior standard deviation."""
    H, W = V.shape
    obs_rows = np.flatnonzero(usable.any(axis=1))
    obs_cols = np.flatnonzero(usable.any(axis=0))
    if obs_rows.size == 0 or obs_cols.size == 0:
        raise RuntimeError("gp_kriging_fill: no usable observations")
    # Verify Cartesian grid (holds for all uniform raster and hopping grids)
    Y_grid = V[np.ix_(obs_rows, obs_cols)]
    if not np.isfinite(Y_grid).all():
        # Non-Cartesian fallback: fall back to pitch-aware bridge only if non-grid (should not happen)
        raise RuntimeError("gp_kriging_fill requires a Cartesian observation grid")
    mu = float(np.mean(Y_grid))
    Yc = Y_grid - mu
    sf2 = float(np.var(Yc))
    if sf2 <= 1e-12:
        rec = np.where(usable, V, mu)
        return rec, np.zeros((H, W), dtype=np.float64)
    sn = max(hg.fast_axis_noise(np.where(usable, V, np.nan)), 1e-4 * np.sqrt(sf2))
    sn2 = (sn ** 2) / sf2

    # Estimate isotropic physical length-scale (in x-pixel units) from observed lag-1 correlation
    # Fall back smoothly to median spacing * 3 if flat/uncorrelated
    ell_x = 12.0
    if obs_cols.size >= 4:
        diffs = np.diff(obs_cols)
        d0 = int(np.median(diffs))
        if d0 > 0:
            a, b = Yc[:, :-1], Yc[:, 1:]
            c = float(np.mean(a * b)) / sf2
            c = min(max(c, 0.05), 0.999)
            # For Matern-3/2: (1 + u) exp(-u) ~ c => approx u ~ sqrt(2*(1-c)/c) for small u, solve via Newton
            u = max(0.05, np.sqrt(max(2.0 * (1.0 - c), 1e-4)))
            for _ in range(8):
                f = (1.0 + u) * np.exp(-u) - c
                fp = -u * np.exp(-u)
                u = max(1e-3, u - f / min(fp, -1e-9))
            ell_x = float(np.clip(np.sqrt(3.0) * d0 / u, 2.0, 60.0))

    def _matern32(a_idx, b_idx, scale):
        r = np.abs(a_idx[:, None] - b_idx[None, :]) * scale
        u = np.sqrt(3.0) * r
        return (1.0 + u) * np.exp(-u)

    Ky_oo = _matern32(obs_rows.astype(float), obs_rows.astype(float), rho / ell_x)
    Kx_oo = _matern32(obs_cols.astype(float), obs_cols.astype(float), 1.0 / ell_x)
    Ky_so = _matern32(np.arange(H, dtype=float), obs_rows.astype(float), rho / ell_x)
    Kx_so = _matern32(np.arange(W, dtype=float), obs_cols.astype(float), 1.0 / ell_x)

    lam_y, Qy = np.linalg.eigh(Ky_oo)
    lam_x, Qx = np.linalg.eigh(Kx_oo)
    lam_y = np.maximum(lam_y, 0.0)
    lam_x = np.maximum(lam_x, 0.0)
    denom = lam_y[:, None] * lam_x[None, :] + max(sn2, 1e-6)

    # Exact 2D Kronecker GP posterior mean
    Y_rot = Qy.T @ Yc @ Qx
    alpha = Qy @ (Y_rot / denom) @ Qx.T
    mean_rec = mu + Ky_so @ alpha @ Kx_so.T
    mean_rec = np.where(usable, V, mean_rec)

    # Exact 2D Kronecker GP posterior variance
    Ay2 = (Ky_so @ Qy) ** 2
    Ax2 = (Kx_so @ Qx) ** 2
    var_norm = np.maximum(1.0 - Ay2 @ (1.0 / denom) @ Ax2.T, 1e-12)
    gp_std = np.sqrt(sf2 * var_norm)
    gp_std = np.where(usable, 0.0, gp_std)
    return mean_rec, gp_std


# ----------------------------------------------------------------------------- policies

@dataclass
class PVSConfig:
    kappa: float = 4.0         # surprise threshold, x median normalized innovation of previous frame
    tau: float = 2.0           # fusion gate, x median local residual
    audit: bool = True         # in-pass audit (withheld measurements)
    mode: str = "select"       # "select" (audit chooses spatial/fused) | "spatial" | "fused"
    audit_frac_raster: float = 0.05  # Finding 7a: budget-proportional raster audit lines (5% of budget, min 2)
    audit_frac: float = 0.05   # hopping audit share of planned omissions
    plan_use: float = 0.97     # planned share of the budget


class _Innovation:
    """Causal gain/offset of the prior against the lines measured so far in this frame."""

    def __init__(self):
        self.s = np.zeros(5)   # n, sum p, sum v, sum pp, sum pv

    def add(self, p, v):
        ok = np.isfinite(v)
        p, v = p[ok], v[ok]
        self.s += [p.size, p.sum(), v.sum(), (p * p).sum(), (p * v).sum()]

    def ab(self):
        n, sp, sv, spp, spv = self.s
        if n < 2:
            return 1.0, 0.0
        var = spp - sp * sp / n
        if var <= 1e-12 * max(spp, 1.0) or n < 600:
            return 1.0, (sv - sp) / n
        a = (spv - sp * sv / n) / var
        return a, (sv - a * sp) / n


class RasterPVS:
    """Raster AFM PVS policy (whole lines). Persistent across the frames of one sequence."""

    def __init__(self, cfg: PVSConfig, seed: int):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.prior = None
        self.prev_stats = None
        self.frame_idx = 0
        self.log = {}

    # -- planning helpers
    def _cost(self, g):
        return hg.raster_stride_cost(g, self.tm)

    def _min_finish(self, forced):
        """Minimum time from line y (already measured) to the end, respecting dy_max and forced lines."""
        H, D = self.H, self.dy
        mf = np.full(H, np.inf)
        mf[H - 1] = 0.0
        nxt_forced = np.full(H, H)
        nf = H
        for y in range(H - 1, -1, -1):
            nxt_forced[y] = nf
            if forced[y]:
                nf = y
        for y in range(H - 2, -1, -1):
            gmax = min(D, H - 1 - y, nxt_forced[y] - y)
            best = np.inf
            for g in range(1, gmax + 1):
                c = 1.0 + self._cost(g) + mf[y + g]
                if c < best:
                    best = c
            mf[y] = best
        return mf, nxt_forced

    def _replay(self, theta):
        """Greedy schedule on the prior's gap-error table; returns (time, n_gaps)."""
        y, t, gaps = 0, 1.0, 0
        H = self.H
        while y < H - 1:
            gmax = min(self.dy, H - 1 - y, self.nxt_forced[y] - y)
            g = 1
            for gg in range(gmax, 1, -1):
                if self.E[y, gg] <= theta:
                    g = gg
                    break
            t += 1.0 + self._cost(g)
            gaps += g > 1
            y += g
        return t, gaps

    def begin_frame(self, shape, profile, ages_before, budget, history):
        self.H, self.W = shape
        self.dy, self.tm, self.T = profile.dy_max, profile.time, budget
        rot = (np.arange(self.H) % profile.age_max) == (self.frame_idx % profile.age_max)
        self.forced = rot | ((ages_before + 1) >= profile.age_max)
        self.forced[0] = True
        self.forced[self.H - 1] = True
        self.mf, self.nxt_forced = self._min_finish(self.forced)
        t0 = time.perf_counter()
        if self.prior is None:
            E = np.tile(np.arange(self.dy + 1, dtype=float) - 1.0, (self.H, 1))
            tie = ((np.arange(self.H) * 0.61803398875) % 1.0)[:, None]
            E[:, 2:] = E[:, 2:] + 0.99 * tie
            E[:, :2] = 0.0
            for g in range(2, self.dy + 1):
                E[self.H - g:, g] = np.inf
            self.local_range = None
            self.prior_sn = 1.0
            self.prior_rng = 1.0
        else:
            E = gap_error_table(self.prior, self.dy)
            self.local_range = maximum_filter(self.prior, size=9) - minimum_filter(self.prior, size=9)
            self.prior_sn = hg.fast_axis_noise(self.prior)
            self.prior_rng = float(self.prior.max() - self.prior.min()) or 1.0
        self.E = E
        n_audit = max(2, int(round(self.cfg.audit_frac_raster * budget))) if self.cfg.audit else 0
        min_frame = 1.0 + self.mf[0]
        audit_unit = 1.0 + 2 * self._cost(2)
        if n_audit > 0:
            max_aud = max(0, int((0.99 * budget - min_frame) / max(audit_unit, 1e-9)))
            n_audit = min(n_audit, max_aud)
        target = max(min_frame, self.cfg.plan_use * budget - n_audit * audit_unit)
        fin = np.isfinite(E) & (E > 0)
        lo, hi = 0.0, float(E[fin].max()) if fin.any() else 1.0
        if self._replay(lo)[0] <= target:
            theta = lo
        else:
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                if self._replay(mid)[0] > target:
                    lo = mid
                else:
                    hi = mid
            theta = hi
        self.theta = theta
        _, gaps = self._replay(theta)
        self.p_audit = min(1.0, n_audit / max(gaps, 1)) if n_audit else 0.0
        # Stratified audit target rows across frame height (ensures audit covers glass + cell edges)
        if n_audit > 0:
            edges = np.linspace(1, self.H - 2, n_audit + 1)
            self.audit_targets = sorted(
                int(self.rng.uniform(edges[i], edges[i + 1])) for i in range(n_audit)
            )
        else:
            self.audit_targets = []
        self.audit_idx = 0
        self.audit_unit = audit_unit
        self.t_used = 0.0
        self.wake = 0
        self.pending = None
        self.inn = _Innovation()
        self.stats, self.surprises = [], []
        self.log = {"plan_s": time.perf_counter() - t0, "theta": theta, "p_audit": self.p_audit, "n_audit_target": n_audit}

    def next_line(self, y, values, valid, role):
        self.t_used += 1.0
        if role != "audit" and self.prior is not None and valid.any():
            p = self.prior[y]
            self.inn.add(p, values)
            a, b = self.inn.ab()
            # Finding 7c: scale-invariant 2D local-roughness normalized innovation
            scale_a = max(abs(a), 0.1)
            floor = max(scale_a * self.prior_sn, 0.005 * scale_a * self.prior_rng)
            denom = np.maximum(scale_a * self.local_range[y], floor)
            d = np.abs(values - (a * p + b)) / denom
            d = np.where(valid, d, 0.0)
            st = float(win_max_mean(d))
            self.stats.append(st)
            ref = np.median(self.prev_stats) if self.prev_stats else (np.median(self.stats) if len(self.stats) >= 5 else None)
            if ref is not None and st > self.cfg.kappa * max(ref, 1e-9):
                self.surprises.append(y)
                self.wake = self.dy
                self.pending = None
        # Finding 7b: wake only on severe line loss (<85% valid), not on minor partial scars
        if role != "audit" and float(valid.mean()) < 0.85:
            self.wake = max(self.wake, 1)
        if y >= self.H - 1:
            return None
        if self.pending is not None:
            y2 = self.pending
            self.pending = None
            self.t_used += self._cost(y2 - y)
            return y2, "fill"
        gmax = min(self.dy, self.H - 1 - y, self.nxt_forced[y] - y)
        rem_aud_reserve = (len(self.audit_targets) - self.audit_idx) * self.audit_unit
        if self.wake > 0:
            g = 1
            self.wake -= 1
        else:
            g = 1
            for gg in range(gmax, 1, -1):
                if self.E[y, gg] <= self.theta:
                    g = gg
                    break
        # Reserve budget for remaining stratified audit lines so wake/fill never starves calibration
        while g < gmax and self.t_used + 1.0 + self._cost(g) + self.mf[y + g] + rem_aud_reserve > self.T:
            g += 1
        while g < gmax and self.t_used + 1.0 + self._cost(g) + self.mf[y + g] > self.T:
            g += 1
        if self.t_used + 1.0 + self._cost(g) + self.mf[y + g] > self.T:
            g = min(range(1, gmax + 1), key=lambda gg: 1.0 + self._cost(gg) + self.mf[y + gg])
        # Advance past any skipped audit target strictly behind y
        while self.audit_idx < len(self.audit_targets) and self.audit_targets[self.audit_idx] <= y:
            self.audit_idx += 1
        if g >= 2 and self.audit_idx < len(self.audit_targets) and self.audit_targets[self.audit_idx] < y + g:
            j = self.audit_targets[self.audit_idx] - y
            extra = 1.0 + self._cost(j) + self._cost(g - j) - self._cost(g)
            if self.t_used + extra + 1.0 + self._cost(g) + self.mf[y + g] <= self.T:
                self.audit_idx += 1
                self.pending = y + g
                self.t_used += self._cost(j)
                return y + j, "audit"
        self.t_used += self._cost(g)
        return y + g, "fill"

    def end_frame(self, recon):
        self.prior = recon
        self.prev_stats = self.stats if self.stats else None
        self.frame_idx += 1


class RasterUniform:
    """Same evenly spaced lines every frame: the most lines with time <= budget, row 0 and last row in."""

    def __init__(self, profile, H, budget):
        best = None
        for n in range(2, H + 1):
            rows = np.unique(np.round(np.linspace(0, H - 1, n)).astype(int))
            if np.diff(rows).max() > profile.dy_max:
                continue
            if hg.raster_time(rows, profile.time) <= budget:
                best = rows
        if best is None:
            raise RuntimeError("no uniform raster schedule fits the budget")
        self.rows = best
        self.prior = None
        self.log = {}

    def begin_frame(self, shape, profile, ages_before, budget, history):
        self.i = 0
        self.log = {"plan_s": 0.0}

    def next_line(self, y, values, valid, role):
        self.i += 1
        if self.i >= len(self.rows):
            return None
        return int(self.rows[self.i]), "fill"

    def end_frame(self, recon):
        pass


def uniform_grid(H, W, profile, budget, family):
    """Evenly spaced hopping grid of family 'rows' (all columns kept), 'cols' (all rows kept) or
    'balanced'; the largest grid with time <= budget and strides within dy_max/dx_max."""
    def grid(ny, nx):
        r = np.unique(np.round(np.linspace(0, H - 1, ny)).astype(int))
        c = np.unique(np.round(np.linspace(0, W - 1, nx)).astype(int))
        if np.diff(r).max(initial=1) > profile.dy_max or np.diff(c).max(initial=1) > profile.dx_max:
            return None
        m = np.zeros((H, W), bool)
        m[np.ix_(r, c)] = True
        return m
    best, bestn = None, -1
    if family == "rows":
        cand = [(ny, W) for ny in range(2, H + 1)]
    elif family == "cols":
        cand = [(H, nx) for nx in range(2, W + 1)]
    else:
        cand = [(max(2, int(round(H * f))), max(2, int(round(W * f)))) for f in np.linspace(0.2, 1.0, 400)]
    for ny, nx in cand:
        m = grid(ny, nx)
        if m is None:
            continue
        if hg.hopping_time_of_grid(m, profile.time) <= budget and m.sum() > bestn:
            best, bestn = m, int(m.sum())
    if best is None:
        raise RuntimeError(f"no uniform {family} grid fits the budget")
    return best


class RasterUniformRotating:
    """Round-robin rotating uniform raster baseline at equal time budget <= T, respecting age_max
    (shifts interior line phase by frame_idx % stride; row 0 and last row always measured)."""

    def __init__(self, profile, H, budget):
        self.H = H
        self.profile = profile
        self.budget = budget
        self.frame_idx = 0
        self.prior = None
        self.log = {}
        # Find smallest integer stride s <= age_max (and <= dy_max) whose worst phase fits <= budget
        best_s = None
        for s in range(1, min(profile.dy_max, profile.age_max) + 1):
            ok = True
            for ph in range(s):
                rows = np.unique(np.concatenate([[0, H - 1], np.arange(ph, H, s)]))
                if np.diff(rows).max() > profile.dy_max or hg.raster_time(rows, profile.time) > budget:
                    ok = False
                    break
            if ok:
                best_s = s
                break
        if best_s is None:
            raise RuntimeError("no rotating uniform raster schedule fits the budget")
        self.stride = best_s

    def begin_frame(self, shape, profile, ages_before, budget, history):
        ph = self.frame_idx % self.stride
        self.rows = np.unique(np.concatenate([[0, self.H - 1], np.arange(ph, self.H, self.stride)]))
        # Add extra evenly spaced rows if budget headroom remains (to match static uniform's exact time budget)
        cur_set = set(int(r) for r in self.rows)
        rem_rows = [r for r in range(1, self.H - 1) if r not in cur_set]
        # Deterministic evenly-spaced order rotated by frame_idx
        if rem_rows:
            step = max(1, len(rem_rows) // 17)
            order = [rem_rows[(i * 7 + self.frame_idx * 13) % len(rem_rows)] for i in range(len(rem_rows))]
            seen = set()
            for r in order:
                if r in seen or r in cur_set:
                    continue
                seen.add(r)
                cand = np.sort(np.append(self.rows, r))
                if hg.raster_time(cand, self.profile.time) <= self.budget:
                    self.rows = cand
                    cur_set.add(r)
        self.i = 0
        self.log = {"plan_s": 0.0, "rot_stride": self.stride}

    def next_line(self, y, values, valid, role):
        self.i += 1
        if self.i >= len(self.rows):
            return None
        return int(self.rows[self.i]), "fill"

    def end_frame(self, recon):
        self.prior = recon
        self.frame_idx += 1


class HoppingGridRotating:
    """Round-robin rotating uniform 2D hopping baseline at equal time <= T, respecting row age_max."""

    def __init__(self, H, W, profile, budget, family):
        self.H, self.W, self.profile, self.budget, self.family = H, W, profile, budget, family
        self.frame_idx = 0
        self.prior = None
        self.log = {}
        # Base uniform grid gives target (ny, nx) counts
        base = uniform_grid(H, W, profile, budget, family)
        self.base_ny = int(base.any(axis=1).sum())
        self.base_nx = int(base.any(axis=0).sum())

    def _shifted_indices(self, n_total, n_keep, max_step, shift):
        if n_keep >= n_total:
            return np.arange(n_total, dtype=int)
        # Uniform interior positions shifted cyclically by shift within one spacing interval
        step = (n_total - 1) / max(n_keep - 1, 1)
        pos = np.linspace(0, n_total - 1, n_keep)
        off = (shift % max(1, int(round(step)))) if step >= 1.5 else 0
        idx = np.unique(np.clip(np.round(pos + off).astype(int), 0, n_total - 1))
        idx = np.unique(np.concatenate([[0, n_total - 1], idx]))
        # Ensure max gap <= max_step
        fixed = [int(idx[0])]
        for v in idx[1:]:
            v = int(v)
            while v - fixed[-1] > max_step:
                fixed.append(fixed[-1] + max_step)
            fixed.append(v)
        return np.array(sorted(set(fixed)), dtype=int)

    def begin_frame(self, shape, profile, ages_before, budget, history):
        # Guarantee row-level age_max by merging any aged-out rows
        ny, nx = self.base_ny, self.base_nx
        forced_y = np.flatnonzero((ages_before + 1) >= profile.age_max)
        while True:
            rs = self._shifted_indices(self.H, ny, profile.dy_max, self.frame_idx)
            if forced_y.size:
                rs = np.unique(np.concatenate([rs, forced_y]))
            cs = self._shifted_indices(self.W, nx, profile.dx_max, self.frame_idx)
            m = np.zeros((self.H, self.W), bool)
            m[np.ix_(rs, cs)] = True
            if hg.hopping_time_of_grid(m, profile.time) <= budget:
                break
            if nx > (self.W // profile.dx_max + 2):
                nx -= 1
            elif ny > (self.H // profile.dy_max + 2):
                ny -= 1
            else:
                # Trim non-forced rows down to budget
                break
        self.pts = np.argwhere(m)
        self.i = 0
        self.log = {"plan_s": 0.0}

    def next_point(self, y, x, z):
        self.i += 1
        if self.i >= len(self.pts):
            return None
        yy, xx = self.pts[self.i]
        return int(yy), int(xx), "fill", None

    def end_frame(self, recon):
        self.prior = recon
        self.frame_idx += 1


class HoppingGrid:
    def __init__(self, grid):
        self.pts = np.argwhere(grid)
        self.prior = None
        self.log = {}

    def begin_frame(self, shape, profile, ages_before, budget, history):
        self.i = 0
        self.log = {"plan_s": 0.0}

    def next_point(self, y, x, z):
        self.i += 1
        if self.i >= len(self.pts):
            return None
        yy, xx = self.pts[self.i]
        return int(yy), int(xx), "fill", None

    def end_frame(self, recon):
        pass


class HoppingPVS:
    """Hopping SICM PVS: rows scheduled like the raster policy; inside a measured row the x-stride
    follows the same threshold on the prior's within-row bridge error; fixed retract height."""

    def __init__(self, cfg: PVSConfig, seed: int):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.prior = None
        self.prev_stats = None
        self.frame_idx = 0
        self.log = {}

    def _row_plan(self, y, theta):
        """Greedy x positions on row y for threshold theta (always starts at 0, ends at W-1)."""
        W, D = self.W, self.dx
        Ex = self.Ex[y]
        xs = [0]
        x = 0
        while x < W - 1:
            g = 1
            for gg in range(min(D, W - 1 - x), 1, -1):
                if Ex[x, gg] <= theta:
                    g = gg
                    break
            x += g
            xs.append(x)
        return xs

    def _row_cost(self, y, theta):
        xs = self._row_plan(y, theta)
        g = np.diff(xs)
        return len(xs) + self.tm.phi_xy * float(np.maximum(g - 1, 0).sum()), int(np.maximum(g - 1, 0).sum())

    def _precompute_min_finish(self):
        """Exact minimum remaining time: min_x_rem[x] from (y, x) after hop at x to end of row W-1,
        and mf_after_row[y] from end of row y (at x=W-1) to end of frame (H-1, W-1)."""
        H, W, Dy, Dx, phi = self.H, self.W, self.dy, self.dx, self.tm.phi_xy
        mx = np.full(W, np.inf)
        mx[W - 1] = 0.0
        for x in range(W - 2, -1, -1):
            gmax = min(Dx, W - 1 - x)
            best = np.inf
            for g in range(1, gmax + 1):
                c = phi * max(0.0, g - 1.0) + 1.0 + mx[x + g]
                if c < best:
                    best = c
            mx[x] = best
        min_full_row = 1.0 + mx[0]
        mf = np.full(H, np.inf)
        mf[H - 1] = 0.0
        for y in range(H - 2, -1, -1):
            gmax = min(Dy, H - 1 - y, self.nxt_forced[y] - y)
            best = np.inf
            for g in range(1, gmax + 1):
                fly = phi * max(0.0, float(np.hypot(g, W - 1)) - 1.0)
                c = fly + min_full_row + mf[y + g]
                if c < best:
                    best = c
            mf[y] = best
        self.min_x_rem = mx
        self.min_full_row = min_full_row
        self.mf_after_row = mf

    def _replay(self, theta):
        H = self.H
        y = 0
        t, omit = 0.0, 0
        while True:
            c, om = self._row_cost(y, theta)
            t += c
            omit += om
            if y >= H - 1:
                break
            gmax = min(self.dy, H - 1 - y, self.nxt_forced[y] - y)
            g = 1
            for gg in range(gmax, 1, -1):
                if self.E[y, gg] <= theta:
                    g = gg
                    break
            omit += (g - 1) * self.W
            t += self.tm.phi_xy * max(0.0, np.hypot(g, self.W - 1) - 1.0)
            y += g
        return t, omit

    def begin_frame(self, shape, profile, ages_before, budget, history):
        self.H, self.W = shape
        self.dy, self.dx, self.tm, self.T = profile.dy_max, profile.dx_max, profile.time, budget
        rot = (np.arange(self.H) % profile.age_max) == (self.frame_idx % profile.age_max)
        self.forced = rot | ((ages_before + 1) >= profile.age_max)
        self.forced[0] = True
        self.forced[self.H - 1] = True
        nf, self.nxt_forced = self.H, np.full(self.H, self.H)
        for y in range(self.H - 1, -1, -1):
            self.nxt_forced[y] = nf
            if self.forced[y]:
                nf = y
        self._precompute_min_finish()
        t0 = time.perf_counter()
        if self.prior is None:
            E = np.tile(np.arange(self.dy + 1, dtype=float) - 1.0, (self.H, 1))
            tie_y = ((np.arange(self.H) * 0.61803398875) % 1.0)[:, None]
            E[:, 2:] = E[:, 2:] + 0.99 * tie_y
            E[:, :2] = 0.0
            Ex = np.tile(np.arange(self.dx + 1, dtype=float) - 1.0, (self.H, self.W, 1))
            tie_x = ((np.arange(self.W) * 0.61803398875) % 1.0)[None, :, None]
            Ex[:, :, 2:] = Ex[:, :, 2:] + 0.99 * tie_x
            Ex[:, :, :2] = 0.0
            for g in range(2, self.dy + 1):
                E[self.H - g:, g] = np.inf
            for g in range(2, self.dx + 1):
                Ex[:, self.W - g:, g] = np.inf
        else:
            E = gap_error_table(self.prior, self.dy)
            Ex = np.stack([x_gap_error_row(self.prior[y], self.dx) for y in range(self.H)])
            self.local_range = maximum_filter(self.prior, size=9) - minimum_filter(self.prior, size=9)
            self.prior_sn = hg.fast_axis_noise(self.prior)
            self.prior_rng = float(self.prior.max() - self.prior.min()) or 1.0
        if self.prior is None:
            self.local_range = None
            self.prior_sn = 1.0
            self.prior_rng = 1.0
        self.E, self.Ex = E, Ex
        min_frame = self.min_full_row + self.mf_after_row[0]
        target = max(min_frame, self.cfg.plan_use * budget / (1.0 + (self.cfg.audit_frac if self.cfg.audit else 0.0)))
        fin = np.isfinite(E) & (E > 0)
        hi = max(float(E[fin].max()) if fin.any() else 1.0, float(Ex[np.isfinite(Ex)].max()))
        lo = 0.0
        if self._replay(lo)[0] <= target:
            theta = lo
        else:
            for _ in range(22):
                mid = 0.5 * (lo + hi)
                if self._replay(mid)[0] > target:
                    lo = mid
                else:
                    hi = mid
            theta = hi
        self.theta = theta
        _, omit = self._replay(theta)
        n_aud = self.cfg.audit_frac * omit if self.cfg.audit else 0.0
        n_xgaps = max(1, int(omit * 0.5 / max(self.dx - 1, 1)))
        self.p_ax = min(1.0, 0.5 * n_aud / n_xgaps) if n_aud else 0.0
        n_ygaps = max(1, self.H // max(self.dy, 1))
        self.p_ay = min(1.0, 0.5 * n_aud / (self.W / self.dx) / n_ygaps) if n_aud else 0.0
        self.t_used = 0.0
        self.row_mode = "fill"
        self.pending_row = None
        self.wake = 0
        self.inn = _Innovation()
        self.stats, self.surprises = [], []
        self.row_buf = []
        self.pending_x = None
        self._fly = [self.tm.phi_xy * max(0.0, float(np.hypot(g, self.W - 1)) - 1.0) for g in range(self.dy + 1)]
        self.log = {"plan_s": time.perf_counter() - t0, "theta": theta, "p_ax": self.p_ax, "p_ay": self.p_ay}

    def next_point(self, y, x, z):
        self.t_used += 1.0
        if self.prior is not None and self.row_mode != "audit":
            self.row_buf.append((x, z))
        W, D, phi = self.W, self.dx, self.tm.phi_xy
        if x >= W - 1 and self.pending_x is None:
            return self._end_row(y, x)
        if self.pending_x is not None:
            x2 = self.pending_x
            self.pending_x = None
            self.t_used += phi * max(0.0, x2 - x - 1.0)
            return y, x2, self.row_mode if self.row_mode == "audit" else "fill", None
        if self.row_mode == "audit":
            x2 = min(x + D, W - 1)
            self.t_used += phi * max(0.0, x2 - x - 1.0)
            return y, x2, "audit", None
        gmax = min(D, W - 1 - x)
        g = 1
        if self.wake <= 0:
            Ex = self.Ex[y, x]
            for gg in range(gmax, 1, -1):
                if Ex[gg] <= self.theta:
                    g = gg
                    break
        rest_after = self.mf_after_row[y]
        while g < gmax and self.t_used + phi * max(0.0, g - 1.0) + 1.0 + self.min_x_rem[x + g] + rest_after > self.T:
            g += 1
        if g >= 2 and self.p_ax > 0 and self.rng.random() < self.p_ax:
            j = int(self.rng.integers(1, g))
            step_cost = phi * max(0.0, j - 1.0) + 1.0 + phi * max(0.0, g - j - 1.0) + 1.0
            if self.t_used + step_cost + self.min_x_rem[x + g] + rest_after <= self.T:
                self.pending_x = x + g
                self.t_used += phi * max(0.0, j - 1.0)
                return y, x + j, "audit", None
        self.t_used += phi * max(0.0, g - 1.0)
        return y, x + g, "fill", None

    def _verify_row(self, y):
        # Note: in hopping mode, win_max_mean(d, w=min(9, d.size)) averages over 9 consecutive
        # measured hops, which spans 9..36 physical columns depending on local x-stride (1..dx_max).
        if self.prior is None or not self.row_buf or self.row_mode == "audit":
            self.row_buf = []
            return
        xs = np.array([b[0] for b in self.row_buf])
        zs = np.array([b[1] for b in self.row_buf])
        p = self.prior[y, xs]
        self.inn.add(p, zs)
        a, b = self.inn.ab()
        scale_a = max(abs(a), 0.1)
        floor = max(scale_a * self.prior_sn, 0.005 * scale_a * self.prior_rng)
        denom = np.maximum(scale_a * self.local_range[y, xs], floor)
        d = np.abs(zs - (a * p + b)) / denom
        st = float(win_max_mean(d, w=min(9, d.size)))
        self.stats.append(st)
        ref = np.median(self.prev_stats) if self.prev_stats else (np.median(self.stats) if len(self.stats) >= 5 else None)
        if ref is not None and st > self.cfg.kappa * max(ref, 1e-9):
            self.surprises.append(y)
            self.wake = self.dy
            self.pending_row = None
        self.row_buf = []

    def _end_row(self, y, x):
        self._verify_row(y)
        H = self.H
        mode_was = self.row_mode
        self.row_mode = "fill"
        if mode_was != "audit" and self.wake > 0:
            self.wake -= 1
        if y >= H - 1 and self.pending_row is None:
            return None
        if self.pending_row is not None:
            y2 = self.pending_row
            self.pending_row = None
        else:
            gmax = min(self.dy, H - 1 - y, self.nxt_forced[y] - y)
            g = 1
            if self.wake <= 0:
                for gg in range(gmax, 1, -1):
                    if self.E[y, gg] <= self.theta:
                        g = gg
                        break
            while g < gmax and self.t_used + self._fly[g] + self.min_full_row + self.mf_after_row[y + g] > self.T:
                g += 1
            if self.t_used + self._fly[g] + self.min_full_row + self.mf_after_row[y + g] > self.T:
                g = min(range(1, gmax + 1),
                        key=lambda gg: self._fly[gg] + self.min_full_row + self.mf_after_row[y + gg])
            y2 = y + g
            if g >= 2 and self.p_ay > 0 and self.rng.random() < self.p_ay:
                j = int(self.rng.integers(1, g))
                extra_aud = self._fly[j] + self.min_full_row + self._fly[g - j] + self.min_full_row + self.mf_after_row[y2]
                if self.t_used + extra_aud <= self.T:
                    self.pending_row = y2
                    y2 = y + j
                    self.row_mode = "audit"
        self.t_used += self.tm.phi_xy * max(0.0, float(np.hypot(y2 - y, x)) - 1.0)
        return y2, 0, self.row_mode, None

    def end_frame(self, recon):
        self.prior = recon
        self.prev_stats = self.stats if self.stats else None
        self.frame_idx += 1


class RasterSLADS(RasterPVS):
    """External dynamic-sampling baseline: SLADS-style Expected Reduction in Distortion (ERD)
    (Godaliyadda et al. 2018 / Zhang et al. 2018) adapted to monotone equal-time raster scanning.
    Allocates scan lines purely from a local weighted-gradient + local-variance ERD proxy on the
    prior reconstruction (no online surprise wake-up, no in-pass audit, no temporal value fusion)."""

    def __init__(self, seed: int = 0):
        super().__init__(PVSConfig(kappa=1e9, tau=2.0, audit=False, mode="spatial"), seed=seed)

    def begin_frame(self, shape, profile, ages_before, budget, history):
        super().begin_frame(shape, profile, ages_before, budget, history)
        if self.prior is not None:
            gy, gx = np.gradient(self.prior)
            gmag = np.hypot(gy, gx)
            mu5 = uniform_filter(self.prior, size=5, mode="nearest")
            std5 = np.sqrt(np.maximum(uniform_filter((self.prior - mu5) ** 2, size=5, mode="nearest"), 0.0))
            erd = gmag + std5
            row_erd = erd.mean(axis=1)  # SLADS global expected distortion per skipped line
            E = np.full((self.H, self.dy + 1), np.inf)
            E[:, :2] = 0.0
            for g in range(2, self.dy + 1):
                if g > self.H - 1:
                    break
                m = np.zeros(self.H - g)
                for j in range(1, g):
                    m += row_erd[j:self.H - g + j] * float(g)
                E[:self.H - g, g] = m
            self.E = E
            target = self.cfg.plan_use * budget
            fin = np.isfinite(E) & (E > 0)
            lo, hi = 0.0, float(E[fin].max()) if fin.any() else 1.0
            if self._replay(lo)[0] <= target:
                theta = lo
            else:
                for _ in range(40):
                    mid = 0.5 * (lo + hi)
                    if self._replay(mid)[0] > target:
                        lo = mid
                    else:
                        hi = mid
                theta = hi
            self.theta = theta


class HoppingSLADS(HoppingPVS):
    """External dynamic-sampling baseline: SLADS-style ERD (Godaliyadda et al. 2018 / Zhang et al. 2018)
    adapted to single-pass equal-time hopping scanning (no online surprise wake-up, no audit)."""

    def __init__(self, seed: int = 0):
        super().__init__(PVSConfig(kappa=1e9, tau=2.0, audit=False, mode="spatial"), seed=seed)

    def begin_frame(self, shape, profile, ages_before, budget, history):
        super().begin_frame(shape, profile, ages_before, budget, history)
        if self.prior is not None:
            gy, gx = np.gradient(self.prior)
            gmag = np.hypot(gy, gx)
            mu5 = uniform_filter(self.prior, size=5, mode="nearest")
            std5 = np.sqrt(np.maximum(uniform_filter((self.prior - mu5) ** 2, size=5, mode="nearest"), 0.0))
            erd = gmag + std5
            row_erd = erd.mean(axis=1)
            E = np.full((self.H, self.dy + 1), np.inf)
            E[:, :2] = 0.0
            for g in range(2, self.dy + 1):
                if g > self.H - 1:
                    break
                m = np.zeros(self.H - g)
                for j in range(1, g):
                    m += row_erd[j:self.H - g + j] * float(g)
                E[:self.H - g, g] = m
            Ex = np.full((self.H, self.W, self.dx + 1), np.inf)
            Ex[:, :, :2] = 0.0
            for g in range(2, self.dx + 1):
                if g > self.W - 1:
                    break
                m = np.zeros((self.H, self.W - g))
                for j in range(1, g):
                    m += erd[:, j:self.W - g + j] * float(g)
                Ex[:, :self.W - g, g] = m
            self.E, self.Ex = E, Ex
            target = self.cfg.plan_use * budget
            fin = np.isfinite(E) & (E > 0)
            hi = max(float(E[fin].max()) if fin.any() else 1.0, float(Ex[np.isfinite(Ex)].max()))
            lo = 0.0
            if self._replay(lo)[0] <= target:
                theta = lo
            else:
                for _ in range(22):
                    mid = 0.5 * (lo + hi)
                    if self._replay(mid)[0] > target:
                        lo = mid
                    else:
                        hi = mid
                theta = hi
            self.theta = theta


class HoppingMode2Upper:
    """Two-pass scout + zoom hopping policy. Strictly labelled as a hopping-only upper bound
    (requires revisits and scattered zoom targets; charged full XY travel and Bresenham crash check)."""

    def __init__(self, scout_step=4, seed=0):
        self.scout_step = scout_step
        self.rng = np.random.default_rng(seed)
        self.prior = None
        self.log = {}

    def begin_frame(self, shape, profile, ages_before, budget, history):
        self.H, self.W = shape
        self.tm, self.T = profile.time, budget
        s = self.scout_step
        rs = np.unique(np.append(np.arange(0, self.H, s), self.H - 1))
        cs = np.unique(np.append(np.arange(0, self.W, s), self.W - 1))
        self.scout_pts = [(int(r), int(c)) for r in rs for c in cs]
        self.phase = 1
        self.idx = 0
        self.t_used = 0.0
        self.V = np.full(shape, np.nan)
        self.M = np.zeros(shape, bool)
        self.zoom_pts = []
        self.log = {"plan_s": 0.0, "n_scout": len(self.scout_pts), "n_zoom": 0}

    def _plan_zoom(self, cur_y, cur_x):
        S, jump, pos = bridge(self.V, self.M, 1.5)
        score = jump * pos
        score[self.M] = -1.0
        cand = np.argwhere(~self.M)
        vals = score[~self.M]
        order = np.argsort(-vals)
        rem = self.T - self.t_used
        est_k = max(0, int(rem / (1.0 + self.tm.phi_xy * 2.0)))
        top = cand[order[:min(len(order), int(est_k * 1.15) + 50)]]
        if len(top) == 0:
            return []
        lex = np.lexsort((top[:, 1], top[:, 0]))
        top = top[lex]
        pts = []
        py, px, t = cur_y, cur_x, self.t_used
        for yy, xx in top:
            d = float(np.hypot(int(yy) - py, int(xx) - px))
            cost = 1.0 + self.tm.phi_xy * max(0.0, d - 1.0)
            if t + cost > self.T:
                break
            pts.append((int(yy), int(xx)))
            t += cost
            py, px = int(yy), int(xx)
        self.log["n_zoom"] = len(pts)
        return pts

    def next_point(self, y, x, z):
        self.t_used += 1.0
        self.V[y, x] = z
        self.M[y, x] = True
        if self.phase == 1:
            self.idx += 1
            if self.idx < len(self.scout_pts):
                y2, x2 = self.scout_pts[self.idx]
                self.t_used += self.tm.phi_xy * max(0.0, float(np.hypot(y2 - y, x2 - x)) - 1.0)
                return y2, x2, "fill", None
            self.phase = 2
            self.zoom_pts = self._plan_zoom(y, x)
            self.idx = 0
        if self.idx >= len(self.zoom_pts):
            return None
        y2, x2 = self.zoom_pts[self.idx]
        self.idx += 1
        self.t_used += self.tm.phi_xy * max(0.0, float(np.hypot(y2 - y, x2 - x)) - 1.0)
        return y2, x2, "fill", None

    def end_frame(self, recon):
        self.prior = recon


class AdaptiveHopPolicy:
    """Tier B stress wrapper for hopping: chooses causal retract height h = base_h + prior_rise + k_slope * slope * d.
    Wraps any hopping base policy (dense or PVS) for K2 adaptive-hop crash & time comparison.
    Height range is estimated strictly causally from the prior frame (if available) or the running
    measured [z_lo, z_hi] range — no hardcoded uint16 full-scale floor."""

    def __init__(self, base_policy, base_h=0.05, k_slope=2.0):
        self.base = base_policy
        self.base_h = base_h
        self.k_slope = k_slope
        self.prior = None
        self.log = {}

    def begin_frame(self, shape, profile, ages_before, budget, history):
        self.H, self.W = shape
        self.base.begin_frame(shape, profile, ages_before, budget, history)
        self.z_lo = np.inf
        self.z_hi = -np.inf
        p = getattr(self.base, "prior", None)
        self.prior_range = float(p.max() - p.min()) if (p is not None and float(p.max() - p.min()) > 0) else 0.0
        self.prev_z = None
        self.prev_pt = None
        self.last_slope = 0.05
        self.log = self.base.log

    def next_point(self, y, x, z):
        self.z_lo = min(self.z_lo, z)
        self.z_hi = max(self.z_hi, z)
        obs_rng = self.z_hi - self.z_lo
        zr = max(obs_rng, self.prior_range, 1e-6)
        if self.prev_z is not None:
            d = max(1.0, float(np.hypot(y - self.prev_pt[0], x - self.prev_pt[1])))
            sl = abs(z - self.prev_z) / zr / d
            self.last_slope = 0.7 * self.last_slope + 0.3 * sl
        self.prev_z = z
        self.prev_pt = (y, x)
        nxt = self.base.next_point(y, x, z)
        if nxt is None:
            return None
        y2, x2, role, _ = nxt
        d = float(np.hypot(y2 - y, x2 - x))
        prior_rise = 0.0
        if getattr(self.base, "prior", None) is not None:
            p = self.base.prior
            p_rng = float(p.max() - p.min()) or 1.0
            rr, cc = hg.bresenham((y, x), (y2, x2))
            prior_rise = max(0.0, float(p[rr, cc].max() - p[y, x]) / p_rng)
        h = min(1.04, self.base_h + prior_rise + self.k_slope * self.last_slope * min(d, 8.0))
        return y2, x2, role, h

    def end_frame(self, recon):
        self.base.end_frame(recon)
        self.prior = recon


# ----------------------------------------------------------------------------- fill + uncertainty

def fill_frame(rec: hg.ScanRecord, prior, rho_state, mode_candidates=("spatial", "fused"), tau=2.0):
    """Fill from fill-usable pixels (measured, not audit, not scarred). Returns dict per mode with
    F (fill, measured pixels exact incl. audit), s (uncertainty scale), plus shared diagnostics."""
    V = rec.values
    measured = ~rec.mask
    usable = measured & ~rec.audit
    rho, rho_ok = estimate_rho(V, usable, default=rho_state)
    S, jump, pos = bridge(V, usable, rho)
    sn = hg.fast_axis_noise(np.where(usable, V, np.nan))
    sn = max(sn, 1e-6 * (np.nanmax(V) - np.nanmin(V) + 1.0))
    out = {"rho": rho, "rho_estimated": rho_ok, "sigma_n": sn}
    s_sp = np.sqrt(sn ** 2 + (jump * pos) ** 2)
    out["spatial"] = {"F": np.where(measured, V, S), "raw": S, "s": s_sp}
    out["s_oneline"] = np.sqrt(sn ** 2 + jump ** 2)
    if prior is not None and "fused" in mode_candidates:
        pv, vv = prior[usable], V[usable]
        A = np.vstack([pv, np.ones_like(pv)]).T
        (a, b), *_ = np.linalg.lstsq(A, vv, rcond=None)
        Pa = a * prior + b
        R = np.where(usable, V - Pa, np.nan)
        Rb, _, _ = bridge(np.nan_to_num(R), usable, rho)
        Tm = Pa + Rb
        Aabs = maximum_filter1d(np.nan_to_num(np.abs(R)), 9, axis=1)
        rloc, _, _ = bridge(Aabs, usable, rho)
        med = float(np.median(Aabs[usable])) if usable.any() else 0.0
        gate = rloc <= tau * max(med, sn)
        varS = sn ** 2 + (jump * pos) ** 2
        varT = sn ** 2 + rloc ** 2
        Fu = (S / varS + Tm / varT) / (1 / varS + 1 / varT)
        Fu = np.where(gate, Fu, S)
        out["fused"] = {"F": np.where(measured, V, Fu), "raw": Fu, "s": np.sqrt(sn ** 2 + (jump * pos) ** 2 + rloc ** 2),
                        "gain": float(a), "offset": float(b), "gate_share": float(gate[~measured].mean()) if (~measured).any() else 0.0}
    return out


@dataclass
class FrameOut:
    record: hg.ScanRecord
    recon: np.ndarray
    unc: np.ndarray            # std units: half-width / 1.645
    mode: str
    lam: float
    diag: dict = field(default_factory=dict)


def _split_conformal_quantile(arr: np.ndarray, alpha: float = 0.10) -> float:
    """Exact finite-sample split-conformal (1 - alpha) order statistic."""
    n = int(arr.size)
    if n == 0:
        raise RuntimeError("Empty split-conformal calibration pool")
    s = np.sort(arr)
    idx = min(n - 1, max(0, int(math.ceil((1.0 - alpha) * (n + 1))) - 1))
    return float(s[idx])


def _grad_tercile_groups(F_raw: np.ndarray, ref_mask: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Partition pixels into 3 gradient strata (0-50%, 50-85%, 85-100%) strictly from reconstruction F_raw (no GT)."""
    gy, gx = np.gradient(F_raw)
    gmag = np.hypot(gy, gx)
    ref_vals = gmag[ref_mask]
    if ref_vals.size < 10:
        return np.zeros(F_raw.shape, dtype=np.int32), 0.0, 0.0
    q50, q85 = np.quantile(ref_vals, [0.50, 0.85])
    grp = np.zeros(F_raw.shape, dtype=np.int32)
    grp[gmag > q50] = 1
    grp[gmag > q85] = 2
    return grp, float(q50), float(q85)


def run_sequence(frames, kind, method, profile, budget, cfg: Optional[PVSConfig] = None, seed=0,
                 lam_offline=None, uniform_grid_mask=None, measures=None, keep_s=False,
                 measure_pxs=None, uniform_family="balanced"):
    """Scan a time-lapse frame by frame. frames: list of (H, W) float64 truth arrays.

    method: 'pvs' | 'pvs_noaudit' | 'pvs_spatial' | 'uniform' | 'uniform_rotating_fused' |
            'slads_erd' | 'gp_kriging' | 'mode2_upper'.
    lam_offline: λ for methods without an in-pass audit (or frame-0 fallback if 0 audit pixels fit).
    measures: optional per-frame Tier B measure callables (raster).
    measure_pxs: optional per-frame Tier B pixel measure callables (hopping).
    Yields FrameOut per frame.
    """
    H, W = frames[0].shape
    allow_revisits = False
    if method in ("uniform", "gp_kriging"):
        # static uniform scan (a standard undersampled scan): no refresh rule, same lines every frame
        import dataclasses
        profile = dataclasses.replace(profile, age_max=10 ** 9)
        pol = RasterUniform(profile, H, budget) if kind == "raster" else HoppingGrid(uniform_grid_mask)
    elif method == "uniform_rotating_fused":
        pol = (RasterUniformRotating(profile, H, budget) if kind == "raster"
               else HoppingGridRotating(H, W, profile, budget, uniform_family))
    elif method == "slads_erd":
        pol = RasterSLADS(seed=seed) if kind == "raster" else HoppingSLADS(seed=seed)
    elif method == "mode2_upper":
        import dataclasses
        if kind != "hopping":
            raise ValueError("mode2_upper is hopping-only")
        profile = dataclasses.replace(profile, age_max=10 ** 9)
        pol = HoppingMode2Upper(scout_step=4, seed=seed)
        allow_revisits = True
    else:
        c = PVSConfig(**{**cfg.__dict__})
        if method == "pvs_noaudit":
            c.audit, c.mode = False, "fused"
        elif method == "pvs_spatial":
            c.mode = "spatial"
        pol = RasterPVS(c, seed) if kind == "raster" else HoppingPVS(c, seed)
    ages = np.zeros(H, int)
    rho_state = 1.5
    win_frames = 8 if kind == "raster" else 3
    audit_pool = []
    audit_grp_pools = [[], [], []]
    prev_audit_mse = None
    for t, truth in enumerate(frames):
        if kind == "raster":
            rec = hg.simulate_raster(truth, pol, profile, ages, budget,
                                     measure=None if measures is None else measures[t])
        else:
            rec = hg.simulate_hopping(truth, pol, profile, ages, budget,
                                      measure_px=None if measure_pxs is None else measure_pxs[t],
                                      allow_revisits=allow_revisits)
        ages = rec.ages_after
        t0 = time.perf_counter()
        prior = getattr(pol, "prior", None)
        if method == "gp_kriging":
            usable = ~rec.mask
            rho, rho_ok = estimate_rho(rec.values, usable, default=rho_state)
            if rho_ok:
                rho_state = rho
            F, s = gp_kriging_fill(rec.values, usable, rho)
            mode = "gp_kriging"
            fo = {"rho": rho, "sigma_n": hg.fast_axis_noise(np.where(usable, rec.values, np.nan))}
            F_raw = F
        else:
            want = ("spatial",) if (method in ("uniform", "pvs_spatial", "slads_erd", "mode2_upper") or prior is None) else ("spatial", "fused")
            tau = cfg.tau if cfg is not None else 2.0
            fo = fill_frame(rec, prior, rho_state, want, tau)
            if fo["rho_estimated"]:
                rho_state = fo["rho"]
            if method in ("uniform", "slads_erd", "mode2_upper"):
                mode = "spatial"
            elif method == "pvs_spatial" or prior is None:
                mode = "spatial"
            elif method in ("pvs_noaudit", "uniform_rotating_fused"):
                mode = "fused"
            else:
                mode = "spatial" if (t < 2 or prev_audit_mse is None) else min(prev_audit_mse, key=prev_audit_mse.get)
                if mode not in fo:
                    mode = "spatial"
            F = fo[mode]["F"]
            F_raw = fo[mode]["raw"]
            # Finding 4: identical fo[mode]["s"] scale across uniform, slads_erd, mode2_upper, and PVS
            s = fo[mode]["s"]

        missing = rec.mask
        aud = rec.audit
        # 3-group reconstruction-gradient stratification (strictly without ground truth; Audit F-2)
        grp_map, _, _ = _grad_tercile_groups(F_raw, missing | aud)
        if aud.any() and method != "gp_kriging":
            Fa = {m: _fill_at(fo, m, rec) for m in ("spatial", "fused") if m in fo}
            prev_audit_mse = {m: float(np.mean((Fa[m][aud] - rec.values[aud]) ** 2)) for m in Fa}
            ratios_aud = np.abs(Fa[mode][aud] - rec.values[aud]) / np.maximum(fo[mode]["s"][aud], 1e-12)
            aud_grps = grp_map[aud]
            audit_pool.append(ratios_aud)
            audit_pool = audit_pool[-win_frames:]
            for g in (0, 1, 2):
                audit_grp_pools[g].append(ratios_aud[aud_grps == g])
                audit_grp_pools[g] = audit_grp_pools[g][-win_frames:]

        lam_groups = None
        if method in ("uniform", "pvs_noaudit", "uniform_rotating_fused", "slads_erd", "gp_kriging", "mode2_upper"):
            if lam_offline is None:
                if not keep_s:
                    raise RuntimeError(f"Method {method!r} requires finite lam_offline (no silent fallback)")
                lam = float("nan")
                lam_map = None
            elif isinstance(lam_offline, (tuple, list)):
                if len(lam_offline) != 3:
                    raise RuntimeError(f"Expected 3-stratum lam_offline for {method!r}, got len={len(lam_offline)}")
                lam_groups = [float(v) for v in lam_offline]
                if not all(math.isfinite(v) and v > 0.0 for v in lam_groups):
                    raise RuntimeError(f"Invalid 3-stratum lam_offline={lam_groups} for {method!r}")
                lam_map = np.empty((H, W), dtype=np.float64)
                for g in (0, 1, 2):
                    lam_map[grp_map == g] = lam_groups[g]
                lam = float(np.mean(lam_groups))
            else:
                lam = float(lam_offline)
                if not math.isfinite(lam) or lam <= 0.0:
                    raise RuntimeError(f"Invalid lam_offline={lam} for {method!r}")
                lam_map = np.full((H, W), lam, dtype=np.float64)
        else:
            pm_list = [x for x in audit_pool if x.size > 0]
            pool = np.concatenate(pm_list) if pm_list else np.array([])
            if pool.size == 0:
                if lam_offline is not None:
                    lam = float(lam_offline)
                    if not math.isfinite(lam) or lam <= 0.0:
                        raise RuntimeError(f"Invalid lam_offline={lam} for PVS frame {t}")
                    lam_map = np.full((H, W), lam, dtype=np.float64)
                elif keep_s:
                    lam = float("nan")
                    lam_map = None
                else:
                    raise RuntimeError("PVS frame without audit pixels in the pool")
            else:
                lam = _split_conformal_quantile(pool, alpha=0.10)
                lam_map = np.full((H, W), lam, dtype=np.float64)
                lam_groups = []
                min_g_n = 50 if kind == "raster" else 20
                for g in (0, 1, 2):
                    pg_list = [x for x in audit_grp_pools[g] if x.size > 0]
                    pg = np.concatenate(pg_list) if pg_list else np.array([])
                    lg = _split_conformal_quantile(pg, alpha=0.10) if pg.size >= min_g_n else lam
                    lam_groups.append(lg)
                    lam_map[grp_map == g] = lg
        recon = np.where(missing, F, rec.values)
        if lam_map is None:
            unc = np.zeros((H, W), dtype=np.float64)
        else:
            unc = np.where(missing, lam_map * s / Z90, 0.0)
        fill_s = time.perf_counter() - t0
        diag = {"fill_s": fill_s, "rho": fo["rho"], "sigma_n": fo["sigma_n"], "mode": mode,
                "n_audit_px": int(aud.sum()), "surprises": list(getattr(pol, "surprises", [])),
                "lam_groups": lam_groups,
                **{k: v for k, v in pol.log.items()}}
        if "fused" in fo:
            diag["gate_share"] = fo["fused"]["gate_share"]
            diag["gain"] = fo["fused"]["gain"]
        if keep_s:
            diag["s"] = s
            diag["grp_map"] = grp_map
        pol.end_frame(recon)
        yield FrameOut(rec, recon, unc, mode, lam, diag)


def _fill_at(fo, mode, rec):
    """The fill of `mode` before measured values are copied in (audit pixels were withheld)."""
    return fo[mode]["raw"]
