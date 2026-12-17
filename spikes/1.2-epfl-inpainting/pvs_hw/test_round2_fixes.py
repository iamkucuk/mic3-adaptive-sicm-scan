#!/usr/bin/env python3
"""Regression tests for Round-2 audit code fixes (B9, B10, B2).

Fails on base commit 8e70781 and passes after Round-2 fixes:
  1. test_hopping_budget_overflow_raises: simulate_hopping must raise ScanViolation
     when time_total > time_budget + 1e-9 (Gemini #6 / B10).
  2. test_pconv_unclipped_flag: pconv_reconstruct_2d(..., clip_to_obs=False) must NOT
     silently clip predictions to [obs_lo, obs_hi] (Claude F9 / Gemini #3 / B9).
  3. test_baseline_3stratum_lam_offline: pvs.run_sequence accepts a 3-stratum tuple
     (lam_0, lam_1, lam_2) for scan baselines and applies per-stratum conformal scaling
     identically to PVS's 3 gradient strata (Claude F4 / Gemini #4 / B2).
"""
from __future__ import annotations

import inspect
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SPIKE = HERE.parent
for p in (str(HERE), str(SPIKE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import hw_generator as hg
import pvs


def test_hopping_budget_overflow_raises() -> None:
    truth = np.zeros((10, 10), dtype=np.float64)
    prof_h = hg.InstrumentProfile("hopping", dy_max=4, dx_max=4, age_max=4)

    class _DenseHop:
        def begin_frame(self, *a):
            pass

        def next_point(self, y, x, z):
            if x < 9:
                return (y, x + 1, "fill", None)
            if y < 9:
                return (y + 1, 0, "fill", None)
            return None

        def end_frame(self, *a):
            pass

    try:
        rec = hg.simulate_hopping(truth, _DenseHop(), prof_h, np.zeros(10, int), time_budget=10.0)
    except hg.ScanViolation as exc:
        assert "exceeded budget" in str(exc), f"Unexpected ScanViolation message: {exc}"
        return
    raise AssertionError(
        f"simulate_hopping failed to raise ScanViolation on overflow "
        f"(time_total={rec.time_total:.4f} > budget={rec.time_budget:.4f})"
    )


def test_pconv_unclipped_flag() -> None:
    import torch
    import pconv_model as pm

    sig = inspect.signature(pm.pconv_reconstruct_2d)
    assert "clip_to_obs" in sig.parameters, "pconv_reconstruct_2d missing clip_to_obs parameter"

    class _OvershootModel(torch.nn.Module):
        def forward(self, x, m, p):
            # Predict normalized 1.5 everywhere (> 1.0 => exceeds obs_hi)
            mu = torch.full_like(x, 1.5)
            sc = torch.full_like(x, 0.1)
            return mu, sc

    ch = np.full((16, 16), 100.0, dtype=np.float64)
    ch[0, 0] = 200.0  # obs_lo=100, obs_hi=200, obs_range=100 -> mu=1.5 gives 250.0
    mask = np.zeros((16, 16), dtype=bool)
    mask[8, 8] = True
    ch_dmg = np.where(mask, 0.0, ch)
    rts_dummy = (np.full((16, 16), 150.0), np.full((16, 16), 5.0))

    rec_unclipped, _ = pm.pconv_reconstruct_2d(
        _OvershootModel(), ch_dmg, mask, device="cpu", tta=False,
        rts_out=rts_dummy, clip_to_obs=False,
    )
    assert rec_unclipped[8, 8] > 240.0, f"Expected unclipped ~250.0, got {rec_unclipped[8, 8]}"

    rec_clipped, _ = pm.pconv_reconstruct_2d(
        _OvershootModel(), ch_dmg, mask, device="cpu", tta=False,
        rts_out=rts_dummy, clip_to_obs=True,
    )
    assert abs(rec_clipped[8, 8] - 200.0) < 1e-9, f"Expected clipped 200.0, got {rec_clipped[8, 8]}"


def test_baseline_3stratum_lam_offline() -> None:
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:40, 0:40].astype(float)
    f0 = 1000.0 + 5000.0 * np.exp(-((yy - 20) ** 2 + (xx - 20) ** 2) / (2 * 6.0 ** 2))
    f1 = f0 + 50.0 * rng.standard_normal((40, 40))
    prof = hg.InstrumentProfile("raster", dy_max=4, dx_max=1, age_max=4, time=hg.TimeModel(0.01, 0.05, 0.02))
    T = 0.50 * hg.dense_time(prof, f0.shape)

    outs_scalar = list(pvs.run_sequence([f0, f1], "raster", "uniform", prof, T, lam_offline=1.0))
    outs_3grp = list(pvs.run_sequence([f0, f1], "raster", "uniform", prof, T, lam_offline=(1.0, 2.0, 4.0)))
    # Ratios of unc should take distinct values {1.0, 2.0, 4.0} across the 3 gradient strata
    m = outs_3grp[0].record.mask
    ratios = np.round(outs_3grp[0].unc[m] / np.maximum(outs_scalar[0].unc[m], 1e-12), 6)
    uniq = set(np.unique(ratios).tolist())
    assert uniq == {1.0, 2.0, 4.0}, f"Expected 3-stratum scale ratios {{1.0, 2.0, 4.0}}, got {uniq}"
    assert outs_3grp[0].diag["lam_groups"] == [1.0, 2.0, 4.0]


def main() -> int:
    tests = [
        test_hopping_budget_overflow_raises,
        test_pconv_unclipped_flag,
        test_baseline_3stratum_lam_offline,
    ]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"PASS: {fn.__name__}")
        except Exception as exc:
            print(f"FAIL: {fn.__name__}: {type(exc).__name__}: {exc}")
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
