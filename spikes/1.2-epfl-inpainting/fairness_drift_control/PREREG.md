# Pre-Registration: Equal-Footing Drift Control for Mode 1 vs Mode 2 (Challenge 1.2)

Status: **frozen before any new arm is run on the held-out frames.** This file and
`run_drift_control.py` are committed together in one commit; results are committed in a later
commit. The run is executed once. Whatever comes out is reported, including results that weaken
earlier claims.

## 1. Question

`predict_to_omit/RESULTS.md` §4 ("Inter-Pass Lateral Cell-Drift Crossover") claims that the
0-revisit Mode 1 Hybrid planner beats the 2-pass Mode 2 Scout-Zoom planner once rigid lateral drift
reaches 2 px (50% budget) or 4 px (25% budget). That comparison was not on equal footing:

1. Mode 2 kept its stale first-pass samples with **no registration** ("Naive Mode 2").
2. Mode 1 was treated as **drift-free during its own sweep**: it scanned the fully shifted frame
   (only its `prev_rec` prior was stale).

This experiment removes both asymmetries and asks: does Mode 1 still beat Mode 2 at the same total
drift when Mode 2 registers its passes and Mode 1 is drifted during its sweep?

## 2. Data, budgets, shifts (fixed)

- Data: the same 45 held-out live-cell SICM frames used in `predict_to_omit/eval_heldout_test.py`
  (`artifacts/replay_adaptive_pack.npz`, 3 sequences x frames t=1..15; t=0 only seeds the
  `prev_rec` chain and is not scored).
- Budgets: keep 50% and keep 25%, `N_hops = round(keep_frac * H * W)`.
- Total rigid lateral shift `dx` in {1, 2, 4, 8} px (horizontal, positive). `dx = 0` rows are run
  as drift-free reference rows only.
- Shift operator (unchanged from the published experiment):
  `gt_sh = scipy.ndimage.shift(gt, (0, dx), order=1, mode="nearest")`.
- Frozen constants: `mode1_params` from `predict_to_omit/artifacts/val_killtest_summary.json`.
  Planners and solver are imported read-only from `predict_to_omit/planners_2d.py` and
  `predict_to_omit/solvers_2d.py`. No existing file is edited.
- Solver for every arm: `reconstruct_fast_physics_2d(..., gate_outliers=False)` (2D harmonic PDE).

## 3. Arms

| Arm | What is measured | Reconstruction input | Scored against |
|---|---|---|---|
| Naive Mode 2 (published) | Pass 1 (4x4 scout) on `gt`; Pass 2 (1x1 ROI zoom) on `gt_sh` | all samples at their measured pixel positions | `gt_sh` |
| **Registered Mode 2 (new, Arm A)** | identical to Naive Mode 2 | Pass-1 samples moved by one estimated integer shift (rules below) + Pass-2 samples | `gt_sh` |
| Static Mode 1 (published) | Mode 1 Hybrid sweep of `gt_sh`; stale unshifted `prev_rec` chain | its samples | `gt_sh` |
| **Intra-Sweep-Drifted Mode 1 (new, Arm B)** | Mode 1 Hybrid sweep of a sheared frame: row `y` is taken from `shift(gt, (0, dx*y/(H-1)))`; same stale `prev_rec` chain | its samples | `gt_sh` (primary); sheared frame (secondary, diagnostic only) |
| `uniform_2d_grid` (baseline) | 50% checkerboard / 25% 2x2 grid on `gt`, **not drifted** | its samples | `gt` |
| 1D `single_sweep_hybrid` (baseline) | per-frame values copied from the committed `heldout_frames_keep{50,25}.csv`, **not drifted** (PConv-V2 = published headline baseline; FP = same harmonic solver) | — | `gt` |

The two baselines are not drifted because the task protocol does not drift them. They are labelled
"drift-free" in every table. This favours the baselines, not Mode 1 or Mode 2.

### Arm A — registration rules (fixed)

1. Reference image `A`: separable bilinear interpolation (`np.interp` along x, then y) of the
   Pass-1 samples only (values read from the observed array at Pass-1 grid nodes).
2. Moving image `B`: Pass-2 samples only, zero elsewhere, with `moving_mask` = Pass-2 pixels.
3. Estimator: `skimage.registration.phase_cross_correlation(A, B, reference_mask=all True,
   moving_mask=Pass-2 pixels)` with all defaults (`overlap_ratio=0.3`). With masks, scikit-image
   computes the Fourier-domain masked normalized cross-correlation (Padfield 2012), integer-pixel.
   This masked form is used because the whitened (unmasked) phase-correlation form cannot restrict
   itself to observed pixels. **No search window and no direction prior**: the full 2-D signed
   argmax is used. No ground truth and no knowledge of `dx` enters the estimator.
4. The returned shift is the shift that registers `B` onto `A`; Pass-1 samples are moved by its
   negative `(dy_est, dx_est)` into the Pass-2 frame. (Sign verified on a synthetic surface only.)
5. A moved Pass-1 sample that leaves the frame is dropped. A moved Pass-1 sample that lands on a
   Pass-2 pixel is dropped (the later Pass-2 value is kept). Hops spent stay `N_hops`; the number
   of samples used by the solver may fall below `N_hops` and is recorded per frame.
6. The estimated shift is recorded per frame and reported as a diagnostic (exact-hit count).

### Arm B — shear rules (fixed)

- Row `y` of the sheared frame = row `y` of `shift(gt, (0, dx * y / (H - 1)), order=1, mode="nearest")`.
  Row 0 is unshifted; row `H-1` equals row `H-1` of `gt_sh`. Rows stand for scan time (fixed; the
  per-hop timing of the adaptive sweep is not modelled).
- Primary score is against `gt_sh` (the state at the end of the sweep, the same target as both
  Mode 2 arms). The secondary score against the sheared frame itself is reported as a diagnostic
  only; it is not used for any comparison because it would score Mode 1 against the image it
  sampled.

## 4. Reported numbers (fixed)

For every arm, budget and `dx` (45 frames each):

1. Mean whole-image PSNR.
2. Median whole-image PSNR.
3. Pooled-MSE PSNR = `10 * log10(65535^2 / mean MSE)` (project convention, `replay_predict_to_omit.py`).
4. Mean MSE.

Per-frame win counts out of 45 (strictly higher PSNR; ties reported separately), per budget and `dx`:

| ID | Pair |
|---|---|
| W1 (headline) | Registered Mode 2 vs Intra-Sweep-Drifted Mode 1 |
| W2 | Naive Mode 2 vs Static Mode 1 (the published comparison) |
| W3 | Registered Mode 2 vs Naive Mode 2 |
| W4 | Intra-Sweep-Drifted Mode 1 vs Static Mode 1 |
| W5 | Registered Mode 2 vs `uniform_2d_grid` (drift-free) |
| W6 | Registered Mode 2 vs 1D Hybrid PConv-V2 (drift-free) |
| W7 | Intra-Sweep-Drifted Mode 1 vs `uniform_2d_grid` (drift-free) |
| W8 | Intra-Sweep-Drifted Mode 1 vs 1D Hybrid PConv-V2 (drift-free) |

## 5. Reading rule (fixed)

At a given budget and `dx`, the published claim "Mode 1 beats Mode 2 under drift" **survives the
equal-footing control** only if Intra-Sweep-Drifted Mode 1 is higher than Registered Mode 2 on all
three PSNR aggregations (mean, median, pooled-MSE) **and** wins more than 22 of 45 frames (W1).
If Registered Mode 2 is higher on all three and wins more than 22 frames, the claim is
**reversed**. Anything else is reported as **mixed**.

## 6. Reproduction gate (run before the new arms)

`run_drift_control.py --gate-only` recomputes the already-published arms and must match the
committed per-frame values to 1e-6 dB (absolute) before the full run is started:
Static Mode 1 and Naive Mode 2 at `dx` in {0, 2, 4, 8} (`heldout_drift_keep{50,25}.csv`,
`heldout_frames_keep{50,25}.csv`), and `uniform_2d_grid` at both budgets. The full run repeats this
check on every frame and writes no artifact on any mismatch. `dx = 1` was never published and has no gate.

## 7. Known limits (stated before the run)

- Drift is simulated: rigid, horizontal, integer total shift, linear interpolation. Integer rigid
  drift is the easiest case for integer registration; real drift (sub-pixel, vertical, non-rigid,
  z-drift) is not tested.
- Arm B uses row index as time; Arm A uses a single step between passes. Neither models
  continuous drift during Pass 2.
- The two baselines are drift-free (see §3).
- No confidence intervals are computed; per-frame win counts are the paired statistic.
