# Equal-Footing Drift Control: Registered Mode 2 vs Intra-Sweep-Drifted Mode 1 (Challenge 1.2)

> Supporting drift-control sub-report on branch `pvs-hw-102-ayar-rows`.
> **Open limits:** All numbers below are **development** (3rd local look on the same 45 frames across 3 sequences per `BLIND_LOOKS.md` §4.2; 0 blind server looks). Fixed-pixel whole-image PSNR appendix (separate from the equal-hardware-time missing-pixel `pvs_hw/` headline); rigid registration incurs false 1 px shifts at 0 px drift in 22–23/45 frames (`-8.71 dB` at 50%, `-3.35 dB` at 25%); retrospective masks on uncalibrated Zenodo `24306933` counts.

- **Protocol:** [`PREREG.md`](PREREG.md), committed together with the harness `run_drift_control.py` **before** the new arms touched any development evaluation frame (the replay checks PREREG.md against a pinned SHA-256). Executed once; nothing was tuned after the run.
- **Data:** the same 45 development live-cell SICM frames as `predict_to_omit/RESULTS.md` §4 (3 sequences × frames t=1..15), budgets keep 50% and keep 25%, total rigid lateral shift dx ∈ {1, 2, 4, 8} px (dx = 0 run as a reference row).
- **Reproduction gate:** before the new arms, the harness recomputed the already-published per-frame values (Static Mode 1 and Naive Mode 2 at dx 0/2/4/8, `uniform_2d_grid`): **810 distinct published values in 1,170 comparisons (`uniform_2d_grid` is rechecked at every shift), maximum difference 0.0 dB** (bit-identical).
- **Replay:** `env -i /usr/bin/python3 spikes/1.2-epfl-inpainting/fairness_drift_control/replay_fairness_drift.py` → exit 0 (pure stdlib, no numpy). It re-derives every number in this file from the committed per-frame CSVs; the post-hoc win counts are printed, not hash-checked.
- **Who chose the scoring reference:** the protocol did not specify what Arm B is scored against. We chose the end-of-acquisition frame `gt_sh` and froze it in PREREG.md before the run.

## Read this first: three limits on the result

1. **The scoring reference now favours Mode 2.** Both Mode 2 arms and Arm B are scored against the frame at the end of acquisition (`gt_sh`, shifted by the full dx). The protocol drifts Mode 1 linearly during its whole sweep, but gives Mode 2 one step between passes and treats Pass 2 (87.5% of the hops at 50%, 75% at 25%) as drift-free. So Arm B pays for scan shear (on average dx/2 per row) that Mode 2's Pass 2 is never charged for. Scored against the sheared frame it actually sampled (diagnostic row), Arm B reaches 53.65–54.06 dB mean at 50% and 45.32–45.58 dB at 25%, about the same as with no drift. Most of Arm B's loss is therefore the mismatch between a sheared scan and an end-of-scan snapshot, not worse sampling.
2. **The two baselines were not drifted** (the protocol does not drift them). Win counts W7 and W8 (Arm B vs `uniform_2d_grid` / 1D Hybrid) compare a drifted scan against drift-free scans and are not equal footing. Any one-pass raster scan scored against `gt_sh` would also lose the shear.
3. **Registration is imperfect and was not tuned.** The estimator found the exact shift in 32–36 of 45 frames for dx ≥ 1. At dx = 0 it reported a false shift of 1 px (in x, y or both) in 22 of 45 frames at 50% and 23 of 45 at 25%, which cut Mode 2's mean PSNR by 8.71 dB at 50% (64.15 → 55.45, exact −8.705 dB) and 3.35 dB at 25% (52.93 → 49.59, exact −3.346 dB). Failures are concentrated by sequence: `seq_gwy_0xx_2` missed 7–8 of 15 frames at every shift; `seq_2020_06_04` got a false (0, −1) estimate in 13 of 15 frames at dx = 0 only. The simulated drift is rigid, horizontal and an integer number of pixels, which is the easiest case for integer registration.

## Result that does not depend on the Arm B scoring reference

Registered Mode 2 vs the published Static Mode 1 arm (Mode 1 not drifted during its sweep, both scored against `gt_sh`). Aggregates are from the tables below; win counts are **post hoc** (not pre-registered) and printed by the replay script.

| Budget | dx | Registered M2 − Static M1: mean / median / pooled (dB) | Wins Reg. M2 / Static M1 (of 45, post hoc) |
|---|---:|---|---:|
| 50% | 1 | −1.66 / −0.41 / +0.69 | 12 / 33 |
| 50% | 2 | −1.54 / +1.55 / +0.86 | 15 / 30 |
| 50% | 4 | +3.25 / +4.72 / +2.69 | 28 / 17 |
| 50% | 8 | +2.42 / +3.26 / +0.89 | 25 / 20 |
| 25% | 1 | +3.64 / +5.98 / +2.99 | 42 / 3 |
| 25% | 2 | +3.67 / +5.53 / +2.82 | 43 / 2 |
| 25% | 4 | +4.86 / +6.00 / +2.71 | 40 / 5 |
| 25% | 8 | +2.38 / +4.47 / +0.94 | 30 / 15 |

- At 25%, registration alone puts Mode 2 ahead of drift-free-sweep Mode 1 on all three aggregations at every dx ≥ 1 (30–43 of 45 frame wins).
- At 50%, Mode 2 is ahead on all three at dx 4 and 8, but with smaller frame majorities (28 and 25 of 45). At dx 1 and 2 the result is mixed: Static Mode 1 has the higher mean PSNR and wins 30–33 of 45 frames, while Registered Mode 2 has the higher pooled-MSE PSNR.

## Headline (pre-registered reading rule, PREREG.md §5)

The published claim "Mode 1 (0 revisits) beats Mode 2 once lateral drift reaches 2 px (50%) / 4 px (25%)" **does not survive this control. The reading is "reversed" in all 8 cells** (2 budgets × dx 1, 2, 4, 8): Registered Mode 2 is higher than Intra-Sweep-Drifted Mode 1 on mean, median and pooled-MSE PSNR, and wins 45 of 45 frames in every cell (W1).

| Budget | dx | Registered Mode 2 mean / median / pooled (dB) | Intra-sweep-drifted Mode 1 mean / median / pooled (dB) | W1 wins (Reg. M2 / Drifted M1) |
|---|---:|---|---|---:|
| 50% | 1 | 50.35 / 51.65 / 49.10 | 42.36 / 43.34 / 41.62 | 45 / 0 |
| 50% | 2 | 50.25 / 51.52 / 49.06 | 38.11 / 38.58 / 37.70 | 45 / 0 |
| 50% | 4 | 54.17 / 53.86 / 50.19 | 34.35 / 34.04 / 33.97 | 45 / 0 |
| 50% | 8 | 51.67 / 52.15 / 47.31 | 30.59 / 30.02 / 30.17 | 45 / 0 |
| 25% | 1 | 47.92 / 50.18 / 45.66 | 40.82 / 41.59 / 40.00 | 45 / 0 |
| 25% | 2 | 47.67 / 49.81 / 45.43 | 37.66 / 38.07 / 37.20 | 45 / 0 |
| 25% | 4 | 48.31 / 50.00 / 44.96 | 34.29 / 34.05 / 33.90 | 45 / 0 |
| 25% | 8 | 44.80 / 47.40 / 42.51 | 30.63 / 30.11 / 30.21 | 45 / 0 |

**Sensitivity to the scoring reference.** The 45/45 result depends on scoring Arm B against `gt_sh`. If Arm B is instead scored against the sheared frame it sampled (diagnostic row; this mixes references, because Registered Mode 2 is still scored against `gt_sh`), the picture splits by budget:

| Budget | dx | Arm B vs its sheared frame − Registered M2: mean / median / pooled (dB) | Wins Arm B / Reg. M2 (post hoc) |
|---|---:|---|---:|
| 50% | 1 | +3.72 / +4.19 / +0.48 | 37 / 8 |
| 50% | 2 | +3.65 / +4.23 / +0.41 | 38 / 7 |
| 50% | 4 | −0.40 / +1.80 / −0.73 | 26 / 19 |
| 50% | 8 | +1.98 / +2.35 / +2.13 | 35 / 10 |
| 25% | 1 | −2.34 / −4.43 / −2.10 | 6 / 39 |
| 25% | 2 | −2.20 / −4.02 / −1.92 | 11 / 34 |
| 25% | 4 | −2.92 / −4.52 / −1.46 | 12 / 33 |
| 25% | 8 | +0.52 / −1.95 / +0.93 | 30 / 15 |

So the reversal shows that the published crossover depended on the asymmetric drift model. It does not show that Mode 2 is better under real continuous drift: that would need Pass 2 drifted during its own acquisition too, which this protocol does not do.

The dx = 0 column in the tables below is a drift-free reference row, not one of the 8 pre-registered cells; the summary JSON and replay also print a reading for it, which has no meaning under PREREG.md §5.

## Other observations (read from the tables; not pre-registered comparisons)

- **New dx = 1 point for the published comparison (W2, Naive Mode 2 vs Static Mode 1):** at 50% Static Mode 1 already wins 35 of 45 frames at 1 px, so the published 50% crossover lies below 1 px. At 25% Naive Mode 2 wins 42 of 45 frames at 1 px, and the two are at parity at 2 px (22 vs 23 frames), as published.
- **Registration cost when it is right:** a correctly moved Pass-1 sample that lands on a Pass-2 pixel is dropped (PREREG.md rule 5). In frames with the exact shift, this drops on average 1,474 (dx 1) and 1,891 (dx 2) of the 3,750–4,096 Pass-1 samples at 50%, but only 63 (dx 4) and 126 (dx 8), because at dx 4 and 8 most moved samples land on other Pass-1 grid positions. This is consistent with Registered Mode 2 scoring higher at dx 4 than at dx 1–2; the link was not tested separately.

## Arms (details in PREREG.md §3)

| Arm | Measurement | Reconstruction input | Scored against |
|---|---|---|---|
| Naive Mode 2 (published) | 4×4 scout on `gt`, 1×1 ROI zoom on `gt_sh` | samples at measured positions | `gt_sh` |
| Registered Mode 2 (Arm A, new) | same as Naive Mode 2 | Pass-1 samples moved by one integer 2-D shift estimated from observed pixels only | `gt_sh` |
| Static Mode 1 (published) | Mode 1 Hybrid sweep of `gt_sh`, stale `prev_rec` | its samples | `gt_sh` |
| Intra-sweep-drifted Mode 1 (Arm B, new) | Mode 1 Hybrid sweep where row y is shifted by dx·y/(H−1); same stale `prev_rec` | its samples | `gt_sh` (diagnostic: its sheared frame) |
| `uniform_2d_grid`, 1D Hybrid (PConv-V2 and FP) | drift-free, unchanged from `predict_to_omit` | — | `gt` |

All Mode 1 / Mode 2 arms and `uniform_2d_grid` use the same frozen harmonic solver (`reconstruct_fast_physics_2d`, `gate_outliers=False`); the 1D Hybrid values are copied from the committed `predict_to_omit/artifacts/heldout_frames_keep{50,25}.csv`. Pass-1 / Pass-2 registration uses `skimage.registration.phase_cross_correlation` with masks (scikit-image 0.26; Fourier-domain masked normalized cross-correlation), reference = bilinear interpolation of Pass-1 samples, moving = Pass-2 samples only, no search window and no direction prior.

## Full results

PSNR is whole-image PSNR with the official formula (range = max − min of the reference frame). Pooled-MSE PSNR = 10·log10(65535² / mean MSE), the project convention. Mean MSE is in 16-bit height counts squared.

### Keep 50% — 45 development frames per cell

| Shift dx (px) | 0 (reference) | 1 | 2 | 4 | 8 |
|---|---:|---:|---:|---:|---:|
| **Pre-registered reading** | — | reversed | reversed | reversed | reversed |
| Registration exact hits (of 45) | 23 | 35 | 36 | 35 | 35 |

**Mean PSNR (dB)**

| Arm | dx 0 | dx 1 | dx 2 | dx 4 | dx 8 |
|---|---:|---:|---:|---:|---:|
| Naive Mode 2 (no registration) | 64.15 | 48.99 | 45.71 | 41.19 | 37.11 |
| **Registered Mode 2 (Arm A)** | 55.45 | 50.35 | 50.25 | 54.17 | 51.67 |
| Static Mode 1 (drift-free sweep) | 53.10 | 52.01 | 51.79 | 50.92 | 49.25 |
| **Intra-sweep-drifted Mode 1 (Arm B)** | 53.10 | 42.36 | 38.11 | 34.35 | 30.59 |
| *Arm B vs its own sheared frame (diagnostic)* | 53.10 | 54.06 | 53.90 | 53.78 | 53.65 |
| `uniform_2d_grid` (not drifted) | 43.57 | 43.57 | 43.57 | 43.57 | 43.57 |
| 1D Hybrid PConv-V2 (not drifted) | 44.59 | 44.59 | 44.59 | 44.59 | 44.59 |
| 1D Hybrid FP (not drifted) | 44.24 | 44.24 | 44.24 | 44.24 | 44.24 |

**Median PSNR (dB)**

| Arm | dx 0 | dx 1 | dx 2 | dx 4 | dx 8 |
|---|---:|---:|---:|---:|---:|
| Naive Mode 2 (no registration) | 68.90 | 49.23 | 44.88 | 40.54 | 36.45 |
| **Registered Mode 2 (Arm A)** | 48.33 | 51.65 | 51.52 | 53.86 | 52.15 |
| Static Mode 1 (drift-free sweep) | 55.45 | 52.05 | 49.98 | 49.14 | 48.88 |
| **Intra-sweep-drifted Mode 1 (Arm B)** | 55.45 | 43.34 | 38.58 | 34.04 | 30.02 |
| *Arm B vs its own sheared frame (diagnostic)* | 55.45 | 55.84 | 55.75 | 55.66 | 54.49 |
| `uniform_2d_grid` (not drifted) | 44.01 | 44.01 | 44.01 | 44.01 | 44.01 |
| 1D Hybrid PConv-V2 (not drifted) | 46.06 | 46.06 | 46.06 | 46.06 | 46.06 |
| 1D Hybrid FP (not drifted) | 45.56 | 45.56 | 45.56 | 45.56 | 45.56 |

**Pooled-MSE PSNR (dB)**

| Arm | dx 0 | dx 1 | dx 2 | dx 4 | dx 8 |
|---|---:|---:|---:|---:|---:|
| Naive Mode 2 (no registration) | 54.89 | 47.70 | 44.71 | 40.63 | 36.43 |
| **Registered Mode 2 (Arm A)** | 49.41 | 49.10 | 49.06 | 50.19 | 47.31 |
| Static Mode 1 (drift-free sweep) | 48.97 | 48.41 | 48.20 | 47.51 | 46.43 |
| **Intra-sweep-drifted Mode 1 (Arm B)** | 48.97 | 41.62 | 37.70 | 33.97 | 30.17 |
| *Arm B vs its own sheared frame (diagnostic)* | 48.97 | 49.57 | 49.47 | 49.46 | 49.44 |
| `uniform_2d_grid` (not drifted) | 42.92 | 42.92 | 42.92 | 42.92 | 42.92 |
| 1D Hybrid PConv-V2 (not drifted) | 42.80 | 42.80 | 42.80 | 42.80 | 42.80 |
| 1D Hybrid FP (not drifted) | 42.48 | 42.48 | 42.48 | 42.48 | 42.48 |

**Mean MSE (16-bit counts²)**

| Arm | dx 0 | dx 1 | dx 2 | dx 4 | dx 8 |
|---|---:|---:|---:|---:|---:|
| Naive Mode 2 (no registration) | 13,944 | 72,869 | 145,115 | 371,881 | 977,558 |
| **Registered Mode 2 (Arm A)** | 49,246 | 52,876 | 53,377 | 41,101 | 79,710 |
| Static Mode 1 (drift-free sweep) | 54,454 | 61,999 | 65,037 | 76,284 | 97,821 |
| **Intra-sweep-drifted Mode 1 (Arm B)** | 54,454 | 295,970 | 729,026 | 1,723,361 | 4,132,869 |
| *Arm B vs its own sheared frame (diagnostic)* | 54,454 | 47,397 | 48,576 | 48,612 | 48,825 |
| `uniform_2d_grid` (not drifted) | 219,394 | 219,394 | 219,394 | 219,394 | 219,394 |
| 1D Hybrid PConv-V2 (not drifted) | 225,594 | 225,594 | 225,594 | 225,594 | 225,594 |
| 1D Hybrid FP (not drifted) | 242,428 | 242,428 | 242,428 | 242,428 | 242,428 |

**Per-frame wins out of 45 (first arm wins / second arm wins / ties)**

| ID | First arm vs second arm | dx 0 | dx 1 | dx 2 | dx 4 | dx 8 |
|---|---|---:|---:|---:|---:|---:|
| W1 | Registered Mode 2 (Arm A) vs Intra-sweep-drifted Mode 1 (Arm B) | 27 / 18 / 0 | 45 / 0 / 0 | 45 / 0 / 0 | 45 / 0 / 0 | 45 / 0 / 0 |
| W2 | Naive Mode 2 (no registration) vs Static Mode 1 (drift-free sweep) | 45 / 0 / 0 | 10 / 35 / 0 | 2 / 43 / 0 | 2 / 43 / 0 | 1 / 44 / 0 |
| W3 | Registered Mode 2 (Arm A) vs Naive Mode 2 (no registration) | 0 / 22 / 23 | 29 / 14 / 2 | 45 / 0 / 0 | 45 / 0 / 0 | 45 / 0 / 0 |
| W4 | Intra-sweep-drifted Mode 1 (Arm B) vs Static Mode 1 (drift-free sweep) | 0 / 0 / 45 | 0 / 45 / 0 | 0 / 45 / 0 | 0 / 45 / 0 | 0 / 45 / 0 |
| W5 | Registered Mode 2 (Arm A) vs `uniform_2d_grid` (not drifted) | 45 / 0 / 0 | 45 / 0 / 0 | 45 / 0 / 0 | 45 / 0 / 0 | 45 / 0 / 0 |
| W6 | Registered Mode 2 (Arm A) vs 1D Hybrid PConv-V2 (not drifted) | 34 / 11 / 0 | 45 / 0 / 0 | 45 / 0 / 0 | 44 / 1 / 0 | 44 / 1 / 0 |
| W7 | Intra-sweep-drifted Mode 1 (Arm B) vs `uniform_2d_grid` (not drifted) | 43 / 2 / 0 | 11 / 34 / 0 | 0 / 45 / 0 | 0 / 45 / 0 | 0 / 45 / 0 |
| W8 | Intra-sweep-drifted Mode 1 (Arm B) vs 1D Hybrid PConv-V2 (not drifted) | 43 / 2 / 0 | 7 / 38 / 0 | 0 / 45 / 0 | 0 / 45 / 0 | 0 / 45 / 0 |

### Keep 25% — 45 development frames per cell

| Shift dx (px) | 0 (reference) | 1 | 2 | 4 | 8 |
|---|---:|---:|---:|---:|---:|
| **Pre-registered reading** | — | reversed | reversed | reversed | reversed |
| Registration exact hits (of 45) | 22 | 34 | 35 | 32 | 34 |

**Mean PSNR (dB)**

| Arm | dx 0 | dx 1 | dx 2 | dx 4 | dx 8 |
|---|---:|---:|---:|---:|---:|
| Naive Mode 2 (no registration) | 52.93 | 46.98 | 44.17 | 39.83 | 35.39 |
| **Registered Mode 2 (Arm A)** | 49.59 | 47.92 | 47.67 | 48.31 | 44.80 |
| Static Mode 1 (drift-free sweep) | 44.80 | 44.28 | 44.00 | 43.45 | 42.41 |
| **Intra-sweep-drifted Mode 1 (Arm B)** | 44.80 | 40.82 | 37.66 | 34.29 | 30.63 |
| *Arm B vs its own sheared frame (diagnostic)* | 44.80 | 45.58 | 45.47 | 45.39 | 45.32 |
| `uniform_2d_grid` (not drifted) | 39.92 | 39.92 | 39.92 | 39.92 | 39.92 |
| 1D Hybrid PConv-V2 (not drifted) | 39.68 | 39.68 | 39.68 | 39.68 | 39.68 |
| 1D Hybrid FP (not drifted) | 39.12 | 39.12 | 39.12 | 39.12 | 39.12 |

**Median PSNR (dB)**

| Arm | dx 0 | dx 1 | dx 2 | dx 4 | dx 8 |
|---|---:|---:|---:|---:|---:|
| Naive Mode 2 (no registration) | 54.93 | 47.79 | 44.28 | 40.19 | 35.58 |
| **Registered Mode 2 (Arm A)** | 46.80 | 50.18 | 49.81 | 50.00 | 47.40 |
| Static Mode 1 (drift-free sweep) | 45.03 | 44.20 | 44.28 | 44.00 | 42.93 |
| **Intra-sweep-drifted Mode 1 (Arm B)** | 45.03 | 41.59 | 38.07 | 34.05 | 30.11 |
| *Arm B vs its own sheared frame (diagnostic)* | 45.03 | 45.75 | 45.79 | 45.49 | 45.45 |
| `uniform_2d_grid` (not drifted) | 40.29 | 40.29 | 40.29 | 40.29 | 40.29 |
| 1D Hybrid PConv-V2 (not drifted) | 40.36 | 40.36 | 40.36 | 40.36 | 40.36 |
| 1D Hybrid FP (not drifted) | 39.94 | 39.94 | 39.94 | 39.94 | 39.94 |

**Pooled-MSE PSNR (dB)**

| Arm | dx 0 | dx 1 | dx 2 | dx 4 | dx 8 |
|---|---:|---:|---:|---:|---:|
| Naive Mode 2 (no registration) | 48.04 | 45.02 | 42.61 | 38.71 | 34.06 |
| **Registered Mode 2 (Arm A)** | 45.70 | 45.66 | 45.43 | 44.96 | 42.51 |
| Static Mode 1 (drift-free sweep) | 42.90 | 42.66 | 42.61 | 42.25 | 41.57 |
| **Intra-sweep-drifted Mode 1 (Arm B)** | 42.90 | 40.00 | 37.20 | 33.90 | 30.21 |
| *Arm B vs its own sheared frame (diagnostic)* | 42.90 | 43.56 | 43.50 | 43.50 | 43.44 |
| `uniform_2d_grid` (not drifted) | 39.17 | 39.17 | 39.17 | 39.17 | 39.17 |
| 1D Hybrid PConv-V2 (not drifted) | 38.34 | 38.34 | 38.34 | 38.34 | 38.34 |
| 1D Hybrid FP (not drifted) | 37.98 | 37.98 | 37.98 | 37.98 | 37.98 |

**Mean MSE (16-bit counts²)**

| Arm | dx 0 | dx 1 | dx 2 | dx 4 | dx 8 |
|---|---:|---:|---:|---:|---:|
| Naive Mode 2 (no registration) | 67,485 | 135,039 | 235,486 | 578,563 | 1,684,530 |
| **Registered Mode 2 (Arm A)** | 115,525 | 116,742 | 123,041 | 137,065 | 241,042 |
| Static Mode 1 (drift-free sweep) | 220,430 | 232,546 | 235,266 | 255,968 | 299,019 |
| **Intra-sweep-drifted Mode 1 (Arm B)** | 220,430 | 429,404 | 819,141 | 1,749,680 | 4,090,094 |
| *Arm B vs its own sheared frame (diagnostic)* | 220,430 | 189,347 | 191,641 | 192,056 | 194,530 |
| `uniform_2d_grid` (not drifted) | 520,485 | 520,485 | 520,485 | 520,485 | 520,485 |
| 1D Hybrid PConv-V2 (not drifted) | 628,733 | 628,733 | 628,733 | 628,733 | 628,733 |
| 1D Hybrid FP (not drifted) | 684,448 | 684,448 | 684,448 | 684,448 | 684,448 |

**Per-frame wins out of 45 (first arm wins / second arm wins / ties)**

| ID | First arm vs second arm | dx 0 | dx 1 | dx 2 | dx 4 | dx 8 |
|---|---|---:|---:|---:|---:|---:|
| W1 | Registered Mode 2 (Arm A) vs Intra-sweep-drifted Mode 1 (Arm B) | 30 / 15 / 0 | 45 / 0 / 0 | 45 / 0 / 0 | 45 / 0 / 0 | 45 / 0 / 0 |
| W2 | Naive Mode 2 (no registration) vs Static Mode 1 (drift-free sweep) | 45 / 0 / 0 | 42 / 3 / 0 | 22 / 23 / 0 | 2 / 43 / 0 | 0 / 45 / 0 |
| W3 | Registered Mode 2 (Arm A) vs Naive Mode 2 (no registration) | 0 / 23 / 22 | 25 / 18 / 2 | 45 / 0 / 0 | 45 / 0 / 0 | 45 / 0 / 0 |
| W4 | Intra-sweep-drifted Mode 1 (Arm B) vs Static Mode 1 (drift-free sweep) | 0 / 0 / 45 | 0 / 45 / 0 | 0 / 45 / 0 | 0 / 45 / 0 | 0 / 45 / 0 |
| W5 | Registered Mode 2 (Arm A) vs `uniform_2d_grid` (not drifted) | 45 / 0 / 0 | 45 / 0 / 0 | 45 / 0 / 0 | 45 / 0 / 0 | 45 / 0 / 0 |
| W6 | Registered Mode 2 (Arm A) vs 1D Hybrid PConv-V2 (not drifted) | 45 / 0 / 0 | 45 / 0 / 0 | 45 / 0 / 0 | 45 / 0 / 0 | 45 / 0 / 0 |
| W7 | Intra-sweep-drifted Mode 1 (Arm B) vs `uniform_2d_grid` (not drifted) | 44 / 1 / 0 | 38 / 7 / 0 | 1 / 44 / 0 | 0 / 45 / 0 | 0 / 45 / 0 |
| W8 | Intra-sweep-drifted Mode 1 (Arm B) vs 1D Hybrid PConv-V2 (not drifted) | 45 / 0 / 0 | 36 / 9 / 0 | 6 / 39 / 0 | 0 / 45 / 0 | 0 / 45 / 0 |

## Files

| File | What it is |
|---|---|
| `PREREG.md` | Frozen protocol: arms, registration and shear rules, reported numbers, win pairs, reading rule, gate, known limits |
| `run_drift_control.py` | Harness (needs numpy, scipy, scikit-image, torch for the frozen imports). `--selftest` = synthetic check of registration sign; `--gate-only` = reproduction gate; default = the single full run |
| `replay_fairness_drift.py` | Pure-stdlib replay: SHA-256 checks (SHA256SUMS pinned by its own hash, PREREG.md and harness pinned, all inputs), per-frame structure, gate against published CSVs, recomputation of every aggregate, win count and reading; prints the post-hoc win counts |
| `artifacts/drift_control_frames_keep{50,25}.csv` | Per-frame rows: 45 frames × 5 shifts per budget, PSNR and MSE per arm, reference ranges, estimated shift and sample accounting |
| `artifacts/drift_control_summary.json` | All aggregates, win counts, registration hit counts and readings; input SHA-256 values; gate result |
| `artifacts/SHA256SUMS` | Hashes of the three artifact files above |

Tamper check (run on a temporary copy): editing one per-frame PSNR, editing it and re-hashing its SHA256SUMS line, flipping a reading in the summary JSON, editing `PREREG.md`, and editing a published input CSV each make the replay exit 1; the untouched copy exits 0.

Commands (from the repository root):

```sh
python3 spikes/1.2-epfl-inpainting/fairness_drift_control/run_drift_control.py --selftest
python3 spikes/1.2-epfl-inpainting/fairness_drift_control/run_drift_control.py --gate-only   # ~4 min, 4 CPU workers
python3 spikes/1.2-epfl-inpainting/fairness_drift_control/run_drift_control.py               # ~6 min, 4 CPU workers
env -i /usr/bin/python3 spikes/1.2-epfl-inpainting/fairness_drift_control/replay_fairness_drift.py
```
