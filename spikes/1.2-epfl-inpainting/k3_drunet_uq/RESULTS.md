# 1.2 — K=3 calibrated uncertainty for the fine-tuned DRUNet, and a slope-weighted hop-time check

> Supporting sub-report on branch `pvs-hw-102-ayar-rows`.
> **Open limits:** All numbers below are **development** (offline K=3 out-of-fold benchmark, 2 local looks per `BLIND_LOOKS.md` §3, and the 45-frame adaptive subset, 3 local looks per `BLIND_LOOKS.md` §4.2; 0 blind server looks). Covers 5 row-skipping masks only (see `pvs_hw/RESULTS.md` §5 for all 10 official recipes); Zenodo `24306933` has uncalibrated min-max counts (no nm/µm) and 0 real STEM images; checkpoints live outside git.

Two additions on branch `feat-102-k3-drunet-uq-and-hoptime` (from `pkg-102-submission` @ `842460a`). No existing file is changed; everything new is in this folder.

**Bottom line**
- **DRUNet now has calibrated uncertainty on all 2,950 strict out-of-fold cases.** With the same out-of-fold calibration as the committed rows, the best DRUNet row has CRPS 0.339% of range (biharmonic local std: 0.387%, Kalman-RTS: 0.397%). Calibrated 90% coverage is 0.899. The CRPS gain comes from the smaller fill error (+0.946 dB over biharmonic). The DRUNet uncertainty maps track the error less well than the biharmonic local std (u_r 0.45–0.49 vs 0.615).
- **Slope-weighted hop time shrinks the predict-to-omit gains.** With equal hops (c = 0) the committed numbers come back exactly. As a hop on a steep pixel costs more (c = 0.5 to 4), Mode 2 (scout+zoom, 1 revisit pass) keeps a positive equal-time lead over the uniform 2D grid at every c tested, on all 45 frames: +2.3 to +13.2 dB at the 50% time budget and +0.7 to +4.1 dB at the 25% budget. Mode 1 (0 revisits) loses its lead at the 25% time budget once c ≥ 1, and at the 50% budget once c = 4. This study is post hoc, on the 45 development frames that the committed study already used.

## Part 1 — DRUNet calibrated uncertainty (closes the "DRUNet uncertainty is not computed" gap in `../drunet_fwsp_k3/RESULTS_K3.md`)

### What was run
- **Weights:** the three fine-tuned fold checkpoints (`drunet_fold_k_fp16.pt`, FP16, 65 MB each) were copied from the RTX 3090 training workstation into a temporary folder, deleted after the run, and never committed. Their SHA-256 hashes match the hashes recorded in `../drunet_fwsp_k3/RESULTS_K3.md` (fold 0 `861e719f…`, fold 1 `ddcf7c85…`, fold 2 `4248b958…`). `k3_results.json` does not hold file hashes; it holds float32 state hashes taken before the FP16 save, which cannot be compared with the file.
- **Inference:** one process on an Apple-Silicon Mac with PyTorch MPS, float32. Each case is filled only by the fold model that never saw its sequence (folds from `k3_split_manifest.json`).
- **Parity with the committed table (every case):**

  | Row | Max abs ΔPSNR (missing pixels) | Mean abs ΔPSNR | Limit |
  |---|---:|---:|---:|
  | Stage-1 Kalman-RTS | 1.4e-14 dB | 1.2e-16 dB | 0.01 dB |
  | DRUNet fine-tuned | 0.0069 dB | 0.00028 dB | 0.01 dB |

  The DRUNet residue comes from FP16-saved weights and MPS instead of the fp32 CUDA model.
- **Leakage checks:**
  - Entry sanitisation `y_in = where(mask, 0, y)`; ground truth is used only for metrics.
  - NaN poisoning on 30 cases (10 per fold): every masked pixel was set to NaN. The fill and all 5 raw uncertainty maps were identical (max abs difference 0.0) and finite.

### Uncertainty maps (all fixed before the run; every one is reported)
| Row | Raw uncertainty u around the DRUNet fill |
|---|---|
| `dru_kal` | Stage-1 Kalman-RTS posterior std (the noise map DRUNet receives, unclipped) |
| `dru_het` | `method._biharmonic_raw_unc` evaluated around the DRUNet fill: disagreement with linear interpolation, plus gradient × √(gap distance) |
| `dru_res` | Stage-2 local residual: |DRUNet − Stage 1|, Gaussian-smoothed (σ = 1 px) |
| `dru_tta4` | std of 4 flip test-time augmentations (the flips used in fine-tuning) |
| `dru_tta8` | std of 8 dihedral augmentations (adds transposes, which turn row gaps into column gaps that the model never saw) |
| `dru_mix` | √(Σ wᵢ (cᵢuᵢ)²) over kal, het, res, tta4. Each component is first scaled by its own out-of-fold scale. Weights come from a 0.25-step grid (35 points), chosen per test fold by the lowest CRPS on the other two folds |

- **Fill and spread:** the fill is always the committed identity forward. Test-time augmentation (TTA) changes only the spread.
- **Mixture weights:** all three folds chose the same weights: kal 0.25, het 0.25, res 0.50, tta4 0.
- **Calibration:** identical to the committed biharmonic and Kalman rows (`../drunet_fwsp_k3/k3_uq_eval.py`).
  - For test fold k and mask recipe r, one scale is fitted on the other two folds' cases with recipe r: the image-weighted 0.90 quantile of |error|/u, divided by 1.645.
  - Each calibration case's error comes from its own out-of-fold model, so no in-sample residual is used.
- **Caveat:** the two calibration folds were predicted by models that were trained on fold k's images.

### Results (2,950 cases; the first three rows are the committed rows from `k3_uq_per_case.csv`)
| Method | PSNR miss | Cov90 calibrated (fold 0 / 1 / 2) | CalErr | CRPS (% range) | 90% width (% range) | u_r |
|---|---:|---|---:|---:|---:|---:|
| Biharmonic + starter EDT std | 36.706 | 0.902 (0.843 / 0.918 / 0.928) | 0.1107 | 0.502 | 2.53 | 0.050 |
| Biharmonic + local std | 36.706 | 0.903 (0.876 / 0.925 / 0.883) | 0.0637 | 0.387 | 1.86 | **0.615** |
| Stage-1 Kalman-RTS + posterior std | 37.290 | 0.899 (0.888 / 0.894 / 0.918) | 0.0979 | 0.397 | 1.67 | 0.561 |
| DRUNet-ft + Kalman std (`dru_kal`) | **37.652** | 0.898 (0.888 / 0.892 / 0.920) | 0.1005 | 0.354 | **1.45** | 0.467 |
| DRUNet-ft + local std (`dru_het`) | **37.652** | 0.902 (0.876 / 0.919 / 0.893) | 0.0669 | 0.342 | 1.89 | 0.468 |
| DRUNet-ft + residual (`dru_res`) | **37.652** | 0.898 (0.910 / 0.891 / 0.901) | **0.0476** | 0.355 | 2.28 | 0.481 |
| DRUNet-ft + 4-flip TTA std (`dru_tta4`) | **37.652** | 0.902 (0.908 / 0.915 / 0.869) | 0.0751 | 0.431 | 3.84 | 0.447 |
| DRUNet-ft + 8-dihedral TTA std (`dru_tta8`) | **37.652** | 0.901 (0.910 / 0.908 / 0.877) | 0.0709 | 0.413 | 3.53 | 0.469 |
| DRUNet-ft + mixture (`dru_mix`) | **37.652** | 0.899 (0.907 / 0.892 / 0.907) | 0.0785 | **0.339** | 1.67 | 0.485 |

**What the metrics mean** (official `evaluate.py` definitions):
- **Cov90:** share of missing pixels inside ±1.645 std; the target is 0.90.
- **CalErr:** mean |coverage − nominal| over the 50/80/90/95% bands.
- **CRPS:** closed-form Gaussian CRPS divided by the data range; lower is better.
- **u_r:** Pearson correlation of u with |error| on missing pixels. It is scale-free, so calibration does not change it.

**Paired differences** (5,000 bootstrap resamples, seed 42):
- "seq" resamples the 18 sequences; "img" resamples the 590 images.
- CRPS is in percentage points of range.
- W/L counts cases where the DRUNet row is better / worse.

| Comparison | Metric | Mean diff | 95% CI (seq) | 95% CI (img) | W / L |
|---|---|---:|---|---|---|
| DRUNet-ft − biharmonic fill | PSNR miss | +0.946 dB | [+0.724, +1.116] | [+0.854, +1.047] | 2178 / 772 |
| `dru_mix` − biharmonic local std | CRPS | −0.048 | [−0.066, −0.037] | [−0.053, −0.045] | 2839 / 111 |
| `dru_mix` − Kalman-RTS | CRPS | −0.058 | [−0.076, −0.046] | [−0.060, −0.056] | 2928 / 22 |
| `dru_het` − biharmonic local std | CRPS | −0.045 | [−0.061, −0.035] | [−0.049, −0.042] | 2844 / 106 |
| `dru_het` − biharmonic local std | u_r | −0.147 | [−0.157, −0.134] | [−0.152, −0.142] | 174 / 2776 |
| `dru_res` − biharmonic local std | CalErr | −0.016 | [−0.027, +0.002] | [−0.018, −0.014] | 1846 / 1104 |
| `dru_tta4` − Kalman-RTS | CRPS | +0.034 | [+0.014, +0.075] | [+0.029, +0.040] | 776 / 2174 |

**What it shows**
- **CRPS:** every DRUNet row without TTA beats both committed baselines, and every sequence-resampled CI excludes 0. The reason is the smaller fill error, not a sharper uncertainty map.
- **CRPS by recipe:** the lowest CRPS is a DRUNet row in all 5 recipes. Example: `random_rows_75`, 0.471% for `dru_mix` vs 0.528% for biharmonic local std.
- **u_r:** the same uncertainty maps track DRUNet's error less well than they track their own fill's error (u_r 0.447–0.485 vs 0.615 and 0.561). DRUNet removes the easily predicted part of the error, so what remains is less tied to gradient or gap distance.
- **TTA std alone is a poor spread:**
  - Raw coverage is 0.136 (4 flips) and 0.244 (8 dihedral): the augmented outputs barely disagree.
  - The std is exactly 0 on some pixels. 45,650 missing pixels for 4 flips and 29,440 for 8 dihedral were raised to the observed-data floor (1e-6 × observed range).
  - After calibration the bands are 2.4–2.6× wider than `dru_kal` and CRPS is worse than Kalman.
  - The out-of-fold mixture gave TTA weight 0 in all three folds.
  - The `n_u_floored` column of `dru_mix` sums the floored pixels of all 4 components, including tta4 at weight 0.
- **Per-fold coverage:** it ranges from 0.869 to 0.920 for the DRUNet rows (0.843 to 0.928 for the committed rows). A scale fitted on other sequences is only approximately right on a new sequence.
- **Which row to quote:**
  - `dru_het` reaches CRPS 0.342% with no fitted weights.
  - `dru_mix` (0.339%) has 3 fitted weights, chosen out of fold.
  - `dru_res` has the lowest CalErr (0.048): its bands are best placed across the 50/80/90/95% levels.

## Part 2 — slope-weighted hop time for predict-to-omit (post hoc, 45 development frames)

### Time model (fixed before any result was seen)
- **Hop time:** `t_hop(p) = t_base · (1 + c · g(p))`, with `g = |∇z_s| / mean over the frame of |∇z_s|`.
  - `z_s` is the ground-truth frame smoothed with a Gaussian of σ = 1 px, so pixel noise on glass is not counted as slope.
  - `g` has frame mean 1, so c is the extra time of a hop at average slope, in units of `t_base`.
  - c = 0 is the committed equal-hop comparison.
- **Frame time:** for a measured set M on N pixels, the fraction of full-raster time is `τ = (|M| + c Σ_M g) / (N (1 + c))`.
- **Sweep:** c ∈ {0, 0.5, 1, 2, 4}. The EPFL frames carry no physical calibration, and c has not been measured on any instrument, so c is a sweep, not an estimate.
- **Sensitivity:** the same model with the raw, unsmoothed gradient. It changes every equal-time delta by at most 0.43 dB (largest: Mode 2 vs grid at the 50% budget, c = 0.5: +13.18 smoothed vs +13.61 raw). Both slope definitions are in `hoptime_results.json`.
- **Leakage:** ground truth is used only to cost the hops. No planner sees it; the planners and constants are the committed ones.

### Protocol
- **Strategies:** uniform 2D grid; 1D single-sweep hybrid (PConv-V2 solver, the committed 1D row; the Fast-Physics solver version is also in the CSV); Mode 1 hybrid (0 revisits); Mode 2 scout+zoom (1 revisit pass).
- **Runs:** each strategy ran causally over the 3 development sequences (15 scored frames each) at 14 keep fractions: 0.0625, 0.07, 0.08, 0.10, 0.125, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70. At 0.0625 Mode 2 measures only its 4×4 scout grid.
- **Anchor:** at keep 0.50 and 0.25, all 450 per-frame PSNRs equal the committed `heldout_frames_keep{50,25}.csv`.
  - Fast-Physics rows: 225 of 225 identical (difference 0 dB).
  - PConv-V2 rows: 225 rows, largest difference 1.6e-7 dB (CPU here).
  - The frozen constants were validated only at those two budgets.
- **1D row rounding:** the 1D planner measures whole rows. Off the two committed budgets its hop count can be up to one row (W pixels) below the target. The time model always uses the actual count.
- **Equal time:** the baseline runs at its committed budget (keep 0.50 or 0.25) and its slope-weighted time is τ_b.
  - The adaptive mode's PSNR at τ_b is linearly interpolated between its operating points, ordered by time.
  - Adaptive planners can spend slightly less time at a larger keep, because they pick flatter pixels. This happened on at most 3 of 45 frame-curves per strategy (Mode 1 and the 1D Fast-Physics hybrid, c ≥ 2).
  - If τ_b lies outside a mode's operating points, the frame is excluded and counted. In every adaptive-mode comparison below, 0 frames were excluded. (Only the side comparison "grid at the 1D hybrid's time" in the JSON excludes up to 9 frames, at c = 4.)

### Time cost at equal hops
Mean slope weight g of the measured hops (1.0 = frame average):

| Keep | Uniform 2D grid | 1D hybrid | Mode 1 | Mode 2 |
|---|---:|---:|---:|---:|
| 50% | 1.00 | 1.34 | 1.73 | 1.84 |
| 25% | 1.01 | 1.37 | 2.54 | 3.16 |

Adaptive modes put their hops on steep cell edges, so each hop is dearer. At keep 25% and c = 1, the same hop count takes 1.76× (Mode 1) and 2.07× (Mode 2) the time of the uniform grid.

### Equal-time PSNR advantage over the uniform 2D grid (smoothed slope)
Each cell: mean ΔPSNR (whole image, dB), 95% frame-bootstrap CI, and wins out of 45 frames.

| c | Mode 1, 50% time | Mode 2, 50% time | Mode 1, 25% time | Mode 2, 25% time |
|---:|---|---|---|---|
| 0 | +9.53 [+8.16, +10.85], 43/45 | +20.59 [+18.09, +23.02], 45/45 | +4.89 [+4.20, +5.54], 44/45 | +13.02 [+11.39, +14.75], 45/45 |
| 0.5 | +4.71 [+3.91, +5.43], 43/45 | +13.18 [+11.62, +14.70], 45/45 | +0.72 [+0.37, +1.05], 34/45 | +4.09 [+3.77, +4.44], 45/45 |
| 1 | +2.55 [+1.95, +3.09], 43/45 | +6.55 [+6.02, +7.07], 45/45 | −0.38 [−0.83, +0.05], 22/45 | +2.44 [+2.13, +2.79], 45/45 |
| 2 | +0.95 [+0.47, +1.45], 36/45 | +3.75 [+3.34, +4.21], 45/45 | −1.12 [−1.60, −0.68], 15/45 | +1.35 [+1.05, +1.69], 41/45 |
| 4 | −0.11 [−0.62, +0.42], 17/45 | +2.29 [+1.88, +2.77], 45/45 | −1.62 [−2.10, −1.17], 9/45 | +0.71 [+0.41, +1.03], 35/45 |

At the 25% budget with c = 4, Mode 2 matches the grid's time only at keep 6–8%, which is mostly its scout grid. Its lead drops to +0.71 dB.

### Equal-time PSNR advantage over the committed 1D single-sweep hybrid (PConv-V2)
| c | Mode 1, 50% time | Mode 2, 50% time | Mode 1, 25% time | Mode 2, 25% time |
|---:|---|---|---|---|
| 0 | +8.50 [+7.47, +9.49], 43/45 | +19.56 [+17.30, +21.75], 45/45 | +5.12 [+4.66, +5.57], 45/45 | +13.25 [+11.71, +14.90], 45/45 |
| 0.5 | +5.83 [+5.05, +6.57], 43/45 | +16.52 [+14.35, +18.61], 45/45 | +2.01 [+1.65, +2.37], 44/45 | +5.43 [+4.93, +6.04], 45/45 |
| 1 | +4.40 [+3.72, +5.03], 43/45 | +12.23 [+10.56, +13.92], 44/45 | +1.04 [+0.55, +1.53], 33/45 | +3.97 [+3.46, +4.58], 45/45 |
| 2 | +3.08 [+2.50, +3.64], 42/45 | +7.72 [+6.68, +8.87], 44/45 | +0.36 [−0.23, +0.93], 30/45 | +2.99 [+2.48, +3.59], 45/45 |
| 4 | +2.13 [+1.57, +2.66], 42/45 | +5.39 [+4.70, +6.13], 44/45 | −0.00 [−0.62, +0.60], 29/45 | +2.42 [+1.91, +3.01], 44/45 |

The 1D hybrid also concentrates hops on rows with more structure (mean g 1.34–1.37), so its own time grows with c. Against it, the mean lead of both adaptive modes stays positive except Mode 1 at the 25% budget with c = 4 (−0.00 dB). Mode 1's 25% CI includes 0 from c = 2.

### Equal-quality speedup over the uniform 2D grid (median over 45 frames)
"Speedup" = the grid's time at its budget ÷ the time the mode needs to reach the grid's PSNR on the same frame. Below 1× the mode needs more time than the grid.

| Mode, grid budget | c = 0 | 0.5 | 1 | 2 | 4 |
|---|---:|---:|---:|---:|---:|
| Mode 1, 50% | 2.33× | 1.49× | 1.24× | 1.07× | 0.96× |
| Mode 2, 50% | 4.18× | 2.05× | 1.63× | 1.41× | 1.25× |
| Mode 1, 25% | 1.84× | 1.16× | 0.99× | 0.87× | 0.80× |
| Mode 2, 25% | 3.19× | 1.77× | 1.47× | 1.25× | 1.12× |

- **Bounds:** on 2 of 45 frames Mode 1 never reaches the grid's 50%-budget PSNR up to keep 0.70, so its speedup there is an upper bound. No other cell has a bounded frame.

### Caveats
- **Post hoc:** this analysis runs on the 45 development frames that the committed study had already reported, and it was added after that report.
- **Constants:** keep fractions other than 50% and 25% use constants validated only at those two budgets.
- **Lateral travel:** the model counts only the vertical part of each hop. Lateral travel time is not modelled, including Mode 2's second traversal of the frame. Counting it would penalise Mode 2 further.
- **Cost depends on ground truth:** the slope cost uses the ground-truth topography. A real controller sets the backstep from earlier measurements, so the true cost per hop can differ.
- **Few clusters:** 3 sequences only. The frame-level CIs do not cover sequence-to-sequence variation.

## Reproduce
```sh
# pure Python standard library, no packages (about 7 s); exit 0 = every hash and number matches, 1 = tampered
env -i /usr/bin/python3 spikes/1.2-epfl-inpainting/k3_drunet_uq/replay_k3_drunet_uq.py

# full recompute (needs ../requirements.txt plus deepinv 0.5.0; the K=3 pack, scar.py and the 3 fold weights are not in git)
PYTHONDONTWRITEBYTECODE=1 python k3_drunet_uq_eval.py --pack k3_pack.npz --scar scar.py \
    --weights-dir <folder with drunet_fold_{0,1,2}_fp16.pt> --scratch "$(mktemp -d)" --device mps   # about 34 min
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python hoptime_eval.py --workers 4                     # about 4 min, CPU
```
The replay:
1. checks the SHA-256 of `SHA256SUMS`, which is pinned in the script, and of every file it lists, including the committed inputs it reads and `../drunet_fwsp_k3/replay_k3.py`, whose bootstrap code it reuses;
2. checks the complete case set, folds and sequences against the manifest;
3. checks DRUNet PSNR against the committed K=3 table (< 0.01 dB) and the hop-time rows at 50%/25% against the committed development CSVs (< 1e-6 dB);
4. recomputes every aggregate and bootstrap CI in both JSON files.

## Files
| File | What it is |
|---|---|
| `k3_drunet_uq_eval.py` | DRUNet uncertainty pipeline: weight hash check, out-of-fold inference, parity and NaN tests, calibration, mixture selection |
| `k3_drunet_uq_per_case.csv.gz` | gzip CSV (deterministic, mtime 0; stdlib-readable), 17,700 rows: 2,950 cases × 6 DRUNet uncertainty rows (point metrics, Cov90 raw/calibrated, CalErr, CRPS, width, u_r, scale) |
| `k3_drunet_uq_results.json` | Run header (hashes, parity, NaN test detail, mixture weights, versions), calibration scales, aggregates, paired CIs against the committed rows |
| `hoptime_eval.py` | Hop-time sweep: committed planners at 14 keep fractions, slope sums per frame |
| `hoptime_per_frame.csv` | 3,150 rows: 45 frames × 5 strategies × 14 keep fractions (hops, slope sums, PSNR, MSE, SSIM) |
| `hoptime_results.json` | Equal-hop time costs, equal-time deltas with CIs, equal-quality speedups, for both slope definitions and 5 values of c |
| `replay_k3_drunet_uq.py` | Pure-stdlib replay and the aggregation code both pipelines call |
| `SHA256SUMS` | Hashes checked by the replay |
| `logs/` | Console logs of the two runs |
