# Full results

All numbers on this page are `development` (0 blind server looks; see [BLIND_LOOKS.md](../BLIND_LOOKS.md)). Every primary adaptive and static comparison uses the unmodified evaluation script with measured pixels copied back unchanged (`max |recon[~mask] - gt[~mask]| = 0.0`) and zero scan-time budget overshoots.

- **Missing-pixel PSNR (dB, higher is better):** computed over skipped/masked pixels only.
- **Whole-image PSNR (dB, higher is better):** computed over all pixels (Eq. 4 of Ayar et al., 2025).
- **Equal-sequence mean:** average of the 4 per-sequence mean PSNR values across the 4 timestamped sequences (391 frames: 43, 21, 270, and 57 frames).
- **Bootstrap intervals:** 95% four-sequence cluster-bootstrap intervals (10,000 resamples from 256 ordered draws, 35 distinct multisets, seed 20261217).
- **Ayar et al. (2025) network rows:** all rows below use my scratch-trained re-implementation (3,872,769 parameters, 3-fold sequence-disjoint cross-validation), not the paper's released weights or numbers.

---

## 1. Equal-footing line-skipping comparison (11 arms x 2 budgets)

All 11 arms share the same 4 timestamped live-cell sequences (391 frames, scored 8 times during development) and equal modeled line-skipping time under the assumed stride-cost model (100.0 of 200 line-times at 50%; 50.0 of 200 line-times at 25%). Gains are reported relative to the adaptive classical spatial filler baseline. Raw logs: `spikes/1.2-epfl-inpainting/side_102_pvs_vs_ayar/routed_next6/results/routed_next6_primary_per_frame.csv.gz` and `spikes/1.2-epfl-inpainting/side_102_pvs_vs_ayar/results/primary_per_frame.csv.gz`.

### 50% scan-time budget (100.0 of 200 line-times)

| Method | Missing PSNR (dB, higher is better) | Whole PSNR (dB, higher is better) | Gain vs adaptive spatial filler, 4-seq mean [95% CI] (seqs won) | Frame-pooled gain [95% CI] (dB) | Median fill time (ms) |
|---|---:|---:|---|---|---:|
| **Adaptive rows + routed weighted ensemble (headline)** | **44.643** | **47.259** | **+1.401 [+1.172, +1.657] (4 of 4)** | +1.402 [+1.156, +1.624] | 57.0 |
| Adaptive rows + routed no-flip network | 44.452 | 47.068 | +1.210 [+1.037, +1.438] (4 of 4) | +1.168 [+1.040, +1.412] | 22.1 |
| Adaptive rows + spatial filler (baseline) | 43.242 | 45.858 | 0.000 (baseline) | 0.000 (baseline) | 42.6 |
| Adaptive rows + biharmonic fill | 43.307 | 45.923 | +0.065 [-0.003, +0.154] (3 of 4) | +0.015 [-0.021, +0.155] | 98.4 |
| Adaptive rows + Ayar et al. (2025) paper-mask network (unrouted) | 44.452 | 47.068 | +1.210 [+1.037, +1.438] (4 of 4) | +1.168 [+1.040, +1.412] | 5.4 |
| Adaptive rows + Ayar et al. (2025) 10-recipe network | 43.883 | 46.499 | +0.641 [+0.207, +1.074] (3 of 4) | +0.477 [+0.227, +1.115] | 5.4 |
| Closed-loop adaptive rows + Ayar et al. (2025) paper-mask network | 44.444 | 47.061 | +1.202 [+1.024, +1.451] (4 of 4) | +1.176 [+1.011, +1.414] | 5.7 |
| Uniform rows + Ayar et al. (2025) paper-mask network | 42.590 | 45.306 | -0.652 [-0.965, -0.340] (0 of 4) | -0.434 [-0.957, -0.254] | 5.4 |
| Uniform rows + Ayar et al. (2025) 10-recipe network | 42.025 | 44.741 | -1.218 [-1.454, -0.819] (0 of 4) | -1.364 [-1.431, -0.974] | 5.4 |
| Uniform rows + biharmonic fill | 40.895 | 43.611 | -2.348 [-2.786, -1.824] (0 of 4) | -2.439 [-2.772, -2.187] | 226.6 |
| Uniform rows + spatial bridge | 40.690 | 43.406 | -2.553 [-3.060, -1.997] (0 of 4) | -2.584 [-3.087, -2.349] | 15.1 |

### 25% scan-time budget (50.0 of 200 line-times)

| Method | Missing PSNR (dB, higher is better) | Whole PSNR (dB, higher is better) | Gain vs adaptive spatial filler, 4-seq mean [95% CI] (seqs won) | Frame-pooled gain [95% CI] (dB) | Median fill time (ms) |
|---|---:|---:|---|---|---:|
| **Adaptive rows + routed weighted ensemble (headline)** | **39.854** | **40.892** | **+0.415 [+0.095, +0.718] (3 of 4)** | +0.121 [-0.043, +0.764] | 324.4 |
| Adaptive rows + routed no-flip network | 39.833 | 40.871 | +0.394 [+0.074, +0.703] (3 of 4) | +0.096 [-0.070, +0.746] | 416.2 |
| Adaptive rows + spatial filler (baseline) | 39.440 | 40.477 | 0.000 (baseline) | 0.000 (baseline) | 37.1 |
| Adaptive rows + biharmonic fill | 39.615 | 40.653 | +0.176 [-0.187, +0.453] (3 of 4) | -0.151 [-0.333, +0.486] | 264.6 |
| Adaptive rows + Ayar et al. (2025) paper-mask network (unrouted) | 22.953 | 23.991 | -16.487 [-19.860, -12.736] (0 of 4) | -17.789 [-19.745, -12.360] | 5.3 |
| Adaptive rows + Ayar et al. (2025) 10-recipe network | 39.484 | 40.522 | +0.045 [-0.995, +1.084] (2 of 4) | -0.617 [-0.954, +1.109] | 5.2 |
| Closed-loop adaptive rows + Ayar et al. (2025) paper-mask network | 24.472 | 25.490 | -14.968 [-18.204, -11.731] (0 of 4) | -16.402 [-17.935, -11.188] | 5.7 |
| Uniform rows + Ayar et al. (2025) paper-mask network (unrouted; 31 of 42 gaps have width 4 > 3) | 29.261 | 30.312 | -10.179 [-12.881, -7.477] (0 of 4) | -11.721 [-12.766, -6.955] | 5.3 |
| Uniform rows + Ayar et al. (2025) 10-recipe network | 39.410 | 40.461 | -0.029 [-1.416, +1.357] (2 of 4) | -0.793 [-1.347, +1.370] | 5.3 |
| Uniform rows + biharmonic fill | 38.715 | 39.767 | -0.724 [-1.816, +0.368] (2 of 4) | -1.358 [-1.739, +0.308] | 521.9 |
| Uniform rows + spatial bridge | 38.057 | 39.109 | -1.382 [-2.532, -0.232] (0 of 4) | -1.811 [-2.639, -0.309] | 12.9 |

Additional headline contrasts from the same logs:

- **Frame-pooled headline scores (391 frames):** 44.032 dB missing / 46.631 dB whole at 50% time; 39.178 dB missing / 40.210 dB whole at 25% time.
- **Headline vs routed no-flip network:** +0.191 dB [+0.129, +0.249] at 50% (4 of 4 sequences, 353 of 391 frames); +0.021 dB [+0.010, +0.027] at 25% (4 of 4 sequences, 298 of 391 frames).
- **Headline vs uniform spatial bridge at 50%:** +3.954 dB [+3.402, +4.411] (4 of 4 sequences).
- **Headline vs equal-time uniform 10-recipe Ayar et al. (2025) network at 25%:** +0.444 dB [-0.639, +1.528] missing / +0.431 dB [-0.644, +1.506] whole (2 of 4 sequences, tie).
- **Headline vs starter-kit fixed 4x mask + Ayar et al. (2025) network at 25%:** 39.854 vs 41.441 dB missing (-1.586 dB [-1.893, -1.027], 0 of 4 sequences) and 40.892 vs 42.690 dB whole (-1.798 dB [-2.103, -1.241]). That fixed mask uses 56.37 line-times (+12.7% over the 50.0 line-time cap under the assumed stride-cost model; 50.0 line-times if stride costs are zero). At 50% (starter-kit 2x mask, 105.94 line-times = +5.9% over 100.0), the routed headline leads 44.643 vs 39.500 dB (+5.143 dB [+3.790, +6.569], 4 of 4 sequences).
- **Closed-loop vs open-loop at 50% (unrouted paper-mask network):** 44.444 vs 44.452 dB (-0.008 dB [-0.041, +0.024], 2 of 4 sequences, tie).
- **Stale-prior stress (3 untimestamped development sequences, 153 frames, scored 8 times):** At 50%, the routed weighted ensemble reaches 38.941 dB, leading 3 of 3 sequences over the adaptive spatial filler (37.706 dB), adaptive biharmonic fill (37.912 dB), no-flip routed network (38.676 dB), and uniform Ayar et al. (2025) network (37.605 dB; wins the hardest sequence 35.158 vs 35.036 dB, +0.123 dB, whereas no-flip routed lost that sequence by -0.094 dB). At 25%, the routed ensemble reaches 34.059 dB (no-flip routed 34.087 dB; adaptive spatial filler 33.745 dB; adaptive biharmonic 33.908 dB), trailing the 4-flip control by -0.063 dB on one sequence.

```text
CSV arm IDs for Section 1 (column `arm` in primary_per_frame.csv.gz and routed_next6_primary_per_frame.csv.gz):
  Adaptive rows + routed weighted ensemble  -> pvs_rows__ayar_paper_a1a0w_flip4_obsres_routed_bih
  Adaptive rows + routed no-flip network    -> pvs_rows__ayar_paper_routed_bih
  Adaptive rows + spatial filler            -> pvs_shipped
  Adaptive rows + biharmonic fill           -> pvs_rows__biharmonic
  Adaptive rows + paper-mask network        -> pvs_rows__ayar_paper
  Adaptive rows + 10-recipe network         -> pvs_rows__ayar_10recipe
  Closed-loop adaptive + paper-mask network -> pvs_closedloop__ayar_paper
  Uniform rows + paper-mask network         -> uniform__ayar_paper
  Uniform rows + 10-recipe network          -> uniform__ayar_10recipe
  Uniform rows + biharmonic fill            -> uniform__biharmonic
  Uniform rows + spatial bridge             -> uniform__bridge
  Starter-kit fixed mask + paper network    -> org_default__ayar_paper
```

---

## 2. All 4 scan profiles: line-skipping, hopping mode, and 3-group error bounds

Evaluated across the same 4 timestamped sequences (391 frames, leave-one-sequence-out parameters) using the classical spatial filler. Conformal error bounds use 3 reconstruction-gradient groups (no ground truth for stratification), applied online to the adaptive planner and offline (leave-one-sequence-out) to every baseline. Pre-registered two-part bar: overall coverage in 0.89 to 0.91 and steepest 10% edge coverage at least 0.85.

| Profile | Adaptive spatial filler missing / whole PSNR (dB) | Strongest baseline missing / whole PSNR (dB) | Overall 90% coverage (bar: 0.89 to 0.91) | Steep-10% coverage (bar: >= 0.85) |
|---|---:|---:|---:|---:|
| Line-skip 50% | 43.24 / 45.86 (pooled 42.63) | SLADS-style 42.28 / 44.91 (+0.97 dB lead); Rotating+fused 41.00 / 43.75 (+2.24 dB); Uniform 40.69 / 43.41 (+2.55 dB) | 0.902 (pass) | 0.892 (pass) |
| Line-skip 25% | 39.44 / 40.48 | Rotating+fused (+0.12 dB, 3 of 4 seqs, CI spans 0); SLADS-style (+0.40 dB, 2 of 4); Uniform (+1.38 dB, 4 of 4) | 0.899 (pass) | 0.863 (pass) |
| Hopping 50% | 48.93 / 51.75 | **SLADS-style 53.30 / 56.07 (-4.37 dB loss, 0 of 4 seqs)**; Rotating+fused (+4.40 dB); Uniform (+5.28 dB) | 0.899 (pass) | 0.877 (pass) |
| Hopping 25% | 43.89 / 45.04 | **SLADS-style 45.21 / 46.35 (-1.32 dB loss, 0 of 4 seqs)**; Rotating+fused (+1.55 dB); Uniform (+2.64 dB) | **0.886 (miss, < 0.89)** | 0.862 (pass) |

Notes:
- Global single-pixel maximum errors on the spatial filler reach 98.1% (Line-skip 50%), 98.2% (Line-skip 25%), 75.8% (Hopping 50%), and 97.7% (Hopping 25%) of the 16-bit height range; steep-edge 95th-percentile errors sit between 1.95% and 6.67%.
- Under equal-footing offline 3-group calibration, the SLADS-style heuristic passes both coverage bars on Hopping 50% (0.894 overall / 0.855 steep) and Hopping 25% (0.909 overall / 0.863 steep), while offline baselines drop slightly below 0.89 overall on Line-skip 50% (0.887).
- Earlier version comparison on the same 4 sequences: an initial version of the adaptive spatial filler scored 38.751 dB at Line-skip 25% (-0.571 dB behind rotating+fused at 39.323 dB). After adding budget-proportional 5% verification lines, scale-invariant surprise scoring, and scar wake-up, Line-skip 25% rose to 39.440 dB (+0.117 dB; Line-skip 50% 42.984 to 43.242 dB; Hopping 50% 48.973 to 48.929 dB; Hopping 25% 43.886 to 43.894 dB).

---

## 3. Stress tests under artifacts, creep, and retract-height physics

Evaluated on the classical spatial filler (raw `.csv.gz` logs verified by `pvs_hw/replay_pvs_hw.py`):

- **Equal retract-weighted time (retract weight 0.6, 48 frames):** +4.07 dB with fixed safe retract (0 crashes; 255.1 to 260.2 s at 50%); +3.33 to +4.43 dB with adaptive retract (5x to 14x fewer crashes than uniform scanning, but adaptive retract still incurs 112 to 1,372 crashes across 48 frames, or 2.3 to 28.6 crashes per frame at retract weight 0.6 and up to 28.7 at retract weight 0.3).
- **Edge scars and line dropouts (Line-skip 50%):** +1.09 dB over uniform scanning, 0 exceptions.
- **Piezo creep and offsets:** +2.65 to +2.73 dB over uniform scanning.
- **Emerging flat-area bumps (10% height, 12 px diameter):** 82.3% flagged (195 of 237 injected bumps).
- **Single-core planner latency (median of frame medians):** 0.074 ms per line; 2.20 us per hop.

---

## 4. Static 3-fold benchmarks (590 scans, sequence-disjoint)

### 4.1 All 10 starter-kit corruption recipes (5,900 cases, seed 2026)

Evaluated across 590 images x 10 corruption recipes without clipping to observed range or test-time averaging (`ungated` primary; `gated` shared outlier-row filter secondary).

| Static filler (3-fold out-of-fold, development) | Ungated missing PSNR (dB) | Ungated whole PSNR (dB) | Gated missing / whole PSNR (dB) | Notes |
|---|---:|---:|---:|---|
| **Starter biharmonic fill (winner)** | **35.384** | **41.306** | 35.655 / 41.577 | Wins overall over all learned models |
| Ayar et al. (2025) 10-recipe network (no flips) | 34.830 | 40.752 | 34.848 / 40.771 | -0.554 dB [-1.333, -0.079] vs biharmonic; hard 300 s/fold stop |
| Fine-tuned DRUNet | 34.288 | 40.210 | 34.509 / 40.431 | Pretrained grayscale weights; 15 epochs/fold |
| Kalman-RTS smoother | 33.715 | 39.637 | (see sub-report) | Classical state-space baseline |
| Partial-convolution U-Net (my variant) | 33.046 | 38.968 | 33.254 / 39.177 | Trained from scratch, 12+3 epochs/fold |
| Linear interpolation | 32.097 | 38.020 | (see sub-report) | Classical baseline |
| Ayar et al. (2025) paper-mask network + flips | 24.703 | 30.626 | (ungated only) | -10.680 dB [-11.315, -9.235] vs biharmonic; +0.247 dB [+0.089, +0.343] vs no-flip |
| Ayar et al. (2025) paper-mask network (no flips) | 24.456 | 30.379 | 24.361 / 30.284 | -10.927 dB [-11.484, -9.525] vs biharmonic; fails on 2D holes (8,203,233 no-support hole pixels) |

### 4.2 Paper-like narrow row-mask test (590 images, 30 to 35% random rows, <= 3 consecutive)

Within its 3-row training support, the scratch-trained Ayar et al. (2025) network beats classical fillers:

| Static filler (590 images, development) | Missing PSNR (dB) | Whole PSNR (dB) | Gain vs biharmonic (dB) |
|---|---:|---:|---|
| **Ayar et al. (2025) paper-mask network + flips** | **39.139** | **44.022** | +1.398 [+1.135, +1.549] (+1.421 vs linear; ties no-flip at +0.103 [-0.030, +0.217], 3 of 3 folds) |
| Ayar et al. (2025) paper-mask network (no flips) | 39.036 | 43.919 | +1.295 [+1.026, +1.504] (+1.318 vs linear) |
| Ayar et al. (2025) 10-recipe network (no flips) | (see sub-report) | 43.255 | +0.630 |
| Biharmonic fill | (see sub-report) | 42.624 | Reference |
| Linear interpolation | (see sub-report) | 42.601 | (see sub-report) |

All out-of-fold 90% coverage checks on these static sets fall between 0.896 and 0.905. As an external literature reference (not directly comparable to Zenodo 24306933), Ayar et al. (2025) report 43 dB whole-image PSNR (MSE 1.5e-4, SSIM 0.99) on one real fixed-cell 30%-masked pair and 39.30 dB (MSE 8e-5, SSIM 0.9919) on a fixed-cell partial vs full scan on their unreleased 815-image 256x256 corpus, and 28.86 dB whole-image PSNR (MSE 0.0013, SSIM 0.8619) between two consecutive full scans of a fixed sample.

### 4.3 Five row-skipping masks (2,950 out-of-fold cases)

Evaluated across 590 images x 5 row-skipping masks (3-fold sequence-disjoint, development):

| Static filler | Missing PSNR (dB) | Notes |
|---|---:|---|
| Partial-convolution U-Net (my variant) | 37.914 | +0.263 dB [+0.153, +0.328] over fine-tuned DRUNet; CRPS tie (0.339% vs 0.342% of range) |
| Fine-tuned DRUNet | 37.652 | Best SSIM (0.9807) and spectral error (0.1043); pretrained zero-shot DRUNet reached 37.439 dB |
| Kalman-RTS smoother | 37.290 | Classical baseline |
| Biharmonic fill | 36.706 | Starter-kit baseline |

### 4.4 Learned-filler training parity

Every learned model trained on Zenodo 24306933 (3-fold sequence-disjoint split: 143 / 303 / 144 images) is listed below so differences in initialization, augmentation, masks, and steps are explicit. Classical baselines (linear, biharmonic, Kalman-RTS, adaptive spatial filler, and SLADS-style heuristic) have no learned weights.

| Learned model | Masks per image | Initialization | Augmentation and crop | Training steps / budget |
|---|---|---|---|---|
| Fine-tuned DRUNet | 6 fixed row-skipping masks | Pretrained grayscale DRUNet (32.6M params) | Random h/v flips (p=0.5) per batch; 128x128 crop | 15 epochs (900 s cap; 237.9 / 154.3 / 240.3 s) |
| Partial-convolution U-Net (my variant) | 5, 9, or 18 fixed row/band/run masks | Random init from scratch (seed 102, ~6.8M params) | Random h/v flips (p=0.5) per sample; 160x192 crop | 12+3 epochs/fold |
| Ayar et al. (2025) paper-mask (no flips) | Fresh 30 to 35% row masks (<= 3 consec) per step | Glorot-uniform from scratch (seed 102, 3,872,769 params) | No flips; 192x288 crop only on 200x300 frames | 10,449 / 12,199 / 11,937 steps (1,500 s/fold cap; no plateau 0 of 3 folds) |
| Ayar et al. (2025) paper-mask + flips | Fresh 30 to 35% row masks (<= 3 consec) per step | Identical Glorot-uniform init to no-flip (3,872,769 params) | Random h/v flips (p=0.5) per sample; 192x288 crop on 200x300 | 10,449 / 12,199 / 11,937 steps (1,265 / 1,518 / 1,473 s) |
| Ayar et al. (2025) paper-mask + 8-way dihedral (partial, not adopted) | Fresh 30 to 35% row masks drawn after rotation | Identical Glorot-uniform init (3,872,769 params) | 8-mode dihedral rotation/flip; folds 1 and 2 only (6 of 18 seqs) | n/a / 12,199 / 11,937 steps (fold 0 not run; pre-registered bar not met) |
| Ayar et al. (2025) 10-recipe (no flips) | 10 fixed starter-kit corruption masks | Glorot-uniform from scratch (seed 102, 3,872,769 params) | No flips; 192x288 crop only on 200x300 frames | 2714 / 2697 / 2617 steps (hard 300 s/fold stop) |

The partial 8-way dihedral run (folds 1 and 2 only, 447 paper-like cases and 4,470 10-recipe cases) reached 44.888 dB whole / 40.001 dB missing on paper-like masks (+0.100 dB [-0.116, +0.454] over no-flip on the same 6 sequences) and 25.349 dB missing / 31.281 dB whole on 10 recipes (+0.423 dB [+0.152, +0.559]).

---

## 5. Hopping-only reference appendix (fixed pixel budget)

Evaluated separately on 45 development frames across 3 sequences at matched pixel count (whole-image PSNR; see `spikes/1.2-epfl-inpainting/predict_to_omit/RESULTS.md` and `fairness_drift_control/RESULTS.md`):

- **50% pixel budget:** One-pass causal hopping reaches 53.10 dB whole-image PSNR (+8.50 dB over the 1D hybrid baseline at 44.59 dB; wins 43 of 45 frames against each baseline and 42 of 45 against the per-frame best). Two-pass scout-and-zoom reaches 64.15 dB (+19.56 dB).
- **25% pixel budget:** One-pass reaches 44.80 dB; two-pass reaches 52.93 dB (uniform 2D grid 39.92 dB; 1D hybrid 39.68 dB).
- **Inter-pass drift control:** Unregistered two-pass scanning degrades at 2 px or more of lateral drift between passes. Rigid phase-correlation registration recovers 4 to 8 px drift, but introduces false shifts at 0 px drift in 22 to 23 of 45 frames (-8.71 dB mean at 50%: 55.45 vs 64.15 dB; -3.35 dB at 25%).

---

## Detailed sub-reports in the repository

- [Headline ensemble and bias correction](../spikes/1.2-epfl-inpainting/side_102_pvs_vs_ayar/routed_next6/RESULTS_ROUTED_NEXT6.md)
- [4-flip test-time averaging](../spikes/1.2-epfl-inpainting/side_102_pvs_vs_ayar/routed_next/RESULTS_ROUTED_NEXT.md)
- [Flip-trained vs no-flip routed comparison](../spikes/1.2-epfl-inpainting/side_102_pvs_vs_ayar/RESULTS_ROUTED_A1.md)
- [Full 11-arm line-skipping factorial](../spikes/1.2-epfl-inpainting/side_102_pvs_vs_ayar/RESULTS.md)
- [Hardware-faithful adaptive planner, hopping, calibration, and stress tests](../spikes/1.2-epfl-inpainting/pvs_hw/RESULTS.md)
- [Scratch-trained Ayar et al. (2025) static benchmarks](../spikes/1.2-epfl-inpainting/side_102b/RESULTS_AYAR_FAITHFUL.md)
- [3-fold DRUNet fine-tuning and weight-editing ablation](../spikes/1.2-epfl-inpainting/drunet_fwsp_k3/RESULTS_K3.md)
- [3-fold DRUNet uncertainty and hop-time check](../spikes/1.2-epfl-inpainting/k3_drunet_uq/RESULTS.md)
- [3-fold partial-convolution retraining](../spikes/1.2-epfl-inpainting/fairness_k3_pconv/RESULTS.md)
- [Hopping-only appendix](../spikes/1.2-epfl-inpainting/predict_to_omit/RESULTS.md) · [Inter-pass drift control](../spikes/1.2-epfl-inpainting/fairness_drift_control/RESULTS.md)
