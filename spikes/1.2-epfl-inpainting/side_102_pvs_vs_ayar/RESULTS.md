# Side Study 1.2: Line-Skip PVS vs Ayar et al. (2025) Partial-CNN

> Built on branch `side-102-pvs-vs-ayar` (from `fb0f080`). Pre-registration committed before any scored run in [`PREREG.md`](PREREG.md).
> **Evidence level:** Every number in this document is **`development`** (the 4 timestamped live-cell SICM sequences and 3 untimestamped stale-prior sequences were previously scored in `pvs_hw/` and `side_102b/`; PVS underwent the V1→V2 redesign on the 4 timestamped sequences). **Blind looks used: 0.**
> **Auto-generated from raw per-frame `.csv.gz` logs** by [`replay_pvs_vs_ayar.py`](replay_pvs_vs_ayar.py); every `<!-- replay:... -->` block is asserted character-for-character against the raw logs.

> **Hardware Assumptions, Units & Retrospective Scope (verbatim from `spikes/1.2-epfl-inpainting/README.md`):**
> 1. **Units:** Zenodo `24306933` stores per-frame min-max stretched `uint16` (`0..65535`) exports with no calibrated nm/µm Z-scale metadata.
> 2. **Retrospective masks:** All masks are applied retrospectively to completed scans; no sparse scan was acquired on hardware. Ayar et al. (2025) reports **28.86 dB** between two consecutive full scans of a fixed sample, so reported PSNR measures agreement with a single acquisition.
> 3. **Line-skipping timing model:** Equal-hardware-time arms use `pvs_hw/hw_generator.py`'s `TimeModel(k_y=0.01, k_s=0.05)` (`dx_max=1`, monotone slow axis, row 0 and last row traversed, `time_total <= T` enforced by `ScanViolation`). This is a line-skipping cost model (continuous-raster AFM / line-skipped SICM) rather than claiming AFM hardware data.
> 4. **Modality scope:** All data are live-cell SICM topography (0 real STEM images).

## 1. Headline Findings (`development`, 4 Timestamped Sequences, 391 Frames)

<!-- replay:headline -->
- **50% line budget (`B50`, `T=100.0`) (`development`, mean of 4 seqs):** `pvs_shipped` = **43.242 dB** miss / **45.858 dB** full; `uniform__ayar_paper` = **42.590 dB** miss / **45.306 dB** full; `uniform__biharmonic` = **40.895 dB** miss / **43.611 dB** full; `pvs_rows__ayar_paper` = **44.452 dB** miss / **47.068 dB** full; `pvs_rows__ayar_10recipe` = **43.883 dB** miss / **46.499 dB** full.
  - End-to-end `pvs_shipped` vs `uniform__ayar_paper`: **win** on missing-pixel PSNR (`+0.652 dB`, 95% CI `[+0.340, +0.965]`, `4/4` seqs) and **win** on full-image PSNR (`+0.552 dB`, 95% CI `[+0.254, +0.850]`).
  - Filler swap on identical PVS rows (`pvs_rows__ayar_paper` vs `pvs_shipped`): **win** on missing-pixel PSNR (`+1.210 dB`, 95% CI `[+1.037, +1.438]`, `4/4` seqs) and **win** on full-image PSNR (`+1.210 dB`, 95% CI `[+1.037, +1.438]`); PVS row choice with Ayar row a fixed (`pvs_rows__ayar_paper` vs `uniform__ayar_paper`): **win** (`+1.862 dB`, `[+1.494, +2.314]`); closed-loop `pvs_closedloop__ayar_paper` vs `pvs_shipped`: **win** (`+1.202 dB`, `[+1.024, +1.451]`).
- **25% line budget (`B25`, `T=50.0`) (`development`, mean of 4 seqs):** `pvs_shipped` = **39.440 dB** miss / **40.477 dB** full; `uniform__ayar_paper` = **29.261 dB** miss / **30.312 dB** full; `uniform__biharmonic` = **38.715 dB** miss / **39.767 dB** full; `pvs_rows__ayar_paper` = **22.953 dB** miss / **23.991 dB** full; `pvs_rows__ayar_10recipe` = **39.484 dB** miss / **40.522 dB** full.
  - End-to-end `pvs_shipped` vs `uniform__ayar_paper`: **win** on missing-pixel PSNR (`+10.179 dB`, 95% CI `[+7.477, +12.881]`, `4/4` seqs) and **win** on full-image PSNR (`+10.165 dB`, 95% CI `[+7.472, +12.859]`).
  - Filler swap on identical PVS rows (`pvs_rows__ayar_paper` vs `pvs_shipped`): **loss** on missing-pixel PSNR (`-16.487 dB`, 95% CI `[-19.860, -12.736]`, `0/4` seqs) and **loss** on full-image PSNR (`-16.487 dB`, 95% CI `[-19.860, -12.736]`); PVS row choice with Ayar row a fixed (`pvs_rows__ayar_paper` vs `uniform__ayar_paper`): **loss** (`-6.308 dB`, `[-7.535, -5.288]`); closed-loop `pvs_closedloop__ayar_paper` vs `pvs_shipped`: **loss** (`-14.968 dB`, `[-18.204, -11.731]`).
<!-- end:headline -->

**Small-cluster note:** The primary set contains `N_seq = 4` timestamped sequences (`43, 21, 270, 57` frames), so the paired 4-sequence bootstrap (`10,000` resamples, seed `20261217`) samples from `4^4 = 256` ordered draws (35 distinct multisets). Every pairwise comparison below reports per-sequence sign counts (`k/4`), frame win counts (`w/391`), and frame-pooled cluster-bootstrap sensitivity CIs alongside the primary equal-sequence 95% CI.

## 2. Primary Equal-Hardware-Time Results (391 Frames, Unmodified `evaluate.py`)

### 2.1 Line-Skipping 50% Hardware Time Budget (`B50`, `T = 100.0`, `dy_max = 4`, `age_max = 4`)

<!-- replay:primary_B50 -->
| Arm (`development`) | PSNR mean4 (dB) | PSNR pool391 (dB) | full_PSNR mean4 (dB) | full_PSNR pool391 (dB) | SSIM mean4 | full_SSIM mean4 | Lines | Miss% | No-sup px | Fill med ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pvs_shipped` | 43.242 | 42.630 | 45.858 | 45.229 | 0.9884 | 0.9893 | 90.5 | 54.77% | 0 | 42.6 |
| `pvs_spatial` | 43.244 | 42.636 | 45.860 | 45.235 | 0.9884 | 0.9893 | 90.5 | 54.77% | 0 | 17.0 |
| `pvs_rows__bridge_allobs` | 43.275 | 42.666 | 45.891 | 45.266 | 0.9885 | 0.9893 | 90.5 | 54.77% | 0 | 13.9 |
| `pvs_rows__biharmonic` | 43.307 | 42.645 | 45.923 | 45.244 | 0.9887 | 0.9894 | 90.5 | 54.77% | 0 | 98.4 |
| `pvs_rows__ayar_paper` | 44.452 | 43.798 | 47.068 | 46.397 | 0.9907 | 0.9914 | 90.5 | 54.77% | 0 | 5.4 |
| `pvs_rows__ayar_10recipe` | 43.883 | 43.107 | 46.499 | 45.706 | 0.9898 | 0.9906 | 90.5 | 54.77% | 0 | 5.4 |
| `pvs_closedloop__ayar_paper` | 44.444 | 43.806 | 47.061 | 46.407 | 0.9907 | 0.9914 | 90.5 | 54.76% | 0 | 5.7 |
| `uniform__bridge` | 40.690 | 40.045 | 43.406 | 42.762 | 0.9889 | 0.9879 | 93.0 | 53.50% | 0 | 15.1 |
| `uniform__biharmonic` | 40.895 | 40.191 | 43.611 | 42.907 | 0.9893 | 0.9882 | 93.0 | 53.50% | 0 | 226.6 |
| `uniform__ayar_paper` | 42.590 | 42.196 | 45.306 | 44.912 | 0.9912 | 0.9906 | 93.0 | 53.50% | 0 | 5.4 |
| `uniform__ayar_10recipe` | 42.025 | 41.265 | 44.741 | 43.982 | 0.9902 | 0.9895 | 93.0 | 53.50% | 0 | 5.4 |
<!-- end:primary_B50 -->

### 2.2 Line-Skipping 25% Hardware Time Budget (`B25`, `T = 50.0`, `dy_max = 8`, `age_max = 8`)

<!-- replay:primary_B25 -->
| Arm (`development`) | PSNR mean4 (dB) | PSNR pool391 (dB) | full_PSNR mean4 (dB) | full_PSNR pool391 (dB) | SSIM mean4 | full_SSIM mean4 | Lines | Miss% | No-sup px | Fill med ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pvs_shipped` | 39.440 | 39.057 | 40.477 | 40.089 | 0.9700 | 0.9708 | 42.5 | 78.74% | 0 | 37.1 |
| `pvs_spatial` | 39.377 | 38.977 | 40.414 | 40.008 | 0.9697 | 0.9705 | 42.5 | 78.75% | 0 | 14.0 |
| `pvs_rows__bridge_allobs` | 39.478 | 39.102 | 40.516 | 40.134 | 0.9702 | 0.9710 | 42.5 | 78.74% | 0 | 11.6 |
| `pvs_rows__biharmonic` | 39.615 | 38.906 | 40.653 | 39.938 | 0.9695 | 0.9705 | 42.5 | 78.74% | 0 | 264.6 |
| `pvs_rows__ayar_paper` | 22.953 | 21.268 | 23.991 | 22.300 | 0.6432 | 0.6679 | 42.5 | 78.74% | 0 | 5.3 |
| `pvs_rows__ayar_10recipe` | 39.484 | 38.440 | 40.522 | 39.472 | 0.9693 | 0.9705 | 42.5 | 78.74% | 0 | 5.2 |
| `pvs_closedloop__ayar_paper` | 24.472 | 22.655 | 25.490 | 23.678 | 0.6743 | 0.6938 | 41.8 | 79.09% | 0 | 5.7 |
| `uniform__bridge` | 38.057 | 37.246 | 39.109 | 38.298 | 0.9739 | 0.9727 | 43.0 | 78.50% | 0 | 12.9 |
| `uniform__biharmonic` | 38.715 | 37.699 | 39.767 | 38.750 | 0.9754 | 0.9742 | 43.0 | 78.50% | 0 | 521.9 |
| `uniform__ayar_paper` | 29.261 | 27.336 | 30.312 | 28.387 | 0.8503 | 0.8464 | 43.0 | 78.50% | 0 | 5.3 |
| `uniform__ayar_10recipe` | 39.410 | 38.264 | 40.461 | 39.315 | 0.9745 | 0.9733 | 43.0 | 78.50% | 0 | 5.3 |
<!-- end:primary_B25 -->

## 3. Per-Sequence Breakdown (`PSNR` missing / `full_PSNR` whole-image, dB, `development`)

### 3.1 `B50` Per-Sequence Means

<!-- replay:per_seq_B50 -->
| Arm (`development`) | `seq_2020_06_04` (43) miss / full | `seq_2020_06_05` (21) miss / full | `seq_2020_06_09_11` (270) miss / full | `seq_2020_06_16_17` (57) miss / full |
|---|---:|---:|---:|---:|
| `pvs_shipped` | 42.397 / 45.020 | 39.421 / 42.087 | 41.416 / 44.011 | 49.735 / 52.315 |
| `pvs_spatial` | 42.393 / 45.016 | 39.422 / 42.087 | 41.427 / 44.020 | 49.735 / 52.315 |
| `pvs_rows__bridge_allobs` | 42.425 / 45.049 | 39.463 / 42.128 | 41.457 / 44.052 | 49.755 / 52.335 |
| `pvs_rows__biharmonic` | 42.593 / 45.216 | 39.447 / 42.112 | 41.392 / 43.986 | 49.796 / 52.376 |
| `pvs_rows__ayar_paper` | 43.932 / 46.555 | 40.582 / 43.247 | 42.563 / 45.157 | 50.731 / 53.311 |
| `pvs_rows__ayar_10recipe` | 43.589 / 46.213 | 40.377 / 43.043 | 41.846 / 44.441 | 49.720 / 52.300 |
| `pvs_closedloop__ayar_paper` | 43.964 / 46.578 | 40.522 / 43.199 | 42.578 / 45.176 | 50.713 / 53.290 |
| `uniform__bridge` | 39.681 / 42.398 | 37.664 / 40.380 | 38.929 / 41.646 | 46.485 / 49.201 |
| `uniform__biharmonic` | 39.928 / 42.644 | 37.812 / 40.528 | 39.018 / 41.735 | 46.820 / 49.537 |
| `uniform__ayar_paper` | 41.381 / 44.097 | 38.980 / 41.697 | 41.177 / 43.893 | 48.822 / 51.539 |
| `uniform__ayar_10recipe` | 40.910 / 43.626 | 38.797 / 41.514 | 40.012 / 42.729 | 48.380 / 51.096 |
<!-- end:per_seq_B50 -->

### 3.2 `B25` Per-Sequence Means

<!-- replay:per_seq_B25 -->
| Arm (`development`) | `seq_2020_06_04` (43) miss / full | `seq_2020_06_05` (21) miss / full | `seq_2020_06_09_11` (270) miss / full | `seq_2020_06_16_17` (57) miss / full |
|---|---:|---:|---:|---:|
| `pvs_shipped` | 37.477 / 38.517 | 35.734 / 36.787 | 37.982 / 39.012 | 46.565 / 47.593 |
| `pvs_spatial` | 37.461 / 38.501 | 35.733 / 36.786 | 37.901 / 38.930 | 46.414 / 47.441 |
| `pvs_rows__bridge_allobs` | 37.572 / 38.613 | 35.791 / 36.844 | 38.039 / 39.068 | 46.512 / 47.540 |
| `pvs_rows__biharmonic` | 38.026 / 39.066 | 36.091 / 37.143 | 37.614 / 38.644 | 46.731 / 47.759 |
| `pvs_rows__ayar_paper` | 26.603 / 27.644 | 20.331 / 21.384 | 19.657 / 20.687 | 25.220 / 26.248 |
| `pvs_rows__ayar_10recipe` | 38.634 / 39.674 | 36.745 / 37.798 | 37.049 / 38.079 | 45.508 / 46.537 |
| `pvs_closedloop__ayar_paper` | 27.325 / 28.341 | 22.423 / 23.442 | 20.978 / 22.004 | 27.161 / 28.176 |
| `uniform__bridge` | 37.021 / 38.073 | 35.725 / 36.777 | 36.106 / 37.158 | 43.376 / 44.428 |
| `uniform__biharmonic` | 37.669 / 38.720 | 36.279 / 37.330 | 36.369 / 37.420 | 44.545 / 45.596 |
| `uniform__ayar_paper` | 31.518 / 32.570 | 26.740 / 27.791 | 25.450 / 26.501 | 33.335 / 34.387 |
| `uniform__ayar_10recipe` | 38.872 / 39.923 | 37.053 / 38.105 | 36.872 / 37.923 | 44.843 / 45.895 |
<!-- end:per_seq_B25 -->

## 4. Pairwise Differences & 95% Sequence-Bootstrap CIs (`PREREG.md` Section 6, `development`)

Decision rule (pre-registered): **win** if 95% equal-sequence bootstrap CI lower bound `> 0`; **loss** if upper bound `< 0`; **tie** if CI spans `0`.

### 4.1 `B50` — Missing-Pixel `PSNR` (dB)

<!-- replay:pairs_B50_psnr -->
| Comparison (`A vs B`, `development`) | Δ mean4 (dB) | 95% CI (4-seq boot) | Verdict | Seqs>0 | Frames>0 | Pooled Δ [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| `pvs_shipped` vs `uniform__ayar_paper` | +0.652 | [+0.340, +0.965] | **win** | 4/4 | 244/391 | +0.434 [+0.254, +0.957] |
| `pvs_shipped` vs `uniform__ayar_10recipe` | +1.218 | [+0.819, +1.454] | **win** | 4/4 | 340/391 | +1.364 [+0.974, +1.431] |
| `pvs_shipped` vs `uniform__biharmonic` | +2.348 | [+1.824, +2.786] | **win** | 4/4 | 368/391 | +2.439 [+2.187, +2.772] |
| `pvs_rows__ayar_paper` vs `pvs_shipped` | +1.210 | [+1.037, +1.438] | **win** | 4/4 | 387/391 | +1.168 [+1.040, +1.412] |
| `pvs_rows__ayar_10recipe` vs `pvs_shipped` | +0.641 | [+0.207, +1.074] | **win** | 3/4 | 305/391 | +0.477 [+0.227, +1.115] |
| `pvs_rows__ayar_paper` vs `pvs_rows__bridge_allobs` | +1.177 | [+1.012, +1.406] | **win** | 4/4 | 387/391 | +1.131 [+1.015, +1.379] |
| `pvs_rows__ayar_paper` vs `pvs_rows__biharmonic` | +1.145 | [+0.994, +1.288] | **win** | 4/4 | 386/391 | +1.153 [+0.989, +1.272] |
| `pvs_rows__ayar_paper` vs `uniform__ayar_paper` | +1.862 | [+1.494, +2.314] | **win** | 4/4 | 347/391 | +1.602 [+1.402, +2.354] |
| `pvs_rows__ayar_10recipe` vs `uniform__ayar_10recipe` | +1.859 | [+1.460, +2.405] | **win** | 4/4 | 362/391 | +1.841 [+1.405, +2.319] |
| `pvs_rows__biharmonic` vs `uniform__biharmonic` | +2.413 | [+1.893, +2.826] | **win** | 4/4 | 360/391 | +2.454 [+2.234, +2.842] |
| `uniform__ayar_paper` vs `uniform__biharmonic` | +1.695 | [+1.311, +2.080] | **win** | 4/4 | 389/391 | +2.005 [+1.360, +2.133] |
| `uniform__ayar_10recipe` vs `uniform__biharmonic` | +1.130 | [+0.984, +1.416] | **win** | 4/4 | 391/391 | +1.075 [+0.983, +1.443] |
| `pvs_closedloop__ayar_paper` vs `pvs_rows__ayar_paper` | -0.008 | [-0.041, +0.024] | **tie** | 2/4 | 183/391 | +0.008 [-0.029, +0.019] |
| `pvs_closedloop__ayar_paper` vs `pvs_shipped` | +1.202 | [+1.024, +1.451] | **win** | 4/4 | 383/391 | +1.176 [+1.011, +1.414] |
<!-- end:pairs_B50_psnr -->

### 4.2 `B50` — Whole-Image `full_PSNR` (dB, Ayar et al. 2025 Eq. 4)

<!-- replay:pairs_B50_full_psnr -->
| Comparison (`A vs B`, `development`) | Δ mean4 (dB) | 95% CI (4-seq boot) | Verdict | Seqs>0 | Frames>0 | Pooled Δ [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| `pvs_shipped` vs `uniform__ayar_paper` | +0.552 | [+0.254, +0.850] | **win** | 4/4 | 225/391 | +0.317 [+0.137, +0.848] |
| `pvs_shipped` vs `uniform__ayar_10recipe` | +1.117 | [+0.750, +1.350] | **win** | 4/4 | 336/391 | +1.247 [+0.906, +1.318] |
| `pvs_shipped` vs `uniform__biharmonic` | +2.247 | [+1.763, +2.653] | **win** | 4/4 | 367/391 | +2.321 [+2.107, +2.645] |
| `pvs_rows__ayar_paper` vs `pvs_shipped` | +1.210 | [+1.037, +1.438] | **win** | 4/4 | 387/391 | +1.168 [+1.040, +1.412] |
| `pvs_rows__ayar_10recipe` vs `pvs_shipped` | +0.641 | [+0.207, +1.074] | **win** | 3/4 | 305/391 | +0.477 [+0.227, +1.115] |
| `pvs_rows__ayar_paper` vs `pvs_rows__bridge_allobs` | +1.177 | [+1.012, +1.406] | **win** | 4/4 | 387/391 | +1.131 [+1.015, +1.379] |
| `pvs_rows__ayar_paper` vs `pvs_rows__biharmonic` | +1.145 | [+0.994, +1.288] | **win** | 4/4 | 386/391 | +1.153 [+0.989, +1.272] |
| `pvs_rows__ayar_paper` vs `uniform__ayar_paper` | +1.761 | [+1.391, +2.231] | **win** | 4/4 | 342/391 | +1.485 [+1.285, +2.248] |
| `pvs_rows__ayar_10recipe` vs `uniform__ayar_10recipe` | +1.758 | [+1.331, +2.322] | **win** | 4/4 | 359/391 | +1.724 [+1.291, +2.240] |
| `pvs_rows__biharmonic` vs `uniform__biharmonic` | +2.312 | [+1.831, +2.706] | **win** | 4/4 | 360/391 | +2.337 [+2.125, +2.725] |
| `uniform__ayar_paper` vs `uniform__biharmonic` | +1.695 | [+1.311, +2.080] | **win** | 4/4 | 389/391 | +2.005 [+1.360, +2.133] |
| `uniform__ayar_10recipe` vs `uniform__biharmonic` | +1.130 | [+0.984, +1.416] | **win** | 4/4 | 391/391 | +1.075 [+0.983, +1.443] |
| `pvs_closedloop__ayar_paper` vs `pvs_rows__ayar_paper` | -0.007 | [-0.035, +0.021] | **tie** | 2/4 | 182/391 | +0.010 [-0.028, +0.019] |
| `pvs_closedloop__ayar_paper` vs `pvs_shipped` | +1.203 | [+1.022, +1.447] | **win** | 4/4 | 382/391 | +1.178 [+1.012, +1.412] |
<!-- end:pairs_B50_full_psnr -->

### 4.3 `B25` — Missing-Pixel `PSNR` (dB)

<!-- replay:pairs_B25_psnr -->
| Comparison (`A vs B`, `development`) | Δ mean4 (dB) | 95% CI (4-seq boot) | Verdict | Seqs>0 | Frames>0 | Pooled Δ [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| `pvs_shipped` vs `uniform__ayar_paper` | +10.179 | [+7.477, +12.881] | **win** | 4/4 | 391/391 | +11.721 [+6.955, +12.766] |
| `pvs_shipped` vs `uniform__ayar_10recipe` | +0.029 | [-1.357, +1.416] | **tie** | 2/4 | 227/391 | +0.793 [-1.370, +1.347] |
| `pvs_shipped` vs `uniform__biharmonic` | +0.724 | [-0.368, +1.816] | **tie** | 2/4 | 251/391 | +1.358 [-0.308, +1.739] |
| `pvs_rows__ayar_paper` vs `pvs_shipped` | -16.487 | [-19.860, -12.736] | **loss** | 0/4 | 0/391 | -17.789 [-19.745, -12.360] |
| `pvs_rows__ayar_10recipe` vs `pvs_shipped` | +0.045 | [-0.995, +1.084] | **tie** | 2/4 | 133/391 | -0.617 [-0.954, +1.109] |
| `pvs_rows__ayar_paper` vs `pvs_rows__bridge_allobs` | -16.525 | [-19.837, -12.822] | **loss** | 0/4 | 0/391 | -17.833 [-19.722, -12.442] |
| `pvs_rows__ayar_paper` vs `pvs_rows__biharmonic` | -16.662 | [-20.073, -13.056] | **loss** | 0/4 | 0/391 | -17.638 [-19.962, -12.845] |
| `pvs_rows__ayar_paper` vs `uniform__ayar_paper` | -6.308 | [-7.535, -5.288] | **loss** | 0/4 | 0/391 | -6.068 [-7.656, -5.405] |
| `pvs_rows__ayar_10recipe` vs `uniform__ayar_10recipe` | +0.074 | [-0.273, +0.439] | **tie** | 2/4 | 204/391 | +0.177 [-0.261, +0.483] |
| `pvs_rows__biharmonic` vs `uniform__biharmonic` | +0.900 | [+0.084, +1.728] | **win** | 3/4 | 275/391 | +1.207 [+0.178, +1.818] |
| `uniform__ayar_paper` vs `uniform__biharmonic` | -9.455 | [-11.064, -7.342] | **loss** | 0/4 | 0/391 | -10.363 [-11.027, -7.262] |
| `uniform__ayar_10recipe` vs `uniform__biharmonic` | +0.695 | [+0.401, +1.028] | **win** | 4/4 | 267/391 | +0.565 [+0.424, +1.062] |
| `pvs_closedloop__ayar_paper` vs `pvs_rows__ayar_paper` | +1.519 | [+1.021, +2.017] | **win** | 4/4 | 328/391 | +1.387 [+1.096, +1.982] |
| `pvs_closedloop__ayar_paper` vs `pvs_shipped` | -14.968 | [-18.204, -11.731] | **loss** | 0/4 | 0/391 | -16.402 [-17.935, -11.188] |
<!-- end:pairs_B25_psnr -->

### 4.4 `B25` — Whole-Image `full_PSNR` (dB, Ayar et al. 2025 Eq. 4)

<!-- replay:pairs_B25_full_psnr -->
| Comparison (`A vs B`, `development`) | Δ mean4 (dB) | 95% CI (4-seq boot) | Verdict | Seqs>0 | Frames>0 | Pooled Δ [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| `pvs_shipped` vs `uniform__ayar_paper` | +10.165 | [+7.472, +12.859] | **win** | 4/4 | 391/391 | +11.702 [+6.948, +12.746] |
| `pvs_shipped` vs `uniform__ayar_10recipe` | +0.016 | [-1.362, +1.394] | **tie** | 2/4 | 224/391 | +0.774 [-1.377, +1.325] |
| `pvs_shipped` vs `uniform__biharmonic` | +0.711 | [-0.373, +1.794] | **tie** | 2/4 | 250/391 | +1.339 [-0.314, +1.719] |
| `pvs_rows__ayar_paper` vs `pvs_shipped` | -16.487 | [-19.860, -12.736] | **loss** | 0/4 | 0/391 | -17.789 [-19.745, -12.360] |
| `pvs_rows__ayar_10recipe` vs `pvs_shipped` | +0.045 | [-0.995, +1.084] | **tie** | 2/4 | 133/391 | -0.617 [-0.954, +1.109] |
| `pvs_rows__ayar_paper` vs `pvs_rows__bridge_allobs` | -16.525 | [-19.837, -12.822] | **loss** | 0/4 | 0/391 | -17.833 [-19.722, -12.442] |
| `pvs_rows__ayar_paper` vs `pvs_rows__biharmonic` | -16.662 | [-20.073, -13.056] | **loss** | 0/4 | 0/391 | -17.638 [-19.962, -12.845] |
| `pvs_rows__ayar_paper` vs `uniform__ayar_paper` | -6.321 | [-7.557, -5.296] | **loss** | 0/4 | 0/391 | -6.087 [-7.672, -5.412] |
| `pvs_rows__ayar_10recipe` vs `uniform__ayar_10recipe` | +0.061 | [-0.278, +0.419] | **tie** | 2/4 | 200/391 | +0.157 [-0.268, +0.463] |
| `pvs_rows__biharmonic` vs `uniform__biharmonic` | +0.886 | [+0.080, +1.709] | **win** | 3/4 | 274/391 | +1.188 [+0.171, +1.798] |
| `uniform__ayar_paper` vs `uniform__biharmonic` | -9.455 | [-11.064, -7.342] | **loss** | 0/4 | 0/391 | -10.363 [-11.027, -7.262] |
| `uniform__ayar_10recipe` vs `uniform__biharmonic` | +0.695 | [+0.401, +1.028] | **win** | 4/4 | 267/391 | +0.565 [+0.424, +1.062] |
| `pvs_closedloop__ayar_paper` vs `pvs_rows__ayar_paper` | +1.500 | [+1.005, +1.993] | **win** | 4/4 | 329/391 | +1.377 [+1.074, +1.963] |
| `pvs_closedloop__ayar_paper` vs `pvs_shipped` | -14.987 | [-18.213, -11.761] | **loss** | 0/4 | 0/391 | -16.411 [-17.942, -11.216] |
<!-- end:pairs_B25_full_psnr -->

## 5. Per-Method Configuration & Equal-Footing Table

<!-- replay:config_table -->
| Arm | Budget | Row Choice | Filler | Initialisation | Training Augmentation | Median Wall-Clock (B50 / B25) | Source (`file:line`) |
|---|---|---|---|---|---|---|---|
| `pvs_shipped` | 50% / 25% HW time (`T=100 / 50`) | PVS adaptive (`RasterPVS`, LOSO `kappa/tau`, ~5% audit lines) | PVS audit-selected spatial/temporal-fused bridge (audit withheld) | n/a (untrained) | n/a (untrained; LOSO `kappa, tau` on 3 other seqs) | plan 5.6 ms; fill 42.6 / 37.1 ms (CPU) | `pvs_hw/pvs.py:274` |
| `pvs_spatial` | 50% / 25% HW time (`T=100 / 50`) | PVS adaptive (`RasterPVS`, `mode=spatial`, ~5% audit lines) | PVS spatial bridge only (audit withheld) | n/a (untrained) | n/a (untrained; LOSO `kappa, tau` on 3 other seqs) | fill 17.0 / 14.0 ms (CPU) | `pvs_hw/pvs.py:274` |
| `pvs_rows__bridge_allobs` | 50% / 25% HW time (`T=100 / 50`) | Exact `pvs_shipped` masks (`rec.mask`) | PVS spatial bridge seeing ALL `~rec.mask` (incl. audit) | n/a (untrained) | n/a (untrained; isolates ~5% audit withholding) | fill 13.9 / 11.6 ms (CPU) | `pvs_hw/pvs.py:274` |
| `pvs_rows__biharmonic` | 50% / 25% HW time (`T=100 / 50`) | Exact `pvs_shipped` masks (`rec.mask`) | `biharmonic_2d` (physical `[0,65535]` clip) | n/a (untrained) | n/a (untrained `skimage` PDE) | fill 98.4 / 264.6 ms (1 CPU core) | `side_102b/models_102b.py:107-116` |
| `pvs_rows__ayar_paper` | 50% / 25% HW time (`T=100 / 50`) | Exact `pvs_shipped` masks (`rec.mask`) | `ayar2025_pcnn_paper` (frozen row a, 3.87M params, fp32) | From scratch (Glorot-uniform, seed 102) | No flips; random `192x288` crop on `200x300` (full if ÷8); fresh 30–35% row mask (`<=3` consec) redrawn/step (1,500 s/fold, 80/20 inner val) | fill 5.4 / 5.3 ms (GPU) | `model_ayar_faithful.py:56-60`; `train_ayar_faithful.py:21,57,70-92,172-178,475` |
| `pvs_rows__ayar_10recipe` | 50% / 25% HW time (`T=100 / 50`) | Exact `pvs_shipped` masks (`rec.mask`) | `ayar2025_pcnn_10recipe` (frozen row b, 3.87M params, fp32) | From scratch (Glorot-uniform, seed 102) | No flips; random `192x288` crop on `200x300` (full if ÷8); 10 fixed official-recipe masks/img (no redraw) (300 s/fold, full train fold) | fill 5.4 / 5.2 ms (GPU) | `model_ayar_faithful.py:56-60`; `train_ayar_faithful.py:21,57,123-132,186,194-200,475` |
| `pvs_closedloop__ayar_paper` | 50% / 25% HW time (`T=100 / 50`) | Closed-loop `RasterPVS` using Ayar row a recon as `prior` | `ayar2025_pcnn_paper` (frozen row a, OOF) | From scratch (Glorot-uniform, seed 102) | No flips; random `192x288` crop on `200x300` (full if ÷8); fresh 30–35% row mask (`<=3` consec) redrawn/step (+ LOSO `kappa, tau`) | plan 6.2 ms; fill 5.7 / 5.7 ms (GPU) | `model_ayar_faithful.py:56-60`; `train_ayar_faithful.py:21,57,70-92,172-178,475` |
| `uniform__bridge` | 50% / 25% HW time (`T=100 / 50`) | Equal-time `RasterUniform` (93 / 43 lines) | PVS spatial bridge | n/a (untrained) | n/a (untrained) | fill 15.1 / 12.9 ms (CPU) | `pvs_hw/pvs.py:274` |
| `uniform__biharmonic` | 50% / 25% HW time (`T=100 / 50`) | Exact `RasterUniform` masks (93 / 43 lines) | `biharmonic_2d` (physical `[0,65535]` clip) | n/a (untrained) | n/a (untrained `skimage` PDE) | fill 226.6 / 521.9 ms (1 CPU core) | `side_102b/models_102b.py:107-116` |
| `uniform__ayar_paper` | 50% / 25% HW time (`T=100 / 50`) | Exact `RasterUniform` masks (93 / 43 lines) | `ayar2025_pcnn_paper` (frozen row a, OOF) | From scratch (Glorot-uniform, seed 102) | No flips; random `192x288` crop on `200x300` (full if ÷8); fresh 30–35% row mask (`<=3` consec) redrawn/step (1,500 s/fold) | fill 5.4 / 5.3 ms (GPU) | `model_ayar_faithful.py:56-60`; `train_ayar_faithful.py:21,57,70-92,172-178,475` |
| `uniform__ayar_10recipe` | 50% / 25% HW time (`T=100 / 50`) | Exact `RasterUniform` masks (93 / 43 lines) | `ayar2025_pcnn_10recipe` (frozen row b, OOF) | From scratch (Glorot-uniform, seed 102) | No flips; random `192x288` crop on `200x300` (full if ÷8); 10 fixed official-recipe masks/img (no redraw) (300 s/fold) | fill 5.4 / 5.3 ms (GPU) | `model_ayar_faithful.py:56-60`; `train_ayar_faithful.py:21,57,123-132,186,194-200,475` |
| `org_default__*` (secondary) | Fixed 50% / 25% lines (`k_y=k_s=0`, **NOT** equal HW time) | `scar.py` `undersampled_2x` (100 lines, `T=106.0`) / `undersampled_4x` (50 lines, `T=56.5`) | `biharmonic` / `ayar_paper` / `ayar_10recipe` | n/a (bih) / From scratch (Ayar, seed 102) | Same frozen row a/b checkpoints / untrained biharmonic | Same per-frame filler latencies as above | `model_ayar_faithful.py:56-60`; `train_ayar_faithful.py:21,57,172-200` |
<!-- end:config_table -->

**Equal-footing disclosures:**
- **Frozen weights (no retraining):** `ayar2025_pcnn_paper` (row a, 1,500 s/fold, paper random 30–35% row masks `<= 3` consecutive) and `ayar2025_pcnn_10recipe` (row b, 300 s/fold, 10 official recipes) are evaluated strictly out-of-fold (`seq_2020_06_04` and `seq_2020_06_05` → fold 0; `seq_2020_06_09_11` → fold 1; `seq_2020_06_16_17` → fold 2). Note that row a did not reach the ±1% validation-loss plateau in `RESULTS_AYAR_FAITHFUL.md` §5, and B25 (`~78.5%` missing rows, gaps up to 7 consecutive rows on PVS) lies above Ayar et al.'s 63% segmented-regression break point.
<!-- replay:b25_gap_note -->
- **Why `ayar2025_pcnn_paper` (row a) collapses at `B25` despite `hole_mask0_px = 0`:** row a was trained exclusively on random 30–35% row masks capped at `<= 3` consecutive masked rows (`RESULTS_AYAR_FAITHFUL.md` §6). On `org_default__ayar_paper` (`undersampled_4x`, 50 lines, every interior gap = 3 consecutive masked rows), row a reaches **41.441 dB** missing / **42.690 dB** full. Under equal-hardware-time `B25` (`T = 50.0`, `k_y = 0.01`, `k_s = 0.05`), `RasterUniform` drops to 43 lines (31 of 42 gaps are 4 consecutive masked rows) and row a drops to **29.261 dB**; `RasterPVS` (`dy_max = 8`, gaps up to 7 consecutive masked rows) drops row a to **22.953 dB**. By contrast, `ayar2025_pcnn_10recipe` (row b, same architecture/loss trained on multi-recipe masks including larger holes) does not collapse (**39.410 dB** uniform, **39.484 dB** PVS rows), and untrained `pvs_rows__biharmonic` achieves **39.615 dB**.
<!-- end:b25_gap_note -->
- **Audit-row isolation:** `pvs_shipped` and `pvs_spatial` withhold ~5% audit rows (`5` lines at B50, `2` lines at B25) from their own filler for online conformal UQ and mode selection, then paste measured audit rows back into the output. `pvs_rows__bridge_allobs` removes that withholding so `pvs_rows__ayar_paper` vs `pvs_rows__bridge_allobs` compares fillers on the exact same observed-row input `~rec.mask`.
- **Temporal information:** `pvs_shipped` uses the previous frame both to choose scan lines and (when selected by audit) in temporal-fused fill; `pvs_spatial`, `pvs_rows__*`, and `pvs_closedloop__ayar_paper` use the previous frame only to choose scan lines and reconstruct each frame from single-frame measurements; `uniform__*` and `org_default__*` use no temporal information.
- **Wall-clock readings:** Measured on a shared remote GPU host (not isolated benchmarks); Ayar runs in fp32 on GPU, biharmonic runs on 1 CPU core per frame, and PVS bridge runs on 1 CPU core per frame.

## 6. Secondary References (`development`)

### 6.1 Organizer-Default Fixed-Line-Count Masks (`undersampled_2x` / `undersampled_4x`, 391 Frames)

These masks correspond to zero skip overhead (`k_y = k_s = 0`) and **exceed** `pvs_hw`'s equal-hardware-time budget (`106.0 > 100.0` at 2x; `56.5 > 50.0` at 4x). `undersampled_2x` masks row 0, so both all-missing and `nr0` (row-0-excluded) columns are reported.

<!-- replay:org_default -->
| Recipe (fixed line count, `k_y=k_s=0`) | Arm (`development`) | Lines | HW Time / Budget | PSNR all / nr0 (dB) | full_PSNR all / nr0 (dB) | SSIM all / nr0 | Fill med ms |
|---|---|---:|---:|---:|---:|---:|---:|
| B50 (`undersampled_2x`) | `org_default__biharmonic` | 100 | 105.94 / 100.0 | 39.045 / 41.986 | 42.056 / 42.056 | 0.9892 / 0.9906 | 180.3 |
| B50 (`undersampled_2x`) | `org_default__ayar_paper` | 100 | 105.94 / 100.0 | 39.500 / 42.785 | 42.511 / 42.511 | 0.9902 / 0.9917 | 5.4 |
| B50 (`undersampled_2x`) | `org_default__ayar_10recipe` | 100 | 105.94 / 100.0 | 39.362 / 42.525 | 42.372 / 42.372 | 0.9899 / 0.9913 | 5.4 |
| B25 (`undersampled_4x`) | `org_default__biharmonic` | 50 | 56.37 / 50.0 | 39.229 / 39.229 | 40.479 / 40.479 | 0.9793 / 0.9793 | 437.2 |
| B25 (`undersampled_4x`) | `org_default__ayar_paper` | 50 | 56.37 / 50.0 | 41.441 / 41.441 | 42.690 / 42.690 | 0.9839 / 0.9839 | 5.3 |
| B25 (`undersampled_4x`) | `org_default__ayar_10recipe` | 50 | 56.37 / 50.0 | 41.178 / 41.178 | 42.428 / 42.428 | 0.9830 / 0.9830 | 5.4 |
<!-- end:org_default -->

### 6.2 Stale-Prior Stress Set (3 Untimestamped Sequences, 153 Frames, Equal Hardware Time)

Consecutive files have uncorrelated/stale priors (including native `256×256` `seq_gwy_xx_256`). Frozen Ayar checkpoints remain strictly out-of-fold (`seq_gwy_0xx_2` → fold 0; `seq_gwy_xx_256` → fold 1; `seq_gwy_0xx_1` → fold 2).

#### `B50` Stale-Prior Stress

<!-- replay:stale_B50 -->
| Arm (`development`, stale-prior) | PSNR mean3 (dB) | full_PSNR mean3 (dB) | SSIM mean3 | `seq_gwy_0xx_1` (80) | `seq_gwy_0xx_2` (46) | `seq_gwy_xx_256` (27, 256²) |
|---|---:|---:|---:|---:|---:|---:|
| `pvs_shipped` | 37.706 | 40.318 | 0.9779 | 39.535 | 33.821 | 39.762 |
| `pvs_rows__bridge_allobs` | 37.744 | 40.356 | 0.9782 | 39.568 | 33.871 | 39.794 |
| `pvs_rows__biharmonic` | 37.912 | 40.524 | 0.9792 | 39.583 | 34.057 | 40.097 |
| `pvs_rows__ayar_paper` | 38.676 | 41.288 | 0.9817 | 40.452 | 34.942 | 40.634 |
| `pvs_rows__ayar_10recipe` | 38.007 | 40.618 | 0.9782 | 39.662 | 34.097 | 40.261 |
| `uniform__bridge` | 36.245 | 38.971 | 0.9845 | 37.466 | 33.675 | 37.592 |
| `uniform__biharmonic` | 36.381 | 39.107 | 0.9849 | 37.589 | 33.747 | 37.805 |
| `uniform__ayar_paper` | 37.605 | 40.331 | 0.9868 | 39.214 | 35.036 | 38.564 |
| `uniform__ayar_10recipe` | 36.874 | 39.600 | 0.9844 | 38.242 | 34.364 | 38.015 |
<!-- end:stale_B50 -->

#### `B25` Stale-Prior Stress

<!-- replay:stale_B25 -->
| Arm (`development`, stale-prior) | PSNR mean3 (dB) | full_PSNR mean3 (dB) | SSIM mean3 | `seq_gwy_0xx_1` (80) | `seq_gwy_0xx_2` (46) | `seq_gwy_xx_256` (27, 256²) |
|---|---:|---:|---:|---:|---:|---:|
| `pvs_shipped` | 33.745 | 34.785 | 0.9468 | 35.573 | 30.615 | 35.048 |
| `pvs_rows__bridge_allobs` | 33.825 | 34.865 | 0.9475 | 35.624 | 30.669 | 35.181 |
| `pvs_rows__biharmonic` | 33.908 | 34.948 | 0.9491 | 35.409 | 30.797 | 35.516 |
| `pvs_rows__ayar_paper` | 17.037 | 18.077 | 0.4185 | 19.578 | 10.962 | 20.572 |
| `pvs_rows__ayar_10recipe` | 33.749 | 34.789 | 0.9394 | 35.504 | 30.134 | 35.608 |
| `uniform__bridge` | 33.289 | 34.340 | 0.9579 | 34.700 | 30.231 | 34.936 |
| `uniform__biharmonic` | 33.475 | 34.526 | 0.9592 | 34.906 | 30.226 | 35.295 |
| `uniform__ayar_paper` | 22.933 | 23.984 | 0.6388 | 25.493 | 17.420 | 25.887 |
| `uniform__ayar_10recipe` | 33.009 | 34.060 | 0.9431 | 33.669 | 29.989 | 35.368 |
<!-- end:stale_B25 -->

## 7. Verification, Anchor & Replay

<!-- replay:checks -->
- **PVS anchor check vs `pvs_hw/results/loso_per_frame.csv.gz`**: PASS (`1564` frame-runs matched; max `|dPSNR| = 0.00e+00` dB, max `|dfull_PSNR| = 0.00e+00` dB).
- **Unmodified organizer `evaluate.py` stdout check**: PASS (`52` sections parsed from `results/evaluate_stdout.txt`, 0 skipped rows, all pooled PSNR and full_PSNR matched within rounding).
- **Hardware compliance**: 0 budget overshoots across all `11356` equal-hardware-time frame-runs; `hole_mask0_px = 0` across every Ayar arm.
- **Forced-failure checks (`results/forced_failure.json`)**: `7/7` PASS (all-masked, NaN, zero-variance inputs raised `ValueError`; over-budget raster schedule raised `ScanViolation`).
- **Runtime & GPU memory (remote GPU host, `NVIDIA GeForce RTX 3090`)**: total elapsed `387.83 s`, peak GPU allocated `309.4 MB` (`< 8,000 MB` limit).
<!-- end:checks -->

## 8. Pre-Registered Domain-Routed Filler Follow-Up (`PREREG_ROUTED.md`, `development`)

Pre-registered in [`PREREG_ROUTED.md`](PREREG_ROUTED.md) (committed at `f5f21a3` before scoring): `pvs_rows__ayar_paper_routed_bih` routes missing-row runs of length `L <= 3` to frozen OOF `ayar2025_pcnn_paper` (threshold taken directly from Ayar et al. 2025 SI Table S2 and `side_102b/ayar_faithful/train_ayar_faithful.py:70-92` `paper_row_mask(..., max_run=3)`, zero tuning on these 4 sequences) and wide runs `L >= 4` to `biharmonic_2d` (Stage-1 fallback before Stage-2 Ayar on `mask_narrow` only). Same 4 timestamped sequences (391 frames), budgets (`B50`, `B25`), unmodified `evaluate.py`, and paired 4-sequence bootstrap (`10,000` resamples, seed `20261217`; `N_seq = 4` small-cluster disclosure applies).

### 8.1 Pre-Registered Keep Bar Verdict

<!-- replay:routed_keep_bar -->
- **Pre-registered Keep Bar (`PREREG_ROUTED.md` §4.1, `development`):** **`PASS (MET AT BOTH BUDGETS)`** (requires 95% 4-sequence bootstrap CI lower bound `> 0` for `pvs_rows__ayar_paper_routed_bih - pvs_shipped` on missing-pixel `PSNR` at both `B50` and `B25`).
  - **`B50` (`T=100.0`):** `ΔPSNR = +1.210 dB`, 95% 4-seq CI `[+1.037, +1.438]` → **PASS** (`4/4` seqs, `387/391` frames; pooled `+1.168 [+1.040, +1.412]`; `Δfull_PSNR = +1.210 [+1.037, +1.438]`).
  - **`B25` (`T=50.0`):** `ΔPSNR = +0.394 dB`, 95% 4-seq CI `[+0.074, +0.703]` → **PASS** (`3/4` seqs, `306/391` frames; pooled `+0.096 [-0.070, +0.746]`; `Δfull_PSNR = +0.394 [+0.074, +0.703]`).
  - **B25 per-sequence `ΔPSNR` (`routed - pvs_shipped`):** `seq_2020_06_04` `+0.828 dB`, `seq_2020_06_05` `+0.578 dB`, `seq_2020_06_09_11` `-0.094 dB`, `seq_2020_06_16_17` `+0.264 dB`.
<!-- end:routed_keep_bar -->

### 8.2 Routed Arm vs PVS-Row Baselines (`B50` & `B25`, `development`)

#### `B50` (`T = 100.0`, `dy_max = 4`)

<!-- replay:routed_summary_B50 -->
| Arm (`development`, identical PVS rows) | PSNR mean4 | PSNR pool391 | full_PSNR mean4 | full_PSNR pool391 | SSIM mean4 | Wide (L>=4)% | Narrow (L<=3)% | No-sup px | Fill med ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pvs_rows__ayar_paper_routed_bih` | 44.452 | 43.798 | 47.068 | 46.397 | 0.9907 | 0.00% | 54.98% | 0 | 22.1 |
| `pvs_shipped` | 43.242 | 42.630 | 45.858 | 45.229 | 0.9884 | n/a | n/a | 0 | 42.6 |
| `pvs_rows__ayar_paper` | 44.452 | 43.798 | 47.068 | 46.397 | 0.9907 | n/a | n/a | 0 | 5.4 |
| `pvs_rows__ayar_10recipe` | 43.883 | 43.107 | 46.499 | 45.706 | 0.9898 | n/a | n/a | 0 | 5.4 |
| `pvs_rows__biharmonic` | 43.307 | 42.645 | 45.923 | 45.244 | 0.9887 | n/a | n/a | 0 | 98.4 |
| `pvs_rows__bridge_allobs` | 43.275 | 42.666 | 45.891 | 45.266 | 0.9885 | n/a | n/a | 0 | 13.9 |
<!-- end:routed_summary_B50 -->

#### `B25` (`T = 50.0`, `dy_max = 8`)

<!-- replay:routed_summary_B25 -->
| Arm (`development`, identical PVS rows) | PSNR mean4 | PSNR pool391 | full_PSNR mean4 | full_PSNR pool391 | SSIM mean4 | Wide (L>=4)% | Narrow (L<=3)% | No-sup px | Fill med ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pvs_rows__ayar_paper_routed_bih` | 39.833 | 39.153 | 40.871 | 40.185 | 0.9700 | 70.86% | 7.99% | 0 | 416.2 |
| `pvs_shipped` | 39.440 | 39.057 | 40.477 | 40.089 | 0.9700 | n/a | n/a | 0 | 37.1 |
| `pvs_rows__ayar_paper` | 22.953 | 21.268 | 23.991 | 22.300 | 0.6432 | n/a | n/a | 0 | 5.3 |
| `pvs_rows__ayar_10recipe` | 39.484 | 38.440 | 40.522 | 39.472 | 0.9693 | n/a | n/a | 0 | 5.2 |
| `pvs_rows__biharmonic` | 39.615 | 38.906 | 40.653 | 39.938 | 0.9695 | n/a | n/a | 0 | 264.6 |
| `pvs_rows__bridge_allobs` | 39.478 | 39.102 | 40.516 | 40.134 | 0.9702 | n/a | n/a | 0 | 11.6 |
<!-- end:routed_summary_B25 -->

### 8.3 Per-Sequence Means (`PSNR` missing / `full_PSNR` whole-image, dB, `development`)

#### `B50` Per-Sequence

<!-- replay:routed_per_seq_B50 -->
| Arm (`development`) | `seq_2020_06_04` (43) miss / full | `seq_2020_06_05` (21) miss / full | `seq_2020_06_09_11` (270) miss / full | `seq_2020_06_16_17` (57) miss / full |
|---|---:|---:|---:|---:|
| `pvs_rows__ayar_paper_routed_bih` | 43.932 / 46.555 | 40.582 / 43.247 | 42.563 / 45.157 | 50.731 / 53.311 |
| `pvs_shipped` | 42.397 / 45.020 | 39.421 / 42.087 | 41.416 / 44.011 | 49.735 / 52.315 |
| `pvs_rows__ayar_paper` | 43.932 / 46.555 | 40.582 / 43.247 | 42.563 / 45.157 | 50.731 / 53.311 |
| `pvs_rows__ayar_10recipe` | 43.589 / 46.213 | 40.377 / 43.043 | 41.846 / 44.441 | 49.720 / 52.300 |
| `pvs_rows__biharmonic` | 42.593 / 45.216 | 39.447 / 42.112 | 41.392 / 43.986 | 49.796 / 52.376 |
| `pvs_rows__bridge_allobs` | 42.425 / 45.049 | 39.463 / 42.128 | 41.457 / 44.052 | 49.755 / 52.335 |
<!-- end:routed_per_seq_B50 -->

#### `B25` Per-Sequence

<!-- replay:routed_per_seq_B25 -->
| Arm (`development`) | `seq_2020_06_04` (43) miss / full | `seq_2020_06_05` (21) miss / full | `seq_2020_06_09_11` (270) miss / full | `seq_2020_06_16_17` (57) miss / full |
|---|---:|---:|---:|---:|
| `pvs_rows__ayar_paper_routed_bih` | 38.304 / 39.345 | 36.312 / 37.365 | 37.888 / 38.918 | 46.828 / 47.857 |
| `pvs_shipped` | 37.477 / 38.517 | 35.734 / 36.787 | 37.982 / 39.012 | 46.565 / 47.593 |
| `pvs_rows__ayar_paper` | 26.603 / 27.644 | 20.331 / 21.384 | 19.657 / 20.687 | 25.220 / 26.248 |
| `pvs_rows__ayar_10recipe` | 38.634 / 39.674 | 36.745 / 37.798 | 37.049 / 38.079 | 45.508 / 46.537 |
| `pvs_rows__biharmonic` | 38.026 / 39.066 | 36.091 / 37.143 | 37.614 / 38.644 | 46.731 / 47.759 |
| `pvs_rows__bridge_allobs` | 37.572 / 38.613 | 35.791 / 36.844 | 38.039 / 39.068 | 46.512 / 47.540 |
<!-- end:routed_per_seq_B25 -->

### 8.4 Pre-Registered Pairwise 4-Sequence Bootstrap Comparisons (`development`)

#### `B50` — Missing-Pixel `PSNR` (dB)

<!-- replay:routed_pairs_B50_psnr -->
| Comparison (`A vs B`, `development`) | Δ mean4 (dB) | 95% CI (4-seq boot) | Verdict | Seqs>0 | Frames>0 | Pooled Δ [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| `pvs_rows__ayar_paper_routed_bih` vs `pvs_shipped` | +1.210 | [+1.037, +1.438] | **win** | 4/4 | 387/391 | +1.168 [+1.040, +1.412] |
| `pvs_rows__ayar_paper_routed_bih` vs `pvs_rows__ayar_paper` | +0.000 | [+0.000, +0.000] | **tie** | 0/4 | 0/391 | +0.000 [+0.000, +0.000] |
| `pvs_rows__ayar_paper_routed_bih` vs `pvs_rows__ayar_10recipe` | +0.569 | [+0.274, +0.864] | **win** | 4/4 | 370/391 | +0.691 [+0.297, +0.877] |
| `pvs_rows__ayar_paper_routed_bih` vs `pvs_rows__biharmonic` | +1.145 | [+0.994, +1.288] | **win** | 4/4 | 386/391 | +1.153 [+0.989, +1.272] |
| `pvs_rows__ayar_paper_routed_bih` vs `pvs_rows__bridge_allobs` | +1.177 | [+1.012, +1.406] | **win** | 4/4 | 387/391 | +1.131 [+1.015, +1.379] |
<!-- end:routed_pairs_B50_psnr -->

#### `B50` — Whole-Image `full_PSNR` (dB)

<!-- replay:routed_pairs_B50_full_psnr -->
| Comparison (`A vs B`, `development`) | Δ mean4 (dB) | 95% CI (4-seq boot) | Verdict | Seqs>0 | Frames>0 | Pooled Δ [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| `pvs_rows__ayar_paper_routed_bih` vs `pvs_shipped` | +1.210 | [+1.037, +1.438] | **win** | 4/4 | 387/391 | +1.168 [+1.040, +1.412] |
| `pvs_rows__ayar_paper_routed_bih` vs `pvs_rows__ayar_paper` | +0.000 | [+0.000, +0.000] | **tie** | 0/4 | 0/391 | +0.000 [+0.000, +0.000] |
| `pvs_rows__ayar_paper_routed_bih` vs `pvs_rows__ayar_10recipe` | +0.569 | [+0.274, +0.864] | **win** | 4/4 | 370/391 | +0.691 [+0.297, +0.877] |
| `pvs_rows__ayar_paper_routed_bih` vs `pvs_rows__biharmonic` | +1.145 | [+0.994, +1.288] | **win** | 4/4 | 386/391 | +1.153 [+0.989, +1.272] |
| `pvs_rows__ayar_paper_routed_bih` vs `pvs_rows__bridge_allobs` | +1.177 | [+1.012, +1.406] | **win** | 4/4 | 387/391 | +1.131 [+1.015, +1.379] |
<!-- end:routed_pairs_B50_full_psnr -->

#### `B25` — Missing-Pixel `PSNR` (dB)

<!-- replay:routed_pairs_B25_psnr -->
| Comparison (`A vs B`, `development`) | Δ mean4 (dB) | 95% CI (4-seq boot) | Verdict | Seqs>0 | Frames>0 | Pooled Δ [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| `pvs_rows__ayar_paper_routed_bih` vs `pvs_shipped` | +0.394 | [+0.074, +0.703] | **win** | 3/4 | 306/391 | +0.096 [-0.070, +0.746] |
| `pvs_rows__ayar_paper_routed_bih` vs `pvs_rows__ayar_paper` | +16.880 | [+13.334, +20.202] | **win** | 4/4 | 391/391 | +17.884 [+13.105, +20.093] |
| `pvs_rows__ayar_paper_routed_bih` vs `pvs_rows__ayar_10recipe` | +0.349 | [-0.381, +1.080] | **tie** | 2/4 | 279/391 | +0.712 [-0.363, +1.026] |
| `pvs_rows__ayar_paper_routed_bih` vs `pvs_rows__biharmonic` | +0.218 | [+0.142, +0.277] | **win** | 4/4 | 360/391 | +0.246 [+0.131, +0.275] |
| `pvs_rows__ayar_paper_routed_bih` vs `pvs_rows__bridge_allobs` | +0.355 | [+0.018, +0.628] | **win** | 3/4 | 311/391 | +0.051 [-0.120, +0.663] |
<!-- end:routed_pairs_B25_psnr -->

#### `B25` — Whole-Image `full_PSNR` (dB)

<!-- replay:routed_pairs_B25_full_psnr -->
| Comparison (`A vs B`, `development`) | Δ mean4 (dB) | 95% CI (4-seq boot) | Verdict | Seqs>0 | Frames>0 | Pooled Δ [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| `pvs_rows__ayar_paper_routed_bih` vs `pvs_shipped` | +0.394 | [+0.074, +0.703] | **win** | 3/4 | 306/391 | +0.096 [-0.070, +0.746] |
| `pvs_rows__ayar_paper_routed_bih` vs `pvs_rows__ayar_paper` | +16.880 | [+13.334, +20.202] | **win** | 4/4 | 391/391 | +17.884 [+13.105, +20.093] |
| `pvs_rows__ayar_paper_routed_bih` vs `pvs_rows__ayar_10recipe` | +0.349 | [-0.381, +1.080] | **tie** | 2/4 | 279/391 | +0.712 [-0.363, +1.026] |
| `pvs_rows__ayar_paper_routed_bih` vs `pvs_rows__biharmonic` | +0.218 | [+0.142, +0.277] | **win** | 4/4 | 361/391 | +0.246 [+0.131, +0.275] |
| `pvs_rows__ayar_paper_routed_bih` vs `pvs_rows__bridge_allobs` | +0.355 | [+0.018, +0.628] | **win** | 3/4 | 311/391 | +0.051 [-0.120, +0.663] |
<!-- end:routed_pairs_B25_full_psnr -->

### 8.5 Stale-Prior Stress Check (3 Untimestamped Sequences, 153 Frames, `development`)

<!-- replay:routed_stale -->
| Budget | Arm (`development`, stale-prior) | PSNR mean3 | full_PSNR mean3 | SSIM mean3 | `seq_gwy_0xx_1` (80) | `seq_gwy_0xx_2` (46) | `seq_gwy_xx_256` (27, 256²) |
|---|---|---:|---:|---:|---:|---:|---:|
| B50 | `pvs_rows__ayar_paper_routed_bih` | 38.676 | 41.288 | 0.9817 | 40.452 | 34.942 | 40.634 |
| B50 | `pvs_shipped` | 37.706 | 40.318 | 0.9779 | 39.535 | 33.821 | 39.762 |
| B50 | `pvs_rows__ayar_paper` | 38.676 | 41.288 | 0.9817 | 40.452 | 34.942 | 40.634 |
| B50 | `pvs_rows__ayar_10recipe` | 38.007 | 40.618 | 0.9782 | 39.662 | 34.097 | 40.261 |
| B50 | `pvs_rows__biharmonic` | 37.912 | 40.524 | 0.9792 | 39.583 | 34.057 | 40.097 |
| B50 | `pvs_rows__bridge_allobs` | 37.744 | 40.356 | 0.9782 | 39.568 | 33.871 | 39.794 |
| B25 | `pvs_rows__ayar_paper_routed_bih` | 34.087 | 35.127 | 0.9496 | 35.674 | 30.885 | 35.702 |
| B25 | `pvs_shipped` | 33.745 | 34.785 | 0.9468 | 35.573 | 30.615 | 35.048 |
| B25 | `pvs_rows__ayar_paper` | 17.037 | 18.077 | 0.4185 | 19.578 | 10.962 | 20.572 |
| B25 | `pvs_rows__ayar_10recipe` | 33.749 | 34.789 | 0.9394 | 35.504 | 30.134 | 35.608 |
| B25 | `pvs_rows__biharmonic` | 33.908 | 34.948 | 0.9491 | 35.409 | 30.797 | 35.516 |
| B25 | `pvs_rows__bridge_allobs` | 33.825 | 34.865 | 0.9475 | 35.624 | 30.669 | 35.181 |
<!-- end:routed_stale -->

### 8.6 Routed Arm Config, Wall-Clock & Verification

<!-- replay:routed_checks -->
- **Config & wall-clock:** `pvs_rows__ayar_paper_routed_bih` uses `MAX_RUN = 3` (`train_ayar_faithful.py:70-92` / Ayar et al. 2025 SI Table S2; 0 tuning on these 4 sequences), Stage-1 `biharmonic_2d` (untrained, `models_102b.py:107-116`) for `L >= 4`, Stage-2 frozen OOF `ayar2025_pcnn_paper` (from scratch, Glorot-uniform seed 102, `model_ayar_faithful.py:56-60`; no flips, random `192x288` crop only on `200x300` frames, fresh 30–35% row mask `<=3` consec redrawn/step, `train_ayar_faithful.py:21,57,70-92,172-178`) for `L <= 3`. Median fill latency: **`22.1 ms`** at `B50` (Stage-1 skipped, GPU only), **`416.2 ms`** at `B25` (Stage-1 biharmonic `391.4 ms` on 1 CPU core + Stage-2 Ayar `25.8 ms` on GPU).
- **Parity & forced-failure checks:** `782` primary + `306` stale rows matched `pvs_shipped` masks identically; B50 identity vs `pvs_rows__ayar_paper` `max|dPSNR| = 0.00e+00` dB (`wide_rows = 0` on 100% of B50 frames); `4/4` `routed_evaluate_stdout.txt` sections verified; `4/4` forced-failure checks PASS (incl. non-whole-row mask rejection); peak GPU `261.79 MB`, elapsed `162.96 s`.
<!-- end:routed_checks -->

Replay command (stdlib only, Python >= 3.9, no external packages):

```sh
env -i PATH=/usr/bin:/bin /usr/bin/python3 -O spikes/1.2-epfl-inpainting/side_102_pvs_vs_ayar/replay_pvs_vs_ayar.py
```
