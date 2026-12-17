# Organizer-Paper Method Rows: Ayar et al. (2025) Partial-CNN (K=3, 10 Official Recipes)

> Ported from branch `side-102-b-ayar-pconv` (`fb0f080`, logs `fedb82e`, code `a22c4e9`) onto `pvs-hw-102-ayar-rows` (base `cb5b308`) without the 1.2-B candidate method (`bih_drunet_10recipe`). All numbers below are **development** (offline K=3 out-of-fold benchmark; 0 blind server looks) and are a **team re-implementation of the paper's method**, not the paper's own reported numbers. Disclosed limits: `ayar2025_pcnn_paper` (row a) reached no validation plateau (0 of 3 folds within ±1%, §5); `ayar2025_pcnn_10recipe` (row b) used a hard 300 s wall-clock stop rule rather than a fixed-epoch or 30-step extrapolation stop (§6).

**What this is.** Ayar et al. (2025, *Small Methods* 9(12):e01080, DOI `10.1002/smtd.202501080`, PMC12716206) is the challenge host group's Partial-CNN for skipped SICM scan lines. No official code, weights, or 815-image training dataset were released. These two rows rebuild the network and loss from the paper (SI Fig. S2b, Eq. 1–3, Table S2) following the blueprint `research-ayar2025-pconv-blueprint` (2026-12-17). Every element stated in the paper is kept; every element left open is marked `[assumed]` in §6.

**Rows reported (next to the 5 existing `pvs_hw` K=3 fillers: `linear`, `biharmonic`, `kalman_rts`, `drunet_ft`, `pconv_k3`):**
- `ayar2025_pcnn_paper` (row a, no flips): **team re-implementation of organizer/host paper method (paper recipe, paper row masks, no flips)**. Trained from scratch on random full-row masks (30–35% of rows, at most 3 consecutive), hard stop at 1,500 s/fold incl. inner validation (`fb0f080` / `fedb82e`, log `ayar_faithful/results/ayar_faithful_per_case_paper.csv.gz`).
- `ayar2025_pcnn_paper_flips` (author network, trained with the same random flips as our filler; development, K=3): **equal-augmentation arm A1**. Same network, loss, scratch init hash (`f90feaf7…`), and exact per-fold optimizer steps (`10,449 / 12,199 / 11,937`) as row a, adding paired per-sample random horizontal and vertical flips (`p=0.5` each; `cc7c5ac`, logs `side_102_aug/aug_flips/aug_flips_per_case_10recipe.csv.gz` [primary `ungated` regime] and `side_102_aug/aug_flips/aug_flips_paperlike_per_case.csv.gz`).
- `ayar2025_pcnn_10recipe` (row b, no flips): **team re-implementation of organizer/host paper method (paper architecture and loss, 10-recipe masks, no flips)**. Same network and loss, trained from scratch on the 10 official-recipe masks, hard stop at 300 s/fold (`fb0f080` / `fedb82e`, log `ayar_faithful/results/ayar_faithful_per_case_10recipe.csv.gz`).
- `pconv_k3` (existing row): **team variant** (`PConvUNetUnc`, Kalman-RTS-conditioned, trained from scratch 12+3 epochs on row-skipping masks; `a8f8bbb`, log `pvs_hw/results/k3_10recipes_per_case.csv.gz`).

**Scoring & metrics (organizer missing-pixel headline + host-advised whole-image PSNR).** Exact same 5,900 cases as `pvs_hw/RESULTS.md` §5: unmodified organizer `scar.py` (SHA-256 `039e7e5a…`), 10 official recipes, `--seed 2026`, 590 images; frozen K=3 split `k3_split_manifest.json` (SHA-256 `84d127c3…`); out-of-fold models; unmodified `evaluate.py --manifest` (SHA-256 `817eb463…`). Both **missing-pixel PSNR** (organizer headline, computed over masked pixels only) and **whole-image PSNR** (`evaluate.py` `full_PSNR`, Eq. 4 of Ayar et al. 2025, added per host advice to verify measured pixels are not degraded) are reported. Every filler copies measured pixels back unchanged (`max |recon[~mask] - gt[~mask]| = 0.0` counts; verified by code and algebraically across all 41,300 ungated + 41,300 gated rows via `full_PSNR = PSNR - 10*log10(missing_fraction)` within `< 1e-3 dB` formatting precision). Baseline rows (`linear`, `biharmonic`, `kalman_rts`, `drunet_ft`, `pconv_k3`) are read directly from `pvs_hw/results/k3_10recipes_per_case.csv.gz` (SHA-256 `535f8875…`), which is byte-identical on `biharmonic`, `linear`, and `kalman_rts` to the `fb0f080` baseline CSV; the replay verifies all 5,900 stems, `missing_fraction` values, and folds match.

**Win, tie or loss rule:** 95% interval of the paired 18-sequence cluster bootstrap (2,000 resamples, seed `202605`) for `(row − baseline)`: interval strictly above 0 → win; strictly below 0 → loss; spans 0 → tie.

**Evidence level & blind looks:** **development** (offline K=3 out-of-fold benchmark; **0 blind server looks**; 0 new scorings on this branch — raw per-case logs ported unmodified from `fb0f080`).

## 1. Result (primary `ungated` regime, 5,900 cases per row, development)

All three team re-implementation rows of the host paper method (no-flip row a, equal-flip A1 `ayar2025_pcnn_paper_flips`, and no-flip row b) **lose to starter `biharmonic`** on the 10-recipe benchmark (no comparison changes sign or turns into a tie relative to the no-augmentation author row; A1 improves over no-flip row a by `+0.247 dB`, 95% CI `[+0.089, +0.343]`, 3/3 folds, while still losing to `biharmonic`, `linear`, `drunet_ft`, and `pconv_k3`):

<!-- replay:summary_ungated -->
- `ayar2025_pcnn_paper` vs `biharmonic`: **loss**, -10.927 dB (95 % interval [-11.484, -9.525])
- `ayar2025_pcnn_paper` vs `linear`: **loss**, -7.640 dB (95 % interval [-8.251, -6.430])
- `ayar2025_pcnn_paper` vs `drunet_ft`: **loss**, -9.831 dB (95 % interval [-10.625, -8.558])
- `ayar2025_pcnn_paper` vs `pconv_k3`: **loss**, -8.590 dB (95 % interval [-9.123, -7.227])
- `ayar2025_pcnn_paper_flips` vs `biharmonic`: **loss**, -10.680 dB (95 % interval [-11.315, -9.235])
- `ayar2025_pcnn_paper_flips` vs `linear`: **loss**, -7.393 dB (95 % interval [-8.115, -6.143])
- `ayar2025_pcnn_paper_flips` vs `drunet_ft`: **loss**, -9.585 dB (95 % interval [-10.463, -8.255])
- `ayar2025_pcnn_paper_flips` vs `pconv_k3`: **loss**, -8.343 dB (95 % interval [-8.918, -6.944])
- `ayar2025_pcnn_paper_flips` vs `ayar2025_pcnn_paper`: **win**, +0.247 dB (95 % interval [+0.089, +0.343])
- `ayar2025_pcnn_10recipe` vs `biharmonic`: **loss**, -0.554 dB (95 % interval [-1.333, -0.079])
- `ayar2025_pcnn_10recipe` vs `linear`: **win**, +2.734 dB (95 % interval [+1.631, +3.305])
- `ayar2025_pcnn_10recipe` vs `drunet_ft`: **tie**, +0.542 dB (95 % interval [-0.675, +1.144])
- `ayar2025_pcnn_10recipe` vs `pconv_k3`: **win**, +1.784 dB (95 % interval [+0.938, +2.752])

> **Training-footing limit (initialisation & augmentation):** our `drunet_ft` uses pretrained `drunet_gray.pth` weights and `p=0.5` horizontal/vertical flips + `128x128` random crops (`pconv_k3` trains from scratch with `p=0.5` horizontal/vertical flips + `160x192` random crops); `ayar2025_pcnn_paper_flips` (A1, `cc7c5ac`) matches those random h/v flips (`p=0.5`) at equal optimizer steps (`10,449 / 12,199 / 11,937`) while keeping the no-augmentation author rows (`ayar2025_pcnn_paper`, `ayar2025_pcnn_10recipe`; random `192x288` crop only for `200x300` frames; see §6 with `file:line` sources).

Read row a's and A1's 10-recipe losses together with their in-distribution row-mask results:
- On the **paper-like whole-image test** (590 images, 30–35% random rows, ≤3 consecutive, §4, development), both no-flip row a (`43.919 dB` whole-image / `39.036 dB` missing) and equal-flip A1 (`44.022 dB` whole-image / `39.139 dB` missing) **win** against `biharmonic` (`+1.295 dB` `[+1.026, +1.504]` for row a; `+1.398 dB` `[+1.135, +1.549]` for A1) and `linear` (`+1.318 dB` / `+1.421 dB`); **A1 vs no-flip row a is a tie** (`+0.103 dB`, 95% CI `[-0.030, +0.217]`, 3/3 folds positive). Row a and A1 ran equal optimizer steps (`10,449 / 12,199 / 11,937`, ~5× row b).
- Per-recipe means of row a on the 4 line-type recipes (no interval computed; grouping chosen after scores were seen):

<!-- replay:row_a_line_recipes -->
- `afm_scan`: row a 39.554 dB / A1 flips 39.574 dB vs biharmonic 38.858 / linear 38.934 / pconv_k3 39.610
- `undersampled_2x`: row a 37.141 dB / A1 flips 37.249 dB vs biharmonic 36.833 / linear 36.743 / pconv_k3 37.122
- `undersampled_4x`: row a 39.084 dB / A1 flips 38.805 dB vs biharmonic 36.661 / linear 36.423 / pconv_k3 37.548
- `pixel_dropouts`: row a 26.037 dB / A1 flips 26.063 dB vs biharmonic 39.176 / linear 38.762 / pconv_k3 40.032

- On every recipe with 2D holes, blocks, or dust, row a is far below all baselines (per-recipe table below) because it was trained only on whole-row masks and has 8,203,233 hole pixels outside its 3-pool receptive field.

## 2. Primary table, `ungated` regime (5,900 cases per filler, development)

The last column counts hidden pixels where the Partial-CNN updated mask remained 0 (no observed pixel reached them through 3 max-pools); there the output is 0 after ReLU and physical clipping (no fallback fill was added). Every method preserves measured pixels exactly (`max |recon[~mask] - gt[~mask]| = 0.0`).

<!-- replay:primary_ungated -->
| Filler | Missing PSNR (dB) | nr0 PSNR (dB) | Whole-image PSNR (dB) | Fold 0 | Fold 1 | Fold 2 | SSIM | Row-4 PSNR | cov90 | hole px with no network support |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ayar2025_pcnn_paper` (row a, no flips) | 24.456 | 24.978 | 30.379 | 22.988 | 24.124 | 26.614 | 0.6513 | 35.454 | 0.901 | 8203233 |
| `ayar2025_pcnn_paper_flips` (author network, trained with the same random flips as our filler; development, K=3) | 24.703 | 25.201 | 30.626 | 23.174 | 24.409 | 26.840 | 0.6596 | 35.423 | 0.901 | 8203233 |
| `ayar2025_pcnn_10recipe` (row b, no flips) | 34.830 | 35.566 | 40.752 | 32.101 | 34.909 | 37.372 | 0.9103 | 38.671 | 0.901 | 8203233 |
| `biharmonic` | 35.384 | 36.117 | 41.306 | 32.441 | 35.358 | 38.358 | 0.9416 | 37.882 | 0.901 | n/a |
| `linear` | 32.097 | 32.736 | 38.020 | 29.875 | 31.964 | 34.588 | 0.9052 | 37.716 | 0.905 | n/a |
| `kalman_rts` | 33.715 | 34.336 | 39.637 | 31.297 | 33.505 | 36.558 | 0.9242 | 38.175 | 0.897 | n/a |
| `drunet_ft` | 34.288 | 34.967 | 40.210 | 31.914 | 33.966 | 37.321 | 0.9381 | 38.403 | 0.900 | n/a |
| `pconv_k3` | 33.046 | 33.655 | 38.968 | 30.654 | 33.226 | 35.042 | 0.8950 | 38.578 | 0.898 | n/a |

Win, tie, or loss on all 10 recipes (missing-pixel PSNR; identical delta on whole-image PSNR because measured-pixel error is 0 on identical masks):

<!-- replay:wtl_ungated -->
| Row | vs | Delta PSNR (dB) | 95% CI (18-sequence bootstrap) | Folds with Delta > 0 | Result |
|---|---:|---:|---:|---:|---:|
| `ayar2025_pcnn_paper` | `biharmonic` | -10.927 | [-11.484, -9.525] | 0/3 | loss |
| `ayar2025_pcnn_paper` | `linear` | -7.640 | [-8.251, -6.430] | 0/3 | loss |
| `ayar2025_pcnn_paper` | `drunet_ft` | -9.831 | [-10.625, -8.558] | 0/3 | loss |
| `ayar2025_pcnn_paper` | `pconv_k3` | -8.590 | [-9.123, -7.227] | 0/3 | loss |
| `ayar2025_pcnn_paper_flips` | `biharmonic` | -10.680 | [-11.315, -9.235] | 0/3 | loss |
| `ayar2025_pcnn_paper_flips` | `linear` | -7.393 | [-8.115, -6.143] | 0/3 | loss |
| `ayar2025_pcnn_paper_flips` | `drunet_ft` | -9.585 | [-10.463, -8.255] | 0/3 | loss |
| `ayar2025_pcnn_paper_flips` | `pconv_k3` | -8.343 | [-8.918, -6.944] | 0/3 | loss |
| `ayar2025_pcnn_paper_flips` | `ayar2025_pcnn_paper` | +0.247 | [+0.089, +0.343] | 3/3 | win |
| `ayar2025_pcnn_10recipe` | `biharmonic` | -0.554 | [-1.333, -0.079] | 0/3 | loss |
| `ayar2025_pcnn_10recipe` | `linear` | +2.734 | [+1.631, +3.305] | 3/3 | win |
| `ayar2025_pcnn_10recipe` | `drunet_ft` | +0.542 | [-0.675, +1.144] | 3/3 | tie |
| `ayar2025_pcnn_10recipe` | `pconv_k3` | +1.784 | [+0.938, +2.752] | 3/3 | win |

Win, tie, or loss on the 4 line-type recipes (`afm_scan`, `undersampled_2x`, `undersampled_4x`, `pixel_dropouts`):

<!-- replay:wtl_row4_ungated -->
| Row | vs | Delta PSNR, 4 row recipes (dB) | 95% CI (18-sequence bootstrap) | Result |
|---|---:|---:|---:|---:|
| `ayar2025_pcnn_paper` | `biharmonic` | -2.428 | [-2.804, -1.897] | loss |
| `ayar2025_pcnn_paper` | `linear` | -2.261 | [-2.582, -1.721] | loss |
| `ayar2025_pcnn_paper` | `drunet_ft` | -2.949 | [-3.349, -2.563] | loss |
| `ayar2025_pcnn_paper` | `pconv_k3` | -3.123 | [-3.420, -2.691] | loss |
| `ayar2025_pcnn_paper_flips` | `biharmonic` | -2.459 | [-2.812, -1.912] | loss |
| `ayar2025_pcnn_paper_flips` | `linear` | -2.293 | [-2.599, -1.724] | loss |
| `ayar2025_pcnn_paper_flips` | `drunet_ft` | -2.980 | [-3.346, -2.616] | loss |
| `ayar2025_pcnn_paper_flips` | `pconv_k3` | -3.155 | [-3.405, -2.723] | loss |
| `ayar2025_pcnn_paper_flips` | `ayar2025_pcnn_paper` | -0.032 | [-0.156, +0.125] | tie |
| `ayar2025_pcnn_10recipe` | `biharmonic` | +0.789 | [+0.464, +0.945] | win |
| `ayar2025_pcnn_10recipe` | `linear` | +0.955 | [+0.683, +1.077] | win |
| `ayar2025_pcnn_10recipe` | `drunet_ft` | +0.268 | [-0.200, +0.483] | tie |
| `ayar2025_pcnn_10recipe` | `pconv_k3` | +0.093 | [-0.322, +0.295] | tie |

Per-recipe missing-pixel PSNR (dB):

<!-- replay:per_recipe_ungated -->
| Recipe | `ayar2025_pcnn_paper` | `ayar2025_pcnn_paper_flips` | `ayar2025_pcnn_10recipe` | `biharmonic` | `linear` | `kalman_rts` | `drunet_ft` | `pconv_k3` | no-support px, `ayar2025_pcnn_paper` | no-support px, `ayar2025_pcnn_paper_flips` | no-support px, `ayar2025_pcnn_10recipe` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `afm_scan` | 39.554 | 39.574 | 39.509 | 38.858 | 38.934 | 39.105 | 39.527 | 39.610 | 0 | 0 | 0 |
| `undersampled_2x` | 37.141 | 37.249 | 36.975 | 36.833 | 36.743 | 36.819 | 36.833 | 37.122 | 0 | 0 | 0 |
| `undersampled_4x` | 39.084 | 38.805 | 38.752 | 36.661 | 36.423 | 36.721 | 36.700 | 37.548 | 0 | 0 | 0 |
| `aborted_scan` | 21.845 | 22.995 | 26.411 | 29.607 | 26.890 | 27.310 | 27.445 | 26.824 | 4643708 | 4643708 | 4643708 |
| `detector_dust` | 16.289 | 16.249 | 37.576 | 37.721 | 34.122 | 38.444 | 39.151 | 35.313 | 0 | 0 | 0 |
| `torn` | 14.054 | 14.905 | 28.926 | 31.405 | 24.684 | 29.033 | 29.221 | 27.251 | 147730 | 147730 | 147730 |
| `stem_mixed` | 15.880 | 16.157 | 33.978 | 35.230 | 30.095 | 33.443 | 34.213 | 31.584 | 57802 | 57802 | 57802 |
| `everything` | 15.947 | 16.446 | 27.654 | 30.268 | 25.137 | 26.142 | 26.772 | 25.669 | 3353993 | 3353993 | 3353993 |
| `structured_lines` | 18.732 | 18.589 | 39.067 | 38.076 | 29.176 | 30.074 | 32.464 | 29.507 | 0 | 0 | 0 |
| `pixel_dropouts` | 26.037 | 26.063 | 39.447 | 39.176 | 38.762 | 40.057 | 40.551 | 40.032 | 0 | 0 | 0 |

## 3. Secondary `gated` regime (outlier rows re-masked before every filler, development)

*(Note: `ayar2025_pcnn_paper_flips` [A1] was evaluated in the primary `ungated` regime only; `gated` was not run for A1.)*

<!-- replay:summary_gated -->
- `ayar2025_pcnn_paper` vs `biharmonic`: **loss**, -11.294 dB (95 % interval [-11.857, -9.811])
- `ayar2025_pcnn_paper` vs `linear`: **loss**, -7.961 dB (95 % interval [-8.596, -6.660])
- `ayar2025_pcnn_paper` vs `drunet_ft`: **loss**, -10.148 dB (95 % interval [-10.927, -8.787])
- `ayar2025_pcnn_paper` vs `pconv_k3`: **loss**, -8.893 dB (95 % interval [-9.458, -7.454])
- `ayar2025_pcnn_10recipe` vs `biharmonic`: **loss**, -0.806 dB (95 % interval [-1.575, -0.304])
- `ayar2025_pcnn_10recipe` vs `linear`: **win**, +2.528 dB (95 % interval [+1.437, +3.090])
- `ayar2025_pcnn_10recipe` vs `drunet_ft`: **tie**, +0.340 dB (95 % interval [-0.827, +0.941])
- `ayar2025_pcnn_10recipe` vs `pconv_k3`: **win**, +1.594 dB (95 % interval [+0.776, +2.558])

<!-- replay:primary_gated -->
| Filler | Missing PSNR (dB) | nr0 PSNR (dB) | Whole-image PSNR (dB) | Fold 0 | Fold 1 | Fold 2 | SSIM | Row-4 PSNR | cov90 | hole px with no network support |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ayar2025_pcnn_paper` (row a, no flips) | 24.361 | 24.883 | 30.284 | 22.928 | 24.035 | 26.470 | 0.6510 | 35.220 | 0.901 | 8203233 |
| `ayar2025_pcnn_10recipe` (row b, no flips) | 34.848 | 35.589 | 40.771 | 32.151 | 34.944 | 37.326 | 0.9101 | 38.726 | 0.901 | 8203233 |
| `biharmonic` | 35.655 | 36.397 | 41.577 | 32.682 | 35.664 | 38.587 | 0.9422 | 38.536 | 0.901 | n/a |
| `linear` | 32.323 | 32.969 | 38.245 | 30.063 | 32.224 | 34.778 | 0.9053 | 38.290 | 0.905 | n/a |
| `kalman_rts` | 33.918 | 34.548 | 39.840 | 31.453 | 33.734 | 36.752 | 0.9243 | 38.682 | 0.897 | n/a |
| `drunet_ft` | 34.509 | 35.194 | 40.431 | 32.087 | 34.250 | 37.459 | 0.9383 | 38.976 | 0.899 | n/a |
| `pconv_k3` | 33.254 | 33.868 | 39.177 | 30.780 | 33.490 | 35.216 | 0.8966 | 39.102 | 0.896 | n/a |

<!-- replay:wtl_gated -->
| Row | vs | Delta PSNR (dB) | 95% CI (18-sequence bootstrap) | Folds with Delta > 0 | Result |
|---|---:|---:|---:|---:|---:|
| `ayar2025_pcnn_paper` | `biharmonic` | -11.294 | [-11.857, -9.811] | 0/3 | loss |
| `ayar2025_pcnn_paper` | `linear` | -7.961 | [-8.596, -6.660] | 0/3 | loss |
| `ayar2025_pcnn_paper` | `drunet_ft` | -10.148 | [-10.927, -8.787] | 0/3 | loss |
| `ayar2025_pcnn_paper` | `pconv_k3` | -8.893 | [-9.458, -7.454] | 0/3 | loss |
| `ayar2025_pcnn_10recipe` | `biharmonic` | -0.806 | [-1.575, -0.304] | 0/3 | loss |
| `ayar2025_pcnn_10recipe` | `linear` | +2.528 | [+1.437, +3.090] | 3/3 | win |
| `ayar2025_pcnn_10recipe` | `drunet_ft` | +0.340 | [-0.827, +0.941] | 2/3 | tie |
| `ayar2025_pcnn_10recipe` | `pconv_k3` | +1.594 | [+0.776, +2.558] | 3/3 | win |

<!-- replay:wtl_row4_gated -->
| Row | vs | Delta PSNR, 4 row recipes (dB) | 95% CI (18-sequence bootstrap) | Result |
|---|---:|---:|---:|---:|
| `ayar2025_pcnn_paper` | `biharmonic` | -3.316 | [-3.679, -2.580] | loss |
| `ayar2025_pcnn_paper` | `linear` | -3.070 | [-3.426, -2.315] | loss |
| `ayar2025_pcnn_paper` | `drunet_ft` | -3.756 | [-4.120, -3.158] | loss |
| `ayar2025_pcnn_paper` | `pconv_k3` | -3.882 | [-4.148, -3.232] | loss |
| `ayar2025_pcnn_10recipe` | `biharmonic` | +0.190 | [-0.106, +0.386] | tie |
| `ayar2025_pcnn_10recipe` | `linear` | +0.436 | [+0.193, +0.619] | win |
| `ayar2025_pcnn_10recipe` | `drunet_ft` | -0.251 | [-0.597, -0.097] | loss |
| `ayar2025_pcnn_10recipe` | `pconv_k3` | -0.377 | [-0.694, -0.201] | loss |

<!-- replay:per_recipe_gated -->
| Recipe | `ayar2025_pcnn_paper` | `ayar2025_pcnn_10recipe` | `biharmonic` | `linear` | `kalman_rts` | `drunet_ft` | `pconv_k3` | no-support px, `ayar2025_pcnn_paper` | no-support px, `ayar2025_pcnn_10recipe` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `afm_scan` | 39.554 | 39.649 | 39.301 | 39.298 | 39.436 | 39.847 | 39.906 | 0 | 0 |
| `undersampled_2x` | 37.115 | 36.946 | 36.819 | 36.731 | 36.800 | 36.810 | 37.080 | 0 | 0 |
| `undersampled_4x` | 38.192 | 38.672 | 38.520 | 38.064 | 38.311 | 38.663 | 39.199 | 0 | 0 |
| `aborted_scan` | 21.830 | 26.383 | 29.711 | 26.859 | 27.284 | 27.369 | 26.691 | 4643708 | 4643708 |
| `detector_dust` | 16.289 | 37.575 | 37.720 | 34.122 | 38.443 | 39.150 | 35.318 | 0 | 0 |
| `torn` | 14.053 | 28.925 | 31.403 | 24.683 | 29.078 | 29.234 | 27.363 | 147730 | 147730 |
| `stem_mixed` | 15.880 | 33.975 | 35.225 | 30.084 | 33.430 | 34.193 | 31.585 | 57802 | 57802 |
| `everything` | 15.947 | 27.654 | 30.268 | 25.137 | 26.142 | 26.772 | 25.669 | 3353993 | 3353993 |
| `structured_lines` | 18.732 | 39.067 | 38.076 | 29.176 | 30.074 | 32.464 | 29.507 | 0 | 0 |
| `pixel_dropouts` | 26.019 | 39.636 | 39.503 | 39.066 | 40.181 | 40.586 | 40.223 | 0 | 0 |

## 4. Paper-like whole-image comparison: 30–35% random row masks (590 images, development)

One random row mask per image (30–35% of rows, at most 3 consecutive; seed `50,000,000 + gidx`), 590 images, out-of-fold models, scored by unmodified `evaluate.py` (`ayar_faithful/results/ayar_faithful_paperlike_per_case_paper.csv.gz` ported byte-identical from `fb0f080`, plus equal-flip arm A1 `side_102_aug/aug_flips/aug_flips_paperlike_per_case.csv.gz` from `cc7c5ac` with 1,180 classical anchor pairs verified identical after `.6g` and `missing_fraction == coverage` within `1e-4`). "Whole-image PSNR" is `evaluate.py` `full_PSNR` (Eq. 4 of Ayar et al. 2025). These are **development** results from a team re-implementation on Zenodo 24306933, not the paper's own numbers (the paper's 43–45 dB figures come from an unreleased 815-image dataset). A1 vs no-flip row a is a **tie** (`+0.103 dB`, 95% CI `[-0.030, +0.217]`), and both beat `biharmonic` and `linear`.

<!-- replay:anchor -->
- Anchor check (run on source branch `fb0f080`, log `ayar_faithful/results/logs/anchor_check.log`): 36 of 36 (case, filler) pairs equal after .6g formatting; max unrounded |diff| 4.863e-05 dB.

<!-- replay:summary_paperlike -->
- `ayar2025_pcnn_paper` vs `biharmonic`: **win**, +1.295 dB whole-image PSNR (95 % interval [+1.026, +1.504])
- `ayar2025_pcnn_paper` vs `linear`: **win**, +1.318 dB whole-image PSNR (95 % interval [+1.149, +1.461])
- `ayar2025_pcnn_paper_flips` vs `biharmonic`: **win**, +1.398 dB whole-image PSNR (95 % interval [+1.135, +1.549])
- `ayar2025_pcnn_paper_flips` vs `linear`: **win**, +1.421 dB whole-image PSNR (95 % interval [+1.211, +1.566])
- `ayar2025_pcnn_paper_flips` vs `ayar2025_pcnn_paper`: **tie**, +0.103 dB whole-image PSNR (95 % interval [-0.030, +0.217])
- `ayar2025_pcnn_10recipe` vs `biharmonic`: **win**, +0.630 dB whole-image PSNR (95 % interval [+0.348, +0.842])
- `ayar2025_pcnn_10recipe` vs `linear`: **win**, +0.653 dB whole-image PSNR (95 % interval [+0.451, +0.843])

<!-- replay:paperlike -->
| Filler | Whole-image PSNR (dB) | Missing-pixel PSNR (dB) | Missing-pixel SSIM | Masked share range | Hole px with no network support | Data & Masks | Initialisation | Augmentation | Steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ayar2025_pcnn_paper` (row a, no flips) | 43.919 | 39.036 | 0.9886 | 0.300-0.350 | 0 | Zenodo 24306933 K=3; fresh 30-35% row masks (<=3 consec)/step | Scratch (Glorot, seed 102) | No flips; 192x288 crop on 200x300 | 10449 / 12199 / 11937 |
| `ayar2025_pcnn_paper_flips` (author network, trained with the same random flips as our filler; development, K=3) | 44.022 | 39.139 | 0.9886 | 0.300-0.350 | 0 | Zenodo 24306933 K=3; fresh 30-35% row masks (<=3 consec)/step | Scratch (Glorot, seed 102, =A0 init) | Random h/v flips (p=0.5); 192x288 crop on 200x300 | 10449 / 12199 / 11937 |
| `ayar2025_pcnn_10recipe` (row b, no flips) | 43.255 | 38.372 | 0.9865 | 0.300-0.350 | 0 | Zenodo 24306933 K=3; 10 fixed scar.py masks/img | Scratch (Glorot, seed 102) | No flips; 192x288 crop on 200x300 | 2714 / 2697 / 2617 |
| `biharmonic` | 42.624 | 37.742 | 0.9868 | 0.300-0.350 | 0 | Untrained starter | n/a | n/a | 0 |
| `linear` | 42.601 | 37.719 | 0.9866 | 0.300-0.350 | 0 | Untrained classical | n/a | n/a | 0 |

<!-- replay:paperlike_wtl -->
| Row | vs | Delta whole-image PSNR (dB) | 95% CI (18-sequence bootstrap) | Result |
|---|---:|---:|---:|---:|
| `ayar2025_pcnn_paper` | `biharmonic` | +1.295 | [+1.026, +1.504] | win |
| `ayar2025_pcnn_paper` | `linear` | +1.318 | [+1.149, +1.461] | win |
| `ayar2025_pcnn_paper_flips` | `biharmonic` | +1.398 | [+1.135, +1.549] | win |
| `ayar2025_pcnn_paper_flips` | `linear` | +1.421 | [+1.211, +1.566] | win |
| `ayar2025_pcnn_paper_flips` | `ayar2025_pcnn_paper` | +0.103 | [-0.030, +0.217] | tie |
| `ayar2025_pcnn_10recipe` | `biharmonic` | +0.630 | [+0.348, +0.842] | win |
| `ayar2025_pcnn_10recipe` | `linear` | +0.653 | [+0.451, +0.843] | win |

## 5. Training logs and convergence (`ayar_faithful/results/logs/*.jsonl`)

Overfit check (blueprint 5.3 step 1), run before any full training:

<!-- replay:overfit -->
| Check | Loss at step 1 | Loss at step 200 | Fall (x) | Bar | Result |
|---|---:|---:|---:|---:|---:|
| overfit one batch (16 fold-0 train crops, fixed paper row masks) | 0.7442 | 0.0130 | 57.2 | >= 10x | PASS |

Per fold (`paper` = row a, `10recipe` = row b). Wall time includes inner validation for row a.

<!-- replay:training -->
| Mode | Fold | Fit imgs | Val imgs | Steps | Epochs | Wall s | First logged train loss | Last logged train loss | ms/step, first 30 steps | ms/step, after step 30 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `paper` | 0 | 357 | 90 | 10449 | 454.3 | 1500 | 0.0159 | 0.0064 | n/a | n/a |
| `paper` | 1 | 230 | 57 | 12199 | 813.3 | 1500 | 0.0227 | 0.0088 | n/a | n/a |
| `paper` | 2 | 357 | 89 | 11937 | 519.0 | 1500 | 0.0175 | 0.0064 | n/a | n/a |
| `paper_flips` | 0 | 357 | 90 | 10449 | 454.3 | 1265 | 0.0158 | 0.0065 | n/a | n/a |
| `paper_flips` | 1 | 230 | 57 | 12199 | 813.3 | 1518 | 0.0226 | 0.0098 | n/a | n/a |
| `paper_flips` | 2 | 357 | 89 | 11937 | 519.0 | 1473 | 0.0171 | 0.0068 | n/a | n/a |
| `10recipe` | 0 | 447 | 0 | 2714 | 9.7 | 300 | 0.0497 | 0.0227 | 286 | 109 |
| `10recipe` | 1 | 287 | 0 | 2697 | 15.0 | 300 | 0.0670 | 0.0297 | 118 | 111 |
| `10recipe` | 2 | 446 | 0 | 2617 | 9.4 | 300 | 0.0600 | 0.0298 | 119 | 115 |

Row a convergence check (blueprint 5.3 step 5) on inner validation sequences (disjoint from test fold), each with one frozen 30% row mask. Plateau means validation loss change over the last 20% of steps is within ±1%.

<!-- replay:convergence -->
| Arm / Fold | Step at 80% / last | Val loss, 80% → last | Change | Non-increasing (change < +1%) | Plateau (change within ±1%) | Val PSNR, 80% → last (dB) | Linear val PSNR (dB) | Beats linear | Hole share with no support |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `paper` / 0 | 8000 / 10449 | 0.00326 → 0.00313 | -4.03% | yes | no | 43.459 → 43.369 | 42.119 | yes | 0.0000 |
| `paper` / 1 | 9500 / 12199 | 0.00240 → 0.00249 | +3.47% | no | no | 45.326 → 44.808 | 45.044 | no | 0.0000 |
| `paper` / 2 | 9500 / 11937 | 0.00969 → 0.00941 | -2.92% | yes | no | 36.458 → 36.566 | 35.457 | yes | 0.0000 |
| `paper_flips` / 0 | 8000 / 10449 | 0.00322 → 0.00311 | -3.42% | yes | no | 43.346 → 43.340 | 42.119 | yes | 0.0000 |
| `paper_flips` / 1 | 9500 / 12199 | 0.00243 → 0.00229 | -5.71% | yes | no | 46.227 → 46.152 | 45.044 | yes | 0.0000 |
| `paper_flips` / 2 | 9500 / 11937 | 0.00919 → 0.00944 | +2.70% | no | no | 36.780 → 36.651 | 35.457 | yes | 0.0000 |

<!-- replay:convergence_verdict -->
- `paper` Fold 0: 3 of 4 criteria met; not met: plateau.
- `paper` Fold 1: 1 of 4 criteria met; not met: validation loss non-increasing, plateau, validation PSNR above linear.
- `paper` Fold 2: 3 of 4 criteria met; not met: plateau.
- `paper_flips` Fold 0: 3 of 4 criteria met; not met: plateau.
- `paper_flips` Fold 1: 3 of 4 criteria met; not met: plateau.
- `paper_flips` Fold 2: 2 of 4 criteria met; not met: validation loss non-increasing, plateau.

**Disclosed limit (row a & A1 `paper_flips`):** 0 of 3 folds reached the ±1% validation plateau for either arm (row a: folds 0 and 2 still falling, fold 1 rising `+3.47%` and ending below `linear_2d`; A1 `paper_flips`: folds 0 `[-3.42%]` and 1 `[-5.71%]` still falling, fold 2 rising `+2.70%`, beating `linear_2d` on 3/3 folds). Last-step checkpoints were scored (no validation selection).

## 6. Per-method config table (all 8 K=3 10-recipe filler rows, equal footing)

`[paper]` = Ayar et al. 2025 or SI; `[Liu]` = Liu et al. 2018 Eq. 1–2; `[assumed]` = paper silent, blueprint choice used; `[ours]` = repo choice.

| Element | `ayar2025_pcnn_paper` (row a, no flips): team re-impl. of host paper (paper recipe, paper row masks) | `ayar2025_pcnn_paper_flips` (author network, trained with the same random flips as our filler; development, K=3) | `ayar2025_pcnn_10recipe` (row b, no flips): team re-impl. of host paper (paper arch/loss, 10-recipe masks) | `pconv_k3`: team variant (Kalman-RTS-conditioned `PConvUNetUnc`) | `drunet_ft`: team neural baseline (pretrained DRUNet + Kalman-RTS) | `biharmonic` (starter), `kalman_rts`, `linear` | Source (`file:line`) |
|---|---|---|---|---|---|---|---|
| Source commit | `fb0f080` (logs `fedb82e`, code `a22c4e9`) | `cc7c5ac` (copied raw logs in `side_102_aug/aug_flips/`, SHA-256 pinned) | `fb0f080` (logs `fedb82e`, code `a22c4e9`) | `a8f8bbb` (code `35a6c3f` / `bd22822`) | `a8f8bbb` (weights `e819253`) | `a8f8bbb` | `pvs_hw/RESULTS.md` §5.1 |
| Raw per-case log | `side_102b/ayar_faithful/results/ayar_faithful_per_case_paper.csv.gz` | `side_102_aug/aug_flips/aug_flips_per_case_10recipe.csv.gz` (`ungated`); `aug_flips_paperlike_per_case.csv.gz` | `side_102b/ayar_faithful/results/ayar_faithful_per_case_10recipe.csv.gz` | `pvs_hw/results/k3_10recipes_per_case.csv.gz` | `pvs_hw/results/k3_10recipes_per_case.csv.gz` | `pvs_hw/results/k3_10recipes_per_case.csv.gz` | `replay_ayar_faithful.py:38,436` |
| Data & split | Zenodo `24306933` (590 SICM images, frozen sequence-grouped K=3 `143/303/144`; 80/20 inner val) | Same Zenodo `24306933` K=3 split (`143/303/144`; exact same fit/val/test sequences per fold) | Same Zenodo `24306933` K=3 split (`143/303/144`; full train fold) | Same Zenodo `24306933` K=3 split (`143/303/144`) | Same Zenodo `24306933` K=3 split (`143/303/144`) | Same 590 images (untrained) | `drunet_fwsp_k3/k3_split_manifest.json` |
| Network | Fig. S2b literal: PConv 3×3 64→128→256→512, 2×2 max-pool, 1 bottleneck PConv, nearest 2× up + skip concat, decoder PConv 256/128/64, PConv 1×1 head; ReLU everywhere incl. head; no BatchNorm; 3,872,769 parameters `[paper]` | same (3,872,769 parameters) `[paper]` | same `[paper]` | 4-level PConv U-Net + uncertainty head (`base_ch=32`, ~6.8M params, dropout 0.10), conditioned on Kalman-RTS `[ours]` | Pretrained `deepinv` DRUNet (32.6M params), conditioned on Kalman-RTS `[ours]` | None (analytical / PDE / 1D Kalman-RTS) | `model_ayar_faithful.py:38-60`; `pconv_model.py`; `colab_drunet_fwsp_k3.py:251` |
| Partial-conv rule | Liu Eq. 1–2 (`PConv2dLiu2018`, unchanged) `[Liu]`; mask max-pooled, nearest-upsampled, concatenated at skips `[assumed]` | same | same | Single-channel mask PConv (`pconv_model.py`) `[ours]` | n/a | n/a | `models_102b.py:137-195`; `model_ayar_faithful.py:63-70` |
| Initialisation | **From scratch** (`xavier_uniform_` / Glorot-uniform kernels, zero bias `[assumed]`, seed 102; same init hash 3/3 folds) | **From scratch** (`xavier_uniform_` / Glorot-uniform kernels, zero bias `[assumed]`, seed 102; identical init hash to row a across 3/3 folds) | **From scratch** (`xavier_uniform_` / Glorot-uniform kernels, zero bias `[assumed]`, seed 102; same init hash 3/3 folds) | **From scratch** (PyTorch default random init, seed 102, identical init hash 3/3 folds) | **Pretrained `drunet_gray.pth`** (`deepinv/drunet`, DPIR natural-image weights; init hash asserted equal per fold) | n/a (untrained) | `model_ayar_faithful.py:56-60`; `train_ayar_faithful.py:208-217,475`; `side_102_aug/aug_flips/logs/train_paper_fold_{0,1,2}.jsonl`; `run_k3_pconv.py:54,189-190`; `train_pconv_k3_cuda.py:43,113-114`; `colab_drunet_fwsp_k3.py:59,231-235,250-255,514` |
| Training augmentation | **No flips** (paper states no augmentation); full frame if H,W ÷ 8, random `192x288` crop only for `200x300` frames; **fresh paper row mask redrawn per sample per step** (30–35% rows, ≤3 consecutive) | **Random h-flip (`p=0.5`) + v-flip (`p=0.5`) per sample** (same flips as our filler); full frame if H,W ÷ 8, random `192x288` crop only for `200x300` frames; **fresh paper row mask redrawn per sample per step** (30–35% rows, ≤3 consecutive) | **No flips** (paper states no augmentation); full frame if H,W ÷ 8, random `192x288` crop only for `200x300` frames; **10 fixed official-recipe masks/img** (no per-step mask redraw) | **Random h-flip (`p=0.5`) + v-flip (`p=0.5`)** per sample; random `160x192` crop (reflect-padded if smaller); **5/9/18 fixed precomputed masks/img** from 9 row/band/run recipes (no redraw) | **Random h-flip (`p=0.5`) + v-flip (`p=0.5`)** per batch; random `128x128` crop; **6 fixed precomputed row-skipping masks/img** (no redraw) | n/a (untrained) | `train_ayar_faithful.py:21,57,70-92,123-132,172-178,186,194-200`; `side_102_aug/aug_flips/logs/train_paper_fold_{0,1,2}.jsonl` (`cc7c5ac`); `train_pconv_colab.py:110-120,185-221`; `run_k3_pconv.py:50,173-186`; `train_pconv_k3_cuda.py:39,99-110`; `colab_drunet_fwsp_k3.py:136-137,172,174,212,411-416` |
| Inputs & normalisation | Observed pixels ÷ dtype max (65535 or 255), missing = 0, + observed mask `[paper]`/`[assumed]` | same | same | Kalman-RTS mean & std + mask, observed min-max `[ours]` | Kalman-RTS mean & std, observed min-max `[ours]` | Raw masked image | `train_ayar_faithful.py:108-112`; `train_pconv_colab.py:141-149`; `colab_drunet_fwsp_k3.py:106-114` |
| Loss | 0.96·(1 − SSIM) + 0.04·MSE, whole image; SSIM 11×11 Gaussian σ 1.5 `[paper]`/`[assumed]` | same | same | L1 + spectral + grad + Stage-2 NLL/corr unc loss `[ours]` | L1_missing + grad + PSD `[ours]` | n/a | `model_ayar_faithful.py:115-139`; `run_k3_pconv.py:53,212,252`; `colab_drunet_fwsp_k3.py:422-425` |
| Optimiser & schedule | Adam, lr 5e-4, constant lr; no clipping, no EMA `[paper]`/`[assumed]` | same | same | AdamW lr 2.5e-4 (Stage 1) / 5e-4 (Stage 2), cosine + warmup, clip 0.5, EMA `[ours]` | AdamW lr 1e-4, 30-step warmup + cosine `[ours]` | n/a | `train_ayar_faithful.py:55,365`; `run_k3_pconv.py:50-52,193-196`; `colab_drunet_fwsp_k3.py:173,392-394,441` |
| Batch | 16 `[paper]` | 16 | 16 | 16 | 16 | n/a | `train_ayar_faithful.py:56`; `run_k3_pconv.py:50`; `colab_drunet_fwsp_k3.py:171` |
| Training masks | Fresh random row masks per step: 30–35% of rows, ≤3 consecutive `[paper]`/`[assumed]` | Same fresh random row masks per step: 30–35% of rows, ≤3 consecutive (paired with h/v flips) | 10 fixed official-recipe masks per image (`scar.make_mask`) `[ours]` | 5/9/18 fixed precomputed row/band/run masks per image (`TRAIN_RECIPES`) `[ours]` | 6 fixed precomputed row-skipping masks per image (`scar.make_mask`) `[ours]` | None | `train_ayar_faithful.py:70-92,127-128,178`; `run_k3_pconv.py:173-179`; `colab_drunet_fwsp_k3.py:136-137,174,212` |
| Steps, budget & stop rule | hard stop at 1,500 s wall clock per fold incl. inner val (5× row b); **10,449 / 12,199 / 11,937 steps** | Equal optimizer steps matched to row a (**10,449 / 12,199 / 11,937 steps**; 1,265 / 1,518 / 1,473 s wall clock) | hard stop at 300 s wall clock per fold (30-epoch cap); **2,714 / 2,697 / 2,617 steps** | Fixed 12+3 epochs per fold (769.9–1,044.5 s in `fairness_k3_pconv` MPS logs) | 900 s nominal per fold (30-step extrapolation, 15-epoch cap); completed 15 epochs in 237.9 / 154.3 / 240.3 s | 0 s (0 steps) | `train_ayar_faithful.py:397-422`; `side_102_aug/aug_flips/logs/train_paper_fold_{0,1,2}.jsonl`; `run_k3_pconv.py:49`; `colab_drunet_fwsp_k3.py:170,178,432-439` |
| Validation plateau / disclosed limit | **No plateau (0 of 3 folds within ±1%):** val loss still falling on folds 0 & 2, rose +3.47% on fold 1; trained on row masks only (8,203,233 no-support hole px) | **No plateau (0 of 3 folds within ±1%):** val loss still falling on folds 0 & 1, rose +2.70% on fold 2; beats linear on 3/3 folds; row masks only (8,203,233 no-support hole px); `ungated` only | **Different stop rule:** hard 300 s wall-clock stop (not 30-step extrapolation or fixed epochs); no inner-val plateau check; 8,203,233 no-support hole px | Team variant (not paper arch/loss); scratch + h/v flips (`p=0.5`) + `160x192` crop; row-mask trained only; no inner-val plateau check | Pretrained `drunet_gray.pth` + h/v flips (`p=0.5`) + `128x128` crop (author network gets neither pretrained init nor `128x128` crops); row-mask trained only; no inner-val plateau check | Zero training | `train_ayar_faithful.py:438-451`; `side_102_aug/aug_flips/logs/train_paper_fold_{0,1,2}.jsonl`; `colab_drunet_fwsp_k3.py:231-235,411-416` |
| Measured pixels (`~mask`) | Pasted back unchanged (`max abs diff = 0.0`) | Pasted back unchanged (`max abs diff = 0.0`) | Pasted back unchanged (`max abs diff = 0.0`) | Pasted back unchanged (`max abs diff = 0.0`) | Pasted back unchanged (`max abs diff = 0.0`) | Unchanged (`max abs diff = 0.0`) | `eval_ayar_faithful.py:199,338`; `run_k3_10recipes.py:143,150,155,234,313` |
| Output clipping & TTA | Physical dtype `[0, dtype_max]` only, `tta=False` | same | same | Physical dtype only (`clip_to_obs=False, tta=False`) | Physical dtype only, `tta=False` | Physical dtype only | `eval_ayar_faithful.py:198`; `run_k3_10recipes.py:144,151,156,232,308-311` |

**Disclosed training-footing limit:** our `drunet_ft` uses pretrained `drunet_gray.pth` weights and `p=0.5` horizontal/vertical flips with `128x128` random crops (`pconv_k3` is from scratch with `p=0.5` flips and `160x192` random crops); `ayar2025_pcnn_paper_flips` (A1, `cc7c5ac`) adds the same random h/v flips (`p=0.5`) to the author network from scratch at equal steps (`10,449 / 12,199 / 11,937`), while the no-augmentation author rows (`ayar2025_pcnn_paper`, `ayar2025_pcnn_10recipe`) follow the paper recipe (no flips; random `192x288` crop only for `200x300` frames).

## 7. Replay (stdlib only, `-O`-safe, summary-free)

```sh
env -i PATH=/usr/bin:/bin /usr/bin/python3 -O spikes/1.2-epfl-inpainting/side_102b/ayar_faithful/replay_ayar_faithful.py
```

## 8. Limits

- Checkpoints remain outside git on the remote GPU host; init and final state hashes are in `ayar_faithful/results/logs/*.jsonl`.
- Training and inference ran on a shared remote GPU host; wall times and step counts are shared-host readings.
- Paper-only numbers (43–45 dB in Ayar et al. 2025) come from an unreleased 815-image dataset and were not reproduced; every number here is a **development** result from our team re-implementation on Zenodo 24306933.
