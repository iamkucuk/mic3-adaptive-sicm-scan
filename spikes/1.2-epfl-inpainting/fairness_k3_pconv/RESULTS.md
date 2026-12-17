# 1.2 — K=3 equal-footing control: PConv-UNet-Unc retrained per fold vs fine-tuned DRUNet (fairness audit fix #6)

> Supporting sub-report on branch `pvs-hw-102-ayar-rows`.
> **Open limits:** All numbers below are **development** (offline K=3 out-of-fold benchmark, 2 local looks per `BLIND_LOOKS.md` §3; 0 blind server looks). `pconv_k3` here is a team Kalman-RTS-conditioned variant trained from scratch on 5 row-skipping masks (not Ayar et al. 2025's exact architecture/loss; see `side_102b/RESULTS_AYAR_FAITHFUL.md` and `pvs_hw/RESULTS.md` §5 for the 10-recipe benchmark and Ayar 2025 team re-implementation rows); checkpoints live outside git.

Protocol: `PREREGISTRATION.md` (committed before training, amendment A1 committed before any model finished).
Single run, no tuning, everything reported. Replay: `env -i /usr/bin/python3 replay_fairness_k3_pconv.py`.

**Bottom line**
- **Missing-pixel PSNR: the per-fold PConv-UNet-Unc is higher than the per-fold fine-tuned DRUNet.** 37.914 vs 37.652 dB
  (+0.263 dB, sequence-clustered 95% CI [+0.153, +0.328]). It is higher in all 3 folds and all 5 mask recipes, and
  better on 2,132 of 2,950 cases.
- **Spectrum error and SSIM: DRUNet is better.** SpecErr 0.161 vs 0.104 (PConv worse on 2,822 of 2,950 cases;
  CI [+0.043, +0.078]); PConv's SpecErr is no better than the Stage-1 Kalman-RTS base (0.159). SSIM 0.9802 vs
  0.9807 (CI [−0.0006, −0.0002]).
- **Calibrated uncertainty (CRPS): not resolved against DRUNet's best row.** PConv's own sigma head after
  out-of-fold calibration: CRPS 0.342% of range vs `dru_mix` 0.339% (difference +0.003 percentage points,
  CI [−0.001, +0.007]). With the same local-std map on both fills, DRUNet is better by 0.010 points
  (CI [+0.008, +0.012]). PConv's sigma head tracks the error more closely (u_r 0.581 vs 0.485).
- **Absolute error (post hoc; computed from the `mae_missing` columns of both per-case CSVs, not checked by the
  replay):** PConv's mean absolute error is higher than DRUNet's on 2,877 of 2,950 cases, so the PSNR lead comes
  from fewer large errors, not from smaller errors everywhere.
- **What this changes:** under equal K=3 footing, "fine-tuned DRUNet is the best fill" holds for spectrum error and
  SSIM, but not for missing-pixel PSNR, where the project's own architecture class is higher.

## Run record
| Item | Value |
|---|---|
| Training | 3 folds, one run each, Apple-Silicon MPS, float32; 1,044 s / 770 s / 989 s (47 min total) |
| Training data per fold | 447 / 287 / 446 images (the other two folds), 2,724 / 2,275 / 2,737 (image, mask) pairs |
| Init | fresh random init, seed 102; state hash `6684c8fa…` identical in all 3 folds |
| Checkpoint | last state (EMA after epoch 12 → 3 uncertainty-head epochs); no validation set, no selection |
| Fold weights (fp16, deleted after the run, never committed) | fold 0 `63ac1245…8449`, fold 1 `e9d654f7…1c5c`, fold 2 `18eb7cd6…4dab` (full hashes in `k3_pconv_results.json`) |
| Stage-1 parity vs committed `k3_per_case_metrics.csv` | max \|ΔPSNR\| 1.4e-14 dB over 2,950 cases (same images, masks, seeds) |
| Aggregate definitions vs committed JSON | `drunet_ft` 7.1e-15, `stage1` 2.2e-16 (`k3_results.json`); `dru_mix`, `dru_het` 0 (`k3_drunet_uq_results.json`) |
| NaN poisoning | 30 cases (10 per fold), every masked pixel NaN: fill and both raw maps identical (max diff 0.0) and finite |
| Flat (constant) training crops | 3–5 per epoch in folds 0 and 1, 0 in fold 2 (the case handled by amendment A1) |
| Launches | attempt 1 stopped before training (low CPU priority); attempt 2 crashed (non-finite loss, flat crop); attempt 3 = this run, started 09:22:19 after amendment A1 was committed at 09:21:43. Logs kept in `logs/` |
| Harness frozen | `run_k3_pconv.py`, `run_all.sh` and the protocol are unchanged between commit `2f01b47` and the results (empty `git diff`) |

## Point metrics (2,950 out-of-fold cases)
| Row | PSNR miss mean | median | PSNR of mean MSE | SSIM miss | SpecErr |
|---|---:|---:|---:|---:|---:|
| Stage-1 Kalman-RTS (committed) | 37.290 | 37.549 | 34.471 | 0.9777 | 0.1592 |
| DRUNet fine-tuned per fold (committed) | 37.652 | 37.994 | 34.622 | **0.9807** | **0.1043** |
| **PConv-UNet-Unc retrained per fold (this run)** | **37.914** | **38.430** | **34.915** | 0.9802 | 0.1610 |

Per fold, PSNR (PConv / DRUNet / Stage-1): fold 0 35.219 / 34.888 / 34.543; fold 1 38.111 / 37.824 / 37.535;
fold 2 40.178 / 40.035 / 39.502. Per recipe, PConv minus DRUNet PSNR: `undersampled_2x` +0.27, `undersampled_4x`
+0.49, `random_rows_50` +0.26, `random_rows_75` +0.22, `line_gaps` +0.08 dB. SpecErr is higher for PConv in all 5 recipes.

## Calibrated uncertainty (same out-of-fold calibration rule for every row)
| Row | Cov90 calibrated (fold 0 / 1 / 2) | CalErr | CRPS (% range) | 90% width (% range) | u_r |
|---|---|---:|---:|---:|---:|
| Biharmonic + local std (committed) | 0.903 (0.876 / 0.925 / 0.883) | **0.0637** | 0.387 | 1.86 | **0.615** |
| Kalman-RTS + posterior std (committed) | 0.899 (0.888 / 0.894 / 0.918) | 0.0979 | 0.397 | 1.67 | 0.561 |
| DRUNet-ft + local std `dru_het` (committed) | 0.902 (0.876 / 0.919 / 0.893) | 0.0669 | 0.342 | 1.89 | 0.468 |
| DRUNet-ft + fitted mixture `dru_mix` (committed) | 0.899 (0.907 / 0.892 / 0.907) | 0.0785 | **0.339** | **1.67** | 0.485 |
| **PConv + own sigma head `pc_sig`** | 0.901 (0.919 / 0.922 / **0.840**) | 0.0692 | 0.342 | 1.80 | 0.581 |
| **PConv + local std `pc_het`** | 0.902 (0.874 / 0.917 / 0.899) | 0.0666 | 0.352 | 1.88 | 0.501 |

- `pc_sig` raw coverage before calibration is 0.910: the sigma head trained in stage 2 is close to calibrated by itself.
- `pc_sig` under-covers on fold 2 (0.840): a scale fitted on folds 0 and 1 is too small for fold 2's sequences.
- `dru_mix` is the best of six DRUNet rows and has 3 mixture weights fitted out of fold; PConv has two rows, neither fitted.

## Paired comparisons (PConv − reference; 5,000 bootstrap resamples, seed 42; CI clustered by the 18 sequences)
| ID | Pair | Metric | Mean diff | 95% CI (sequence) | 95% CI (image) | W / L | Reading |
|---|---|---|---:|---|---|---|---|
| P1 | PConv vs `drunet_ft` | PSNR miss (dB) | +0.263 | [+0.153, +0.328] | [+0.233, +0.292] | 2132 / 818 | PConv better |
| P1 | | SSIM miss | −0.0005 | [−0.0006, −0.0002] | [−0.0006, −0.0005] | 732 / 2218 | DRUNet better |
| P1 | | SpecErr | +0.0567 | [+0.0434, +0.0777] | [+0.0531, +0.0602] | 128 / 2822 | DRUNet better |
| P2 | PConv vs Stage-1 | PSNR miss (dB) | +0.625 | [+0.462, +0.815] | [+0.592, +0.658] | 2779 / 171 | PConv better |
| P2 | | SpecErr | +0.0017 | [−0.0056, +0.0124] | [+0.0001, +0.0033] | 1442 / 1508 | not resolved |
| U1 | `pc_sig` vs `dru_mix` | CRPS (pp) | +0.0034 | [−0.0007, +0.0067] | [+0.0025, +0.0043] | 998 / 1952 | not resolved |
| U1 | | CalErr | −0.0093 | [−0.0236, +0.0151] | [−0.0124, −0.0064] | 1783 / 1167 | not resolved |
| U1 | | u_r | +0.095 | [+0.082, +0.107] | [+0.092, +0.099] | 2732 / 218 | PConv better |
| U2 | `pc_het` vs `dru_het` | CRPS (pp) | +0.0103 | [+0.0083, +0.0123] | [+0.0097, +0.0109] | 212 / 2738 | DRUNet better |
| U2 | | u_r | +0.033 | [+0.029, +0.042] | [+0.031, +0.036] | 2288 / 662 | PConv better |
| U3 | `pc_sig` vs `dru_het` | CRPS (pp) | +0.0002 | [−0.0025, +0.0024] | [−0.0010, +0.0013] | 1212 / 1738 | not resolved |
| U4 | `pc_het` vs `dru_mix` | CRPS (pp) | +0.0135 | [+0.0089, +0.0175] | [+0.0124, +0.0148] | 345 / 2605 | DRUNet better |
| U5 | `pc_sig` vs Kalman-RTS | CRPS (pp) | −0.0544 | [−0.0728, −0.0428] | [−0.0569, −0.0521] | 2903 / 47 | PConv better |
| U6 | `pc_sig` vs biharmonic local std | CRPS (pp) | −0.0449 | [−0.0610, −0.0346] | [−0.0493, −0.0411] | 2784 / 166 | PConv better |

W / L = cases where PConv is better / worse. "pp" = percentage points of data range. Reading rule (fixed before the run):
better only if the sequence-clustered CI excludes 0. All pairs × metrics (CRPS, CalErr, u_r, width90 for U1–U8;
PSNR, SSIM, SpecErr for P1–P2) are in `k3_pconv_results.json` → `aggregates.*.pairs`.

**Why CRPS does not follow PSNR (post-hoc diagnostic, not pre-registered).** PSNR is a squared-error score; CRPS
behaves like an absolute-error score. PConv has the lower squared error (PSNR of mean MSE 34.915 vs 34.622 dB) but the
**higher mean absolute error**: 0.448% vs 0.420% of range, higher on 2,877 of 2,950 cases (column `mae_missing` of
both per-case CSVs). PConv makes fewer large errors and more small ones than DRUNet. With the same uncertainty map
(`pc_het` vs `dru_het`), DRUNet's smaller absolute errors give it the lower CRPS. With PConv's own sigma head
(u_r 0.581, the closest error tracking of any learned-fill row), the CRPS difference to `dru_mix` and `dru_het` is
within the CI.

## Limits
Stated in `PREREGISTRATION.md` before the run: less training than the host checkpoint, batch size, amendment A1
(before attempt 3), the calibration caveat and the Stage-1 constants. Added after the run: the per-method training
masks and budgets, and one run / one seed.
- **Less training than the host checkpoint:** 12 + 3 epochs from random weights, vs 18 + 12 + 3 epochs with
  validation-based selection for `weights/pconv_unet_unc_best.pt`. This is the PConv V2 recipe on equal footing,
  not the host checkpoint.
- **Different training budgets and masks per method:** DRUNet: 15 epochs from natural-image pretrained weights,
  `scar.py` training masks; PConv: its own V2 mask primitives with balanced sub-groups. Each method used its own
  logged recipe.
- **Batch size 16 is the script default;** the V2 log does not record it.
- **One run, one seed.** Bit-reproducibility of MPS training was not tested and no repeat run was made, so the
  seed-to-seed spread is unknown.
- **Amendment A1** changes the loss only on perfectly flat crops (see `PREREGISTRATION.md` §10).
- **Calibration caveat (shared with the committed rows):** the two calibration folds were predicted by models
  trained on the test fold's images.
- Stage-1 Kalman-RTS constants were tuned on the earlier train/val split; this affects every row equally.

## Files
| File | What it is |
|---|---|
| `PREREGISTRATION.md` | Fixed protocol, comparisons and reading rule; §10 amendments A0 and A1 |
| `run_k3_pconv.py` | Training (per fold) and out-of-fold evaluation driver |
| `run_all.sh` | Runs folds 0–2 then the evaluation (paths passed as environment variables) |
| `k3_pconv_per_case_metrics.csv` | 2,950 PConv point-metric rows, same columns as `../drunet_fwsp_k3/k3_per_case_metrics.csv` |
| `k3_pconv_uq_per_case.csv.gz` | 5,900 PConv uncertainty rows (`pc_sig`, `pc_het`), same columns as the committed uncertainty CSVs |
| `k3_pconv_results.json` | Header (hashes, parity, NaN test, weight hashes), calibration scales, all aggregates and CIs |
| `logs/` | Per-fold training logs (JSON + text), evaluation log, logs of the two stopped launches |
| `replay_fairness_k3_pconv.py` | Python-stdlib replay: hashes, case set, fold disjointness, parity anchors, every aggregate and CI |
| `SHA256SUMS` | Hashes of the files above and of the committed inputs and code they depend on |
