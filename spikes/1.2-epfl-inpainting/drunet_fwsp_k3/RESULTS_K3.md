# 1.2 Fill the Gaps — strict K=3 sequence-grouped results: Stage-1 vs DRUNet Stage-2 vs DRUNet + FWSP

> Supporting sub-report on branch `pvs-hw-102-ayar-rows`.
> **Open limits:** All numbers below are **development** (offline K=3 out-of-fold benchmark on Zenodo `24306933`, 0 blind server looks, 2 local looks per `BLIND_LOOKS.md` §3). Covers 5 row-skipping masks only (not all 10 official `scar.py` recipes; see `pvs_hw/RESULTS.md` §5 and `side_102b/RESULTS_AYAR_FAITHFUL.md` for all 10 recipes and the Ayar et al. 2025 team re-implementation rows); `drunet_ft` initializes from pretrained weights; FWSP weight editing is a negative ablation (`-0.078 dB`); checkpoints live outside git.

**Bottom line (590 images × 5 official `scar.py` masks = 2,950 out-of-fold cases):**
- The per-fold fine-tuned DRUNet Stage 2 is the best row. Missing-pixel PSNR: 37.652 dB, vs 37.290 dB for the Stage-1 Kalman-RTS base (+0.362 dB). Its 95% CI is [+0.235, +0.543] when whole sequences are resampled. It also cuts spectrum error from 0.159 to 0.104.
- Per-image FWSP readout editing (our AlphaEdit-style null-space projection ablation, not the exact algorithm of arXiv:2611.34612v4) does not help. The do-no-harm gate accepted an edit in 34 of 2,950 cases (1 step). All 34 lost missing-pixel PSNR (0 wins). Mean change vs fine-tuned DRUNet: −0.078 dB, 95% CI [−0.212, −0.027] with sequence resampling.

Run: a local RTX 3090 workstation, 2026-12-15, 21:35–22:06 UTC (smoke run plus full run). Replay: `env -i PATH=/usr/bin:/bin /usr/bin/python3 replay_k3.py --replay` (pure Python standard library, no packages, about 5 s). It verifies SHA-256 hashes and per-case integrity, and recomputes every number below, including the bootstrap CIs (a bit-exact stdlib port of numpy's random generator reproduces the same resamples).

## Protocol (zero leakage)
| Fold | Test images | Cases | 2020 / gwy / 2022 | Train images | Test sequences |
|---|---:|---:|---|---:|---|
| 0 | 143 | 715 | 64 / 46 / 33 | 447 | seq_2020_06_04, seq_2020_06_05, seq_gwy_0xx_2, 9 × seq_2022-* |
| 1 | 303 | 1515 | 270 / 27 / 6 | 287 | seq_2020_06_09_11, seq_gwy_xx_256, seq_2022-04-14 |
| 2 | 144 | 720 | 57 / 80 / 7 | 446 | seq_2020_06_16_17, seq_gwy_0xx_1, seq_2022-04-20 |

- 18 physical sequences from `make_benchmark.assign_sequence_id` are assigned whole to folds. Train ∩ test = ∅ is asserted for sequences and filenames in `prepare_k3_pack.py` and again at run time. Every image is a test image in exactly one fold.
- Fold 1 is large because the 270-frame continuous time-lapse cannot be split.
- Every fold starts from the same pretrained checkpoint: `deepinv/drunet` `drunet_gray.pth`, DPIR natural-image weights, SHA-256 `e27fb294…`. The state hash `ebafe4af…` is asserted equal at the start of each fold. No fold starts from another fold or from the earlier PConv checkpoint.
- Fine-tuning uses Train_k only: 15 epochs, a fixed step count, the last checkpoint, and no early stopping or test-based selection. Training masks use a seed range disjoint from the evaluation masks.
- Evaluation masks are the 5 official recipes, seed = 42 + global image index × 100 + recipe index.
- FWSP constants (λ = 1e-2 · trace/576, null-space threshold 1e-3, 1–3 steps) were fixed before any run.

## Pooled out-of-fold results (2,950 cases)
| Method | PSNR miss mean | PSNR miss median | PSNR of mean MSE | PSNR full | SSIM miss | SSIM full | SpecErr |
|---|---:|---:|---:|---:|---:|---:|---:|
| (a) Stage-1 gated Kalman-RTS | 37.290 | 37.549 | 34.471 | 40.563 | 0.9777 | 0.9792 | 0.1592 |
| (b) DRUNet pretrained zero-shot | 37.439 | 37.724 | 34.563 | 40.712 | 0.9787 | 0.9801 | 0.1737 |
| (c) DRUNet fine-tuned per fold | **37.652** | **37.994** | **34.622** | **40.926** | **0.9807** | **0.9820** | **0.1043** |
| (d1) (c) + FWSP 1 step | 37.574 | 37.951 | 34.398 | 40.848 | 0.9793 | 0.9807 | 0.1056 |
| (d2) (c) + FWSP 2 steps | 37.575 | 37.965 | 34.350 | 40.849 | 0.9793 | 0.9807 | 0.1057 |
| (d3) (c) + FWSP 3 steps | 37.585 | 37.970 | 34.412 | 40.858 | 0.9796 | 0.9810 | 0.1057 |

- PSNR is in dB, computed on missing pixels ("miss") or the whole image ("full") with the official `evaluate.py` formula; the data range is the ground-truth max − min per image.
- **PSNR of mean MSE** = 10·log10(1 / mean over cases of MSE/range²). It weights badly reconstructed cases more than the mean of per-case PSNR does.
- **SpecErr** = mean |log10 radial PSD difference| over the whole image; lower is better.

## Paired differences with 95% bootstrap CIs
Bootstrap: 5,000 resamples, seed 42. "img" resamples the 590 images (keeping each image's 5 masks together). "seq" resamples the 18 sequences, which is stricter because frames within a time-lapse are correlated. W/L/T = cases where the first method is better / worse / equal.

| Comparison | Metric | Mean diff | 95% CI (img) | 95% CI (seq) | W / L / T |
|---|---|---:|---|---|---|
| (b) zero-shot − (a) Stage 1 | PSNR miss | +0.149 | [+0.145, +0.153] | [+0.132, +0.170] | 2920 / 30 / 0 |
| | SpecErr | +0.0144 | [+0.0136, +0.0152] | [+0.0121, +0.0197] | 63 / 2887 / 0 |
| (c) fine-tuned − (a) Stage 1 | PSNR miss | +0.362 | [+0.324, +0.400] | [+0.235, +0.543] | 2180 / 770 / 0 |
| | SSIM miss | +0.0030 | [+0.0029, +0.0032] | [+0.0022, +0.0040] | 2840 / 110 / 0 |
| | SpecErr | −0.0549 | [−0.0593, −0.0507] | [−0.0808, −0.0327] | 2607 / 343 / 0 |
| (c) fine-tuned − (b) zero-shot | PSNR miss | +0.213 | [+0.177, +0.250] | [+0.096, +0.384] | 1863 / 1087 / 0 |
| | SpecErr | −0.0694 | [−0.0742, −0.0647] | [−0.0980, −0.0474] | 2725 / 225 / 0 |
| (d1) FWSP 1 step − (c) | PSNR miss | −0.078 | [−0.131, −0.036] | [−0.212, −0.027] | 0 / 34 / 2916 |
| | SSIM miss | −0.0014 | [−0.0024, −0.0006] | [−0.0041, −0.0004] | 1 / 33 / 2916 |
| (d2) FWSP 2 steps − (c) | PSNR miss | −0.077 | [−0.131, −0.034] | [−0.212, −0.026] | 0 / 25 / 2925 |
| (d3) FWSP 3 steps − (c) | PSNR miss | −0.067 | [−0.120, −0.026] | [−0.188, −0.019] | 0 / 22 / 2928 |

Zero-shot DRUNet raises PSNR slightly but worsens the spectrum in 2,887 of 2,950 cases: the natural-image denoiser smooths SICM texture. Fine-tuning reverses this.

## Per fold (PSNR miss mean / SSIM miss / SpecErr)
| Fold | (a) Stage 1 | (b) zero-shot | (c) fine-tuned | (d1) FWSP 1 | (d3) FWSP 3 |
|---|---|---|---|---|---|
| 0 | 34.543 / 0.9653 / 0.1786 | 34.670 / 0.9667 / 0.1922 | 34.888 / 0.9695 / 0.1145 | 34.733 / 0.9663 / 0.1166 | 34.742 / 0.9663 / 0.1171 |
| 1 | 37.535 / 0.9809 / 0.1460 | 37.681 / 0.9818 / 0.1602 | 37.824 / 0.9836 / 0.0898 | 37.799 / 0.9831 / 0.0899 | 37.816 / 0.9835 / 0.0897 |
| 2 | 39.502 / 0.9834 / 0.1678 | 39.679 / 0.9842 / 0.1837 | 40.035 / 0.9859 / 0.1246 | 39.924 / 0.9844 / 0.1278 | 39.921 / 0.9844 / 0.1280 |

Fine-tuned DRUNet beats Stage 1 in all 3 folds. By mask recipe, it gains on 4 of 5 recipes (largest: random_rows_75, 34.93 → 35.59 dB). It is level on undersampled_2x (36.80 → 36.81 dB).

## Calibrated uncertainty on the same 2,950 cases (added on `pkg-102-submission`)
Challenge 1.2 scores calibrated uncertainty as well as the fill. This section adds probabilistic rows on exactly the cases above (same pack SHA-256 `a63842e7…f1724`, same `scar.py` masks and seeds, same folds). The Stage-1 rows are the committed Stage-1 reconstructions: their missing-pixel PSNR equals `k3_per_case_metrics.csv` on all 2,950 cases (largest difference 1.4e-14 dB). Script: `k3_uq_eval.py` (CPU, 4 processes, 356 s).

**Calibration, identical for every row:** for test fold k and mask recipe r, one scale c is fitted on the cases of the *other two folds* with recipe r, so that 90% of their missing pixels have |error| ≤ 1.645·c·u (each image weighted equally). The test fold never fits its own scale. Predictive distribution: Gaussian with mean = reconstruction, std = c·u.

| Method (reconstruction + raw uncertainty u) | PSNR miss mean | SpecErr | Cov90 raw | Cov90 calibrated (fold 0 / 1 / 2) | CalErr | CRPS (% of range) | 90% width (% of range) | u_r |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| Biharmonic (starter) + starter std (distance to nearest measured pixel × std of measured pixels) | 36.706 | 0.2056 | 0.999 | 0.902 (0.843 / 0.918 / 0.928) | 0.1107 | 0.502 | 2.53 | 0.050 |
| Biharmonic + local std (`method._biharmonic_raw_unc`: biharmonic-vs-linear disagreement, gradient × √gap distance) | 36.706 | 0.2056 | 0.856 | 0.903 (0.876 / 0.925 / 0.883) | 0.0637 | **0.387** | 1.86 | **0.615** |
| (a) Stage-1 Kalman-RTS + posterior std | **37.290** | 0.1592 | 0.939 | 0.899 (0.888 / 0.894 / 0.918) | 0.0979 | 0.397 | **1.67** | 0.561 |
| (c) DRUNet fine-tuned per fold | 37.652 | 0.1043 | not computed | not computed | — | — | — | — |

- **Cov90** = share of missing pixels whose true value lies within ±1.645 std of the fill (target 0.90; official `evaluate.py` definition). **CalErr** = mean |coverage − nominal| over the 50/80/90/95% bands. **CRPS** = closed-form Gaussian continuous ranked probability score divided by the image's data range (lower is better; it rewards intervals that are both narrow and correct). **u_r** = Pearson correlation between the uncertainty map and the actual absolute error on missing pixels (scale-free, so calibration does not change it).
- **What it shows:** out-of-fold calibration brings every method to 0.90 pooled coverage, but per fold it ranges from 0.843 to 0.928: sequences differ, so a scale fitted on other sequences is only approximately right on a new one. The starter's distance-only std is almost uninformative (u_r 0.050). Kalman-RTS fills better (+0.584 dB over biharmonic, 95% sequence CI [+0.322, +0.768]) and has the narrowest calibrated band, but the biharmonic local std tracks its own error better (u_r 0.615 vs 0.561) and wins CRPS in 2304 of 2,950 cases (Kalman − biharmonic CRPS = +0.0096% of range, CI [+0.0002, +0.0205]). Kalman's Gaussian band is well placed at 90% but less so at 50/80/95% (CalErr 0.098 vs 0.064).
- **Update (2026-12-16):** DRUNet calibrated uncertainty is now computed in [`../k3_drunet_uq/RESULTS.md`](../k3_drunet_uq/RESULTS.md) (mixed std: Cov90 0.899, CRPS 0.339%), and PConv-UNet-Unc was retrained per fold on the same 2,950 cases in [`../fairness_k3_pconv/RESULTS.md`](../fairness_k3_pconv/RESULTS.md) (37.914 dB, CRPS 0.342%). The two bullets below describe this file's state before those runs.
- **DRUNet uncertainty is not computed.** The three fine-tuned fold checkpoints are on the training workstation and not in this repository, so no DRUNet predictions exist here. Coverage cannot be derived from the committed per-case MSE. The natural next step is the same out-of-fold scale on top of Kalman's posterior std or the biharmonic local std around the DRUNet fill; it has not been run.
- **`PConv-UNet-Unc` V2 has no K=3 row on purpose.** Its training and Val sequences are test sequences in K=3 folds, so a K=3 row would leak. Its calibrated uncertainty is reported only on its own fixed split (`../RESULTS.md` §2: 160 cases from 32 sequence-disjoint development images, PSNR 36.25 dB, u_r 0.620, Cov90 0.935 with 132 of 160 cases ≥ 0.90). Those numbers are not comparable with this table.
- **Where the biharmonic local-std constants come from:** the weights in `method._biharmonic_raw_unc` (1.0, 0.55, smoothing 1.1, floor 0.005) were hand-set on Day 0–1 (commits `660db1d`, `27bf2f8`) during work on the earlier split. They were not fitted by an optimizer and are not refit per fold, but they were chosen after seeing images that are now K=3 test images. The biharmonic fill itself has no tuned parameters. The "every method starts from Stage 1" caveat above does not apply to these rows.
- The pure-stdlib replay recomputes every aggregate and bootstrap CI of this section from `k3_uq_per_case.csv` and checks that its Stage-1 rows equal the committed Stage-1 rows. The per-fold calibration scales (`k3_uq_results.json` → `cal_scales`) need the pixel data and are recomputed only by `k3_uq_eval.py`.

## Other negative result kept out of the package
*(An earlier exploratory two-stage residual-refiner branch was discarded during development and has no committed replay artifact in this package, so no numeric claim is made for it.)*

## Leakage and integrity checks (all folds)
| Check | Fold 0 | Fold 1 | Fold 2 |
|---|---|---|---|
| Initial state hash == pretrained hash | yes | yes | yes |
| NaN-poisoning: masked pixels set to NaN, full pipeline from raw input; max_diff over Stage 1, DRUNet, FWSP 1/2/3 | 0.0 (10 cases) | 0.0 (10 cases) | 0.0 (10 cases) |
| Outputs finite with NaN input | yes | yes | yes |
| Readout weights equal θ_k after every image | 715 / 715 | 1515 / 1515 | 720 / 720 |
| Whole-model hash after evaluation == after training | yes | yes | yes |
| GPU forward vs CPU functional readout, max abs diff (normalised units) | 1.4e-6 | 1.5e-6 | 1.4e-6 |
| FWSP null-space dimension (of 576) | 567 | 562 | 565 |
| FWSP gate accepts, step 1 / 2 / 3 | 16 / 11 / 10 | 12 / 8 / 6 | 6 / 6 / 6 |
| Training steps / time | 2520 / 238 s | 1620 / 154 s | 2520 / 240 s |

## Latency per case (2,950 cases)
| Stage | Median | Mean | p95 |
|---|---:|---:|---:|
| Stage-1 Kalman-RTS (CPU, 1 process) | 18.1 ms | 19.4 ms | 28.2 ms |
| 2 DRUNet forwards (real + self-masked input; RTX 3090, fp32 deterministic) | 83.1 ms | 81.8 ms | 97.8 ms |
| FWSP 1 step (CPU: patch extraction + 2-way CV gate + fit + readout conv) | 67.7 ms | 74.8 ms | 148.7 ms |
| FWSP 2 steps | 78.5 ms | 83.8 ms | 157.8 ms |
| FWSP 3 steps | 83.5 ms | 90.8 ms | 170.6 ms |

## Why FWSP fails here (interpretation, not separately tested)
The gate checks whether a readout edit reduces error on withheld observed rows. It accepted only 1.2% of cases (34 of 2,950), and every accepted edit made the missing rows worse. An edit that fits a few observed rows did not carry over to the true gaps. Likely reasons:
- Withheld observed rows sit next to real measured rows, which the true gaps do not.
- The 576-weight readout can absorb image-specific noise.

The gate kept the damage small, but the gate's withheld-row check did not predict missing-pixel error.

## Caveats
- **FWSP definition:** this row is an **AlphaEdit-style null-space projection ablation**. Only the abstract of arXiv:2611.34612v4 was read; the projector is a null-space projector of the fold's training readout features, not that paper's exact algorithm, so this result does not test that paper.
- **Stage-1 tuning:** the Kalman-RTS defaults and its outlier-line gate were tuned on the earlier train/val split, whose val sequences are now K=3 test sequences. This affects all rows, since every method starts from Stage 1.
- **Pretrained weights:** the DPIR `drunet_gray.pth` training data are natural images (from memory, not checked against the DPIR paper).
- **Image format:** 2022 RGB images have identical channels and are evaluated as one channel; PSNR and SSIM are unchanged by this.

## Files
| File | What it is |
|---|---|
| `k3_split_manifest.json` | Fold of every image and sequence |
| `k3_per_case_metrics.csv` | 17,700 rows: 2,950 cases × 6 methods, all metrics, MSE and data range |
| `k3_per_case_timing.csv` | Per-case latencies and FWSP gate decisions |
| `k3_results.json` | Aggregates, CIs, per-fold summaries, NaN-test details, run header |
| `k3_uq_per_case.csv` | 8,850 rows: 2,950 cases × 3 calibrated-uncertainty rows (point metrics, Cov90 raw/calibrated, CalErr, CRPS, width, u_r, calibration scale) |
| `k3_uq_results.json` | Their aggregates, per-fold/per-recipe summaries, paired bootstrap CIs, calibration scales, pack and `scar.py` SHA-256 |
| `k3_uq_eval.py` | Builds the two files above from the image pack (CPU, needs `../requirements.txt`) |
| `SHA256SUMS` | Hashes checked by `replay_k3.py --replay`; its own SHA-256 is pinned inside `replay_k3.py` |
| `replay_k3.py` | `--build <run_dir>` (numpy) and `--replay` (stdlib only; exit 0 = all match, exit 1 = tampered) |
| `colab_drunet_fwsp_k3.py`, `prepare_k3_pack.py` | The pipeline and the pack/fold builder |

Fold weights (FP16, 65 MB each, over the 35 MB repo budget) are not committed. They are on the RTX 3090 workstation (run directory `full/fold_k/`):

| Fold | SHA-256 |
|---|---|
| 0 | `861e719fed302d001e021b57992bf44ef2b9511ac9c54fc1ee736cc796f430e1` |
| 1 | `ddcf7c8592bbb23f7f8614a298a36167934c50bb90496a997cf3a54d5bbb4bbc` |
| 2 | `4248b95884b5286a6900fbed7bcb21f37b32286d870250bba870a4cf7af47a8d` |

The image pack SHA-256 is `a63842e7…f1724`.
