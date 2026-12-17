# Pre-registration: K=3 equal-footing control — PConv-UNet-Unc retrained per fold vs fine-tuned DRUNet (Challenge 1.2)

Status: **frozen before the real run.** This file and the two scripts in this folder are committed
together before any fold is trained. The run is executed once, with no tuning. Whatever comes out is
reported, including results that weaken earlier claims. Fairness audit fix #6.

## 1. Question

The committed K=3 table (`../drunet_fwsp_k3/RESULTS_K3.md`) and its uncertainty rows
(`../k3_drunet_uq/RESULTS.md`) compare a DRUNet that was fine-tuned on every fold's training
sequences against baselines that were never trained per fold. The host architecture of this project,
`PConvUNetUnc` (`../pconv_model.py`), is absent from the K=3 table: its only checkpoint was trained on
the old train/val split, whose images are K=3 test images in two of the three folds.

This control retrains `PConvUNetUnc` per fold under the same K=3 protocol and asks: on the same 2,950
out-of-fold cases, how does the per-fold PConv-UNet-Unc compare with the per-fold fine-tuned DRUNet
on missing-pixel PSNR, SSIM, spectrum error and calibrated uncertainty (CRPS)?

## 2. Data and folds (fixed)

- Image pack: `k3_pack.npz` (not committed), SHA-256 `a63842e7…1724`, the same pack as `k3_results.json`.
- Mask generator: official `scar.py`, SHA-256 `039e7e5a…cf59`, the same as `k3_uq_results.json`.
- Folds: `../drunet_fwsp_k3/k3_split_manifest.json` (18 sequences, 3 folds). Training set of fold k =
  every image whose sequence is not in fold k. The script asserts 0 shared sequences and 0 shared
  images between each fold's training set and test set.
- Evaluation cases: 590 images x 5 recipes (`undersampled_2x`, `undersampled_4x`, `random_rows_50`,
  `random_rows_75`, `line_gaps`), mask seed `42 + gidx*100 + recipe_index`: the same 2,950 cases and
  masks as `k3_per_case_metrics.csv`. Each case is filled only by the model of the fold that holds out
  its sequence.

## 3. Training (fixed; one run per fold)

Recipe = the logged V2 recipe in `../logs/train_log_v2.json`, with the changes forced by the K=3
protocol. The loss, dataset class, mask primitives, Kalman-RTS prior and EMA update are imported
unchanged from `../train_pconv_colab.py`; the loop is re-written only to remove validation-based
selection.

| Setting | Value | Source |
|---|---|---|
| Model | `PConvUNetUnc(base_ch=32, dropout=0.10)`, 6,805,898 parameters | log `config` |
| Initialisation | **fresh random init**, seed 102, identical in all 3 folds (state hash logged and checked) | task; seed from log |
| Stage 1 | 12 epochs, AdamW lr 2.5e-4, weight decay 1e-4, cosine to 1.5e-5, grad-clip 0.5 | epochs from log; lr recovered from the logged cosine values (2.46e-4 after epoch 1, 1.5e-5 at epoch 12) |
| Warm-up / EMA | 150-step linear warm-up from 0.15·lr; EMA decay 0.92 for epochs 1–2, then 0.985 | the script's own fresh-init branch |
| Stage 2 | 3 epochs, backbone and mean head frozen, only `head_scale` trained (AdamW 5e-4), loss = Laplace NLL + 0.35·(1 − Pearson) | log `stage2_unc_epochs`; script |
| Loss weights | w_rad_psd 0.022, w_fft 0.05, w_grad 0.55, w_lap 0.08, w_unc 0.12, w_corr 0.03 | log `loss_weights` |
| Crop / batch | 160 x 192 / 16 | crop from `../logs/train_v2_mps_stdout.txt`; batch size is not logged, so the script default 16 |
| Training masks | V2 mask primitives with balanced sub-groups (seq_2022-*: 18 masks per image, seq_gwy_0xx_1: 9, others: 5), seed `102*1000 + i*53 + k` | log `balanced_subgroups`; script |
| Checkpoint | **last state only**: EMA weights after epoch 12 (rounded to fp16 as in the script) → 3 stage-2 epochs → final weights, saved fp16 | task |
| Selection | **none**: no validation set, no early stopping, no test-based choice | task |
| Hardware | Apple-Silicon MPS, float32, one training process at a time; Kalman-RTS prior pre-computed with a 4-process CPU pool | |

**Known difference from the host checkpoint (stated before the run).** The committed host checkpoint
`weights/pconv_unet_unc_best.pt` was a V2 fine-tune (12 + 3 epochs) **warm-started from an 18-epoch V1
checkpoint** (`init_ckpt` in `train_log_v2.json`; V1 log: 18 epochs, seed 42), and its epochs were
selected on 84 validation images. This control trains 12 + 3 epochs from random weights, with no
selection. It therefore has about 15 of the host's 33 training epochs. DRUNet, by contrast, started
from pretrained natural-image weights and was fine-tuned for 15 epochs. The result answers "PConv
trained with the V2 recipe on equal K=3 footing", not "the host checkpoint on K=3".

## 4. Inference (fixed)

- Entry sanitisation: `y_in = where(mask, 0, y)`; ground truth is used only for metrics.
- Prior: `kalman_rts_reconstruct_2d(y_in, mask)` with its defaults: the same Stage-1 base as the K=3
  DRUNet rows and the same function that built the training priors.
- Fill: `pconv_reconstruct_2d(model, y_in, mask, sigma_cal_factor=1, tta=False, rts_out=prior)`, one
  identity forward, float32 on MPS, weights loaded from the saved fp16 file (the file whose SHA-256 is
  recorded). Observed pixels are copied from the input; missing pixels are clipped to the observed range.
- No flip TTA: DRUNet's committed fill is one identity forward. (In `train_log_v2.json`, TTA changed the
  validation PSNR by +0.005 dB.) No outlier-row gating beyond Kalman-RTS's own default; no WSM merge;
  no conformal fusion.

## 5. Uncertainty rows (fixed; both are reported)

| Row | Raw uncertainty u |
|---|---|
| `pc_sig` | PConv's own predicted scale head: `scale * observed_range * ln(10)/1.645` (Laplace scale → Gaussian-equivalent std) |
| `pc_het` | `method._biharmonic_raw_unc(y_in, mask, fill)` around the PConv fill: the same local-std map as DRUNet's `dru_het` row |

Calibration is identical to `k3_uq_eval.py` and `k3_drunet_uq_eval.py`: for test fold k and recipe r,
one scale is fitted on the other two folds' cases with recipe r (image-weighted 0.90 quantile of
|error|/u, divided by 1.645). Floor: u ≥ 1e-6 x observed range. Metrics per case: Cov90 (raw and
calibrated), CalErr (50/80/90/95%), Gaussian CRPS / data range, 90% width / data range, u_r.

Asymmetry disclosed: the quoted DRUNet CRPS 0.339% is `dru_mix`, the best of six DRUNet variants and the
only one with fitted mixture weights. PConv gets the two rows above and no more.

## 6. Point metrics (fixed)

`metrics_utils.compute_metrics` per case (same function as the committed table); aggregates:
missing-pixel PSNR mean and median, PSNR of the mean normalised MSE, SSIM (missing), spectrum error.

## 7. Comparisons (fixed)

Paired per case, 5,000 bootstrap resamples, seed 42, with the bit-exact `default_rng` port in
`replay_k3.py`; 95% CIs clustered by sequence (18 clusters, primary) and by image (590 clusters).

| ID | PConv row | Reference row | Metrics |
|---|---|---|---|
| P1 (headline, point) | PConv fill | `drunet_ft` (`k3_per_case_metrics.csv`) | PSNR, SSIM, SpecErr |
| P2 (context) | PConv fill | `stage1` Kalman-RTS | PSNR, SSIM, SpecErr |
| U1 (headline, UQ) | `pc_sig` | `dru_mix` | CRPS, CalErr, u_r, width90 |
| U2 (same-map parity) | `pc_het` | `dru_het` | same |
| U3, U4 | `pc_sig` vs `dru_het`; `pc_het` vs `dru_mix` | | same |
| U5–U8 (context) | `pc_sig`, `pc_het` | `kalman`, `bih_het` (`k3_uq_per_case.csv`) | same |

**Reading rule.** For each pair and metric: "PConv better" if the sequence-clustered 95% CI of
(PConv − reference) lies entirely on the better side of 0; "reference better" if it lies entirely on
the other side; otherwise "not resolved". Lower is better for SpecErr, CRPS, CalErr and width90;
higher is better for PSNR, SSIM and u_r.

## 8. Parity anchors and leakage checks (run inside the evaluation; the run fails on any miss)

1. Stage-1 Kalman-RTS PSNR recomputed for all 2,950 cases equals the committed `k3_per_case_metrics.csv`
   within 1e-9 dB (same images, masks and seeds).
2. The aggregate code applied to the committed `drunet_ft` rows reproduces `k3_results.json` within
   1e-12; the UQ aggregate applied to `dru_mix` reproduces `k3_drunet_uq_results.json` within 1e-12.
3. NaN poisoning: 10 cases per fold (30 total), every masked pixel set to NaN; the fill and both raw
   uncertainty maps must be identical (max |diff| == 0.0) and finite.
4. Fresh-init state hash identical in all three folds; every case evaluated by its own fold model.

## 9. Artefact rules

- The fp16 fold weights are written outside the repository, hashed (SHA-256 recorded in the results),
  used for evaluation and deleted afterwards. No `.pt` file is committed.
- A plumbing smoke test (a few images, a few steps, outputs outside the repository) is run before the
  real run; its numbers are not reported.
- A real-run restart is allowed only after a mechanical crash, with identical settings, and is logged.
- `replay_fairness_k3_pconv.py` (Python standard library only) re-checks every hash, case, parity
  anchor, aggregate and bootstrap CI.

## 10. Amendments (made before any model finished training; no result had been seen)

**A0 — launch priority (2026-12-16, 09:13).** The first launch inherited a lower CPU priority (nice +5)
from the shell. It was stopped during data pre-computation, before any training step, and relaunched at
normal priority with identical settings. Log kept: `logs/attempt1_aborted_nice5_train_fold_0.log`.

**A1 — numerical floor in the radial-PSD loss term (2026-12-16, 09:25).** The second launch stopped with a
non-finite loss at fold 0, epoch 1, batch 47 (`logs/attempt2_crashed_nonfinite_train_fold_0.log`).
Diagnosis (scratch scripts outside the repository): one 160 x 192 training crop in that batch is a
perfectly flat, saturated patch (every ground-truth pixel 1.0). `train_pconv_colab.radial_psd_loss` uses
the log floor `eps = 1e-12 * max(PSD_gt)`, which is 1e-42 for a flat crop. That is a float32 subnormal;
Apple MPS flushes it to 0, so `log10(0) = -inf` and the loss is infinite. On CPU the same term is finite
(39.7). Change: the driver replaces that one function with a copy whose floor is clamped to the smallest
normal float32 (1.18e-38). Checked on the failing batch: the term is bit-identical on MPS and on CPU for
all 15 non-flat crops; only the flat crop changes (MPS: inf → finite). The audited
`train_pconv_colab.py` is not edited. The training logs count flat crops per epoch (`flat_gt_crops`).
Every other setting is unchanged.

**Erratum to the A1 time stamp (added after the run).** The "09:25" in the A1 heading is wrong. A1 was committed at
2026-12-16 09:21:43 +01:00 (commit `2f01b47`). The run it governs (attempt 3) wrote its first log line at 09:22:19
(`logs/train_fold_0.log`). The protocol, `run_k3_pconv.py` and `run_all.sh` are unchanged between `2f01b47` and the
results commit (`git diff 2f01b47 <results commit> -- run_k3_pconv.py run_all.sh PREREGISTRATION.md` is empty,
apart from this erratum).
