# Challenge 1.2: Fill the Gaps — Probabilistic Microscopy Inpainting & Scan Prediction (EPFL)

> Legacy static-mask lineage sub-report retained on branch `pvs-hw-102-routed` (superseded as candidate headline by [`pvs_hw/RESULTS.md`](pvs_hw/RESULTS.md) and [`side_102_pvs_vs_ayar/RESULTS.md`](side_102_pvs_vs_ayar/RESULTS.md)).
> **Open BLOCKERs & disclosed limits:** (1) All numbers below are **development** (multi-look single-split 160-case and 45-frame evaluations across commits `745ceeb`, `78dc61a`, `d30261e` per `BLIND_LOOKS.md`; 0 blind server looks); (2) `PConv-UNet-Unc` V2 is a team Kalman-RTS-conditioned variant trained with `p=0.5` h/v flips and `160x192` random crops (not Ayar et al. 2025's architecture/loss; see `pvs_hw/RESULTS.md` §5 and `side_102b/RESULTS_AYAR_FAITHFUL.md` §6 for equal-footing K=3 10-recipe results and team re-implementations of Ayar et al. 2025); (3) Zenodo `24306933` has uncalibrated min-max counts (no nm/µm) and 0 real STEM images, all masks are retrospective (no closed-loop X/Y piezo scanner test), and early Day-0 history requires squashing before any public push (§1).

- **Challenge:** 1.2 — *Fill the Gaps: Probabilistic Microscopy Inpainting and Scan Prediction* (LBNI / IBI, EPFL)
- **Branch:** `pkg-102-submission` (unified Challenge 1.2 package). This file documents the static-mask lineage (Kalman-RTS, `PConv-UNet-Unc` V2, single-sweep online SICM, audit lines; weights byte-identical to `745ceeb`). Sibling results: `predict_to_omit/RESULTS.md` (2D hopping-mode planner) and `drunet_fwsp_k3/RESULTS_K3.md` (strict K=3 cross-validation, DRUNet Stage 2, calibrated uncertainty).
- **CPU judge replay of this file (`<= 10 min` contract; `--max-seconds 600` default, warns `> 120s`; ~50–90 s measured on a multi-core CPU):** `python3 spikes/1.2-epfl-inpainting/replay.py --replay`. It is **not** dependency-free: it needs Python 3.12 with the pinned `requirements.txt` stack below, including CPU `torch` (it runs the frozen PConv checkpoint). The only stdlib-only replay in this package is `drunet_fwsp_k3/replay_k3.py --replay`.
- **Pinned dependencies:** `spikes/1.2-epfl-inpainting/requirements.txt` (Python 3.12, `torch==2.11.0`, `numpy==2.4.2`, `scipy==1.17.1`, `scikit-image==0.26.0`, `tifffile==2026.4.11`, `Pillow==12.3.0`)
- **Core modules:**
  - `spikes/1.2-epfl-inpainting/make_benchmark.py` — Strictly sequence-disjoint 590-image Train/Val/Test split builder & official `scar.py` benchmark generator.
  - `spikes/1.2-epfl-inpainting/kalman_rts.py` — Scale-invariant (`[0, 1]` observed-pixel normalization, diffuse prior `p00=1e4` + corner std guard) 2D spatially-coupled Forward Kalman + Backward Rauch–Tung–Striebel (RTS) slow-scan smoother with Val-fitted leave-one-row-out innovation outlier-line gate (`detect_outlier_rows_2d`: `k_bound=3.5, k_int=6.0, iso_ratio=3.0`).
  - `spikes/1.2-epfl-inpainting/pconv_model.py` — Mask-renormalized Probabilistic Partial-CNN (`PConvUNetUnc`, 6,805,898 params, `13.66 MB` fp16 checkpoint in `weights/pconv_unet_unc_best.pt` byte-identical to `745ceeb`/`78dc61a`, `0` BatchNorm / `22` GroupNorm layers, SI-unit safe normalization).
  - `spikes/1.2-epfl-inpainting/train_pconv_colab.py` — Self-contained PyTorch V2 training script supporting CUDA and Apple Silicon MPS GPU (exact differentiable radial log10-PSD loss + 2D FFT amplitude + Sobel/Laplacian edge-gradient loss + detached Laplace NLL & Pearson correlation loss + frozen-backbone Stage-2 uncertainty refinement; embeds `train_val_pack.npz` SHA-256).
  - `spikes/1.2-epfl-inpainting/train_wsm_specialists.py`, `wsm_merge.py`, `eval_wsm_heldout.py` — Wave 3 Weight-Space Merging (WSM) suite: 4 specialist fine-tunes from shared `theta_0` (Train-only gradients, `rel_L2_drift <= 0.048`) merged cleanly from scratch via **Uniform Weight Soup**, **DARE-TIES**, and **7-group Layer-Wise Pure-NumPy CMA-ES** strictly on Val, with one frozen development evaluation & `CUTE-MRI` comparison (`artifacts/wsm_merge_recipe.json`, `artifacts/wsm_eval_summary.json`).
  - `spikes/1.2-epfl-inpainting/calibrate_masked.py` — Exact full-pixel Val-only fused uncertainty weight fitting (10 features incl. `top_row_target` & `near_gated_anchor`, shared identically with `biharmonic_cal` for 100% fairness) + empirical sequence-weighted **conformal-style per-pattern calibration** (using exact official `scar.py` `0::2` masks) + **self-consistent fixed-point `CUTE-MRI` precision-stopping calibration** saved to `artifacts/conformal_cal.json`.
  - `spikes/1.2-epfl-inpainting/fit_val_wave4.py`, `eval_single_sweep_heldout.py` — Val-only gate-threshold sweep (`logs/val_wave4_fit_stdout.txt`), Puglisi-inspired Val static heuristic fit (4 non-uniform Val-profile candidates), Idea 3 & Idea 4 Val kill-tests & hand-set controller checks (`artifacts/single_sweep_params.json`, `test_images_seen = 0`), and 45-frame development evaluation (`artifacts/single_sweep_frames_skip50.csv`, `artifacts/single_sweep_frames_skip75.csv`, `artifacts/single_sweep_summary.json`).
  - `spikes/1.2-epfl-inpainting/method.py` — Unified interface for all benchmarked methods (`linear`, `biharmonic` / fair `biharmonic_cal`, gated `kalman_rts`, gated `pconv_unet_unc` V2 with fused empirical conformal uncertainty, `pconv_mc_drop`), verified **Bragg-peakiness router** (`routed_reconstruct`, threshold `8.0`, executed directly on all 160 SICM cases and synthetic STEM), causal fixed-budget adaptive skipping against fair top/bottom-row-anchored baselines (`make_staggered_uniform_mask`, `make_random_rows_mask`, `make_puglisi_static_mask` Puglisi-inspired Val heuristic), **single-sweep online variable-spacing + optional exchangeable random audit lines** (`run_single_sweep_scan`, `certify_audit_lines_2d`, `revisits = 0`), and pixel-width precision-targeted stopping adapted from `CUTE-MRI` (`run_cute_mri_precision_stop`).
  - `spikes/1.2-epfl-inpainting/metrics_utils.py`, `eval_suite.py`, `replay.py` — Exact `evaluate.py` metric parity (`max |diff| = 0.0`) plus dual excluding-rows-0–3 PSNR (`compute_psnr_excl_top_rows`), per-case + image-clustered + sequence-clustered 95% bootstrap CIs (`5,000` resamples), per-image `cov90` distributions, and plain-CPU replay (pinned stack incl. CPU torch) with live-vs-committed CSV assertions (`<= 1e-3`, exact `cov90>=0.90` counts).
  - `spikes/1.2-epfl-inpainting/valency_notes.md` — Verified literature citations mapped strictly to implemented code.

---

## 1. Strictly Sequence-Disjoint Dataset Split & V2 Training Provenance

### Dataset, Attribution & Public-Push Hygiene
- **Dataset:** EPFL SICM Images Dataset — Zenodo record `24306933` (LBNI / IBI, EPFL), **590 real biological SICM images**, licensed **CC-BY-SA-4.0** (*Creative Commons Attribution-ShareAlike 4.0 International*). Full third-party license table is recorded in root `THIRD_PARTY.md`.
- **Starter Kit Reference:** `KalininGroup/2026_ML_for_Microscopy` (`1.2_Fill the Gaps`, **MIT License**, Copyright (c) 2026 Kalinin Group at UT Knoxville). Not vendored; `metrics_utils.py` re-implements `evaluate.py` formulas with verified `0.0` max absolute difference across 782 metric values.
- **ShareAlike Notice:** Compact development evaluation subsets committed inside `artifacts/replay_test_pack.npz` (2.46 MB, 32 evaluation images) and `artifacts/replay_adaptive_pack.npz` (4.42 MB, 48 evaluation time-lapse frames) are derivatives of Zenodo `24306933` and carry **CC-BY-SA-4.0**; original Python code in this repository is **MIT**.
- **Public-Push History Note:** The working tree is verified clean (`0` hits for secrets, personal/institutional email addresses, internal hostnames, or local home-directory paths). Early unpushed Day-0 commit `660db1d` contained a third-party institutional email and internal hostname in an earlier draft of `RESULTS.md` and **must be squashed before any public remote push**.
- **Data Gap & Sequence-ID Caveat:** Zenodo `24306933` contains **0 real STEM images** (all 590 images are biological SICM with Bragg peakiness `1.18–3.37`). Because the raw TIFF files have empty `ImageDescription`/`DateTime` tags, sequence identity rests on filename rules (`make_benchmark.py`); template-matching audits confirmed no near-duplicate leak between `seq_gwy_0xx_1` (train) and `seq_gwy_0xx_2` (test), though whether `(2)` re-imaged the same sample in a later session cannot be ruled out from metadata alone.

### Zero-Overlap Sequence-Disjoint Split (`artifacts/split_manifest.json`)
Adjacent-frame correlation audits merged two midnight-crossing continuous live-cell time-lapses (`2020-06-09`→`10`→`11`, cross-midnight `r = 0.981–0.993`; `2020-06-16`→`17`, `r = 0.993`) into atomic sequences, yielding **18 disjoint physical sequences** (`train ∩ val = ∅`, `train ∩ test = ∅`, `val ∩ test = ∅`, asserted in `make_benchmark.py` and `replay.py`):

| Split | Images | Sequences | Included Sequences & Formats | Role |
|---|---:|---:|---|---|
| **Train** | `380` | `7` | `seq_2020_06_09_11` (270, 200×300 u16 PNG), `seq_gwy_0xx_1` (80, 200×300 u16 TIFF), 5× `2022-*` days (30, 256×256×3 u8) | Neural weight training & WSM specialist fine-tuning only |
| **Val** | `84` | `4` | `seq_2020_06_16_17` (57, 200×300 u16 PNG), `seq_2020_06_05` (21, 200×300 u16 PNG), 2× `2022-*` days (6, 256×256×3 u8) | Early stopping, WSM merge optimization, fused uncertainty weights, empirical conformal-style quantiles, adaptive & fixed-point CUTE-MRI calibration |
| **Test (Development Split)** | `126` | `7` | `seq_2020_06_04` (43, 200×300 u16 PNG), `seq_gwy_0xx_2` (46, 200×300 u16 TIFF), `seq_gwy_xx_256` (27, **non-training-resolution** 256×256 u16 TIFF), 4× `2022-*` days (10, 256×256×3 u8) | Sequence-disjoint evaluation split excluded from training gradients, early stopping, WSM search, and calibration (`development`, multi-look across commits per `BLIND_LOOKS.md` §4) |

### `PConv-UNet-Unc` V2 Training Provenance (Local Apple Silicon MPS GPU)
- **Data pack integrity:** Strictly loaded `train_val_pack.npz` (`380` train + `84` val, `0` test images), SHA-256 `915e2951cda7c7deb0aae7cfe33e5bbb5e5f15296f1409a452dbc151423ce6f4` recorded inside `weights/pconv_unet_unc_best.pt`.
- **V2 upgrades over V1:** Warm-started from V1 (`base_ch=32`, `6,805,898` params, `13.66 MB` fp16) on Apple Silicon MPS GPU for **12 spectral-balanced fine-tuning epochs + 3 frozen-backbone Stage-2 uncertainty-head refinement epochs** (`22.1 min`, `logs/train_log_v2.json`; loss weights `w_rad_psd=0.022`, `w_lap=0.08` hand-selected to balance PSNR and spectral fidelity):
  - Subgroup-balanced mask generation (`2,610` train pairs across `2020`, `gwy_0xx_1`, and `2022-*`).
  - Exact differentiable **radial log10-PSD consistency loss** (`w_rad_psd=0.022`, matching `evaluate.py`'s radial PSD formula) + 2D FFT log-magnitude loss (`w_fft=0.05`) + Sobel & Laplacian edge-gradient loss (`w_grad=0.55`, `w_lap=0.08`) + L1 + per-image RMSE + bounded log-MSE + detached Laplace NLL (`w_unc=0.12`) & vectorized scale-error Pearson correlation loss (`w_corr=0.03`).
- **Val progression (420 Val cases = 84 Val images × 5 masks; Val drove early stopping and calibration):** V1 init `42.271 dB` (`spec 0.2527`, `u_r 0.540`) → Ep 9 EMA `42.329 dB` (`spec 0.2460`, `u_r 0.556`) → Stage-2 unc + 2-way flip TTA **`42.334 dB`** (`+0.839 dB` over Kalman-RTS `41.495 dB`; `u_r = 0.5552`).
- **Idea 1 Provenance & Val-Only Kill-Test (weights `weights/pconv_unet_unc_best.pt` unchanged):**
  - **Provenance disclosure (closes V3.6 R4):** The odd top-row artifact was first observed in development test-split error diagnostics (Scout B error anatomy) and then independently confirmed on the 84 Val images before any Val-only gate or uncertainty fitting.
  - **Fact 2 check on 84 Val images:** **`82 / 84` (`97.6%`, `>= 50%` pass bar)** have top-row vs row-1 RMS jump `> 3×` the interior adjacent-row median (median ratio `12.27×`, mean top-row jump `8.33%` of height range vs `0.66%` interior median; `21/21` `seq_2020_06_05`, `57/57` `seq_2020_06_16_17`, `2/2` `seq_2022-02-18`, `2/4` `seq_2022-04-19`).
  - **Committed Val-only gate-threshold sweep (`fit_val_wave4.py` -> `logs/val_wave4_fit_stdout.txt`, closes V3.6 R1):** Across all 420 Val official `scar.py` cases (`0` Test images), `no_gate` Kalman-RTS scores `41.431 dB` overall (`41.505 dB` at `4×`); gated `k_bound ∈ [2.5, 5.0]` forms a flat Val plateau of `42.104–42.121 dB` (`+0.674` to `+0.690 dB`; `4×: 43.723–43.786 dB`, **`+2.253 dB`** at committed `k_bound=3.5, k_int=6.0, iso_ratio=3.0` -> `42.117 dB`, invariant to `0.000 dB` across `k_int ∈ [4.0, 10.0]`). On Val `4×`, the gate lifts Linear `+2.483 dB` (`>= +0.5 dB` PASS), Kalman-RTS `+2.253 dB`, and `PConv-UNet-Unc` `+0.987 dB` (`>= +0.3 dB` PASS; `+0.328 dB` overall, all 5 masks positive, `0` mask losses `> 0.05 dB`).
  - **Two mask/observed-scale uncertainty features (`top_row_target`, `near_gated_anchor`) on 420 Val cases (exact full-pixel L-BFGS-B):** Val gated `u_r` rises **`+0.0121`** (`0.5600 -> 0.5721`, `>= +0.010` PASS) with Val mean 90% width up **`+1.6%`** (`0.00503 -> 0.00511`, `<= +10%` PASS) and Val top-row `cov90` rising **`0.449 -> 0.797`**. For 100% fairness, `biharmonic_cal` receives the identical two features fitted on the same 420 Val cases (`w_top=0.1618, w_ng=0.0456`, Val `u_r: 0.5727 -> 0.5811`).

---

## 2. Static Development Test Benchmark (`n = 160` = 32 Evaluation Images × 5 Mask Families)

Evaluated on a deterministic stratified sample of **32 development evaluation images** (8 evenly spaced from each of the 4 sequence-disjoint test subgroups: `seq_2020_06_04`, `seq_gwy_0xx_2`, non-training-resolution `seq_gwy_xx_256`, and `seq_2022_test`) × **5 official `scar.py` mask families** = **160 scarred development cases** (**scored across 3 commits: `745ceeb`, `78dc61a`, and `d30261e`**, with weights byte-identical to `745ceeb` and all fitted calibration/gate parameters frozen on Val only). Note: MSE pools 16-bit and 8-bit (`seq_2022_test`) images, so PSNR (scale-invariant) and per-subgroup breakdowns are primary. Both **official Missing PSNR** and **excluding rows 0–3 (`-r0..3`) PSNR** are reported in every table. All 160 `pconv_unet_unc` reconstructions are executed directly through `routed_reconstruct` in both `eval_suite.py` and `replay.py` (`0/160` routed to STEM).

### Overall Comparison (`PConv-UNet-Unc` V1 vs **V2 + Idea 1 Gate/UQ** + All Baselines)

| Method | Official PSNR (dB) ↑ | Excl. `r0..3` (dB) ↑ | Whole-Img PSNR (dB) ↑ | SSIM ↑ | Grad `r` ↑ | SpecErr ↓ | Unc `r` ↑ | Rel. 90% Width ↓ | `cov90` mean (`≥0.90` imgs) | `cov90` `[min / p05 / p10 / med / p90 / max]` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1. `linear` (1D vertical + naive EDT) | `34.72` | `36.60` | `38.02` | `0.9723` | `0.7280` | `0.1962` | `0.0591` | `0.3094` | `0.999` (`160/160`) | `[0.992 / 0.995 / 0.997 / 0.999 / 1.000 / 1.000]` |
| 2. `biharmonic` (starter-kit + naive EDT) | `34.98` | `36.86` | `38.28` | `0.9733` | `0.7377` | `0.2357` | `0.0593` | `0.3094` | `0.999` (`160/160`) | `[0.991 / 0.995 / 0.997 / 0.999 / 1.000 / 1.000]` |
| 2b. `biharmonic_cal` (fair +2 top/gated feats) | `34.98` | `36.86` | `38.28` | `0.9733` | `0.7377` | `0.2357` | **`0.6459`** | `0.0103` | `0.897` (`80/160`) | `[0.799 / 0.855 / 0.867 / 0.900 / 0.926 / 0.969]` |
| 3. `kalman_rts` (RTS + innovation gate) | `35.35` | `36.97` | `38.65` | `0.9741` | `0.7553` | **`0.1804`** | `0.5703` | `0.0132` | `0.950` (`141/160`) | `[0.823 / 0.868 / 0.894 / 0.961 / 0.984 / 0.993]` |
| 4a. `pconv_v1` (V1 Val-scalar, ungated) | `36.06` | `37.93` | `39.36` | `0.9782` | `0.7824` | `0.2126` | `0.6135` | `0.0101` | `0.912` (`117/160`) | `[0.668 / 0.808 / 0.843 / 0.928 / 0.963 / 0.986]` |
| 4b. `pconv_mc_drop` (V2 + MC-Dropout `K=8`) | `36.12` | `37.97` | `39.42` | `0.9784` | `0.7866` | `0.1807` | `0.5345` | `0.0002` | `0.039` (`0/160`) | `[0.016 / 0.020 / 0.022 / 0.034 / 0.061 / 0.149]` |
| 4c. `pconv_v2_marginal` (V2 gated + marginal) | **`36.25`** | **`38.02`** | **`39.55`** | **`0.9787`** | **`0.7883`** | `0.1836` | `0.6204` | **`0.0077`** | `0.909` (`91/160`) | `[0.786 / 0.834 / 0.846 / 0.917 / 0.967 / 0.987]` |
| 4d. `pconv_ss_cal` (V2 gated + holdout damp) | **`36.25`** | **`38.02`** | **`39.55`** | **`0.9787`** | **`0.7883`** | `0.1836` | `0.6077` | `0.0086` | `0.904` (`96/160`) | `[0.789 / 0.840 / 0.857 / 0.909 / 0.942 / 0.969]` |
| **4. `pconv_unet_unc` V2 (routed + gated + conformal)** | **`36.25`** | **`38.02`** | **`39.55`** | **`0.9787`** | **`0.7883`** | `0.1836` | `0.6204` | **`0.0091`** | **`0.935` (`132/160`)** | **`[0.846 / 0.880 / 0.889 / 0.941 / 0.980 / 0.993]`** |

### Paired Bootstrap 95% CIs (`5,000` Resamples): Per-Case, Image-Clustered (`32` Imgs), & Sequence-Clustered (`7` Seqs)

| Comparison (`PConv-UNet-Unc` V2 minus Baseline) | Paired ΔPSNR | Per-Case 95% CI (`n=160`) | Image-Clustered CI (`32` imgs) | Sequence-Clustered CI (`7` seqs) | PSNR Wins | ΔSSIM | ΔSpecErr ↓ | ΔUnc `r` ↑ |
|---|---:|---|---|---|---:|---:|---:|---:|
| vs `linear` | **`+1.53 dB`** | `[+1.17, +1.94]` | `[+1.08, +1.97]` | `[+1.27, +1.90]` | **`140 / 160`** (`87.5%`) | **`+0.0064`** | **`-0.0126`** | **`+0.5612`** |
| vs `biharmonic` (starter-kit) | **`+1.27 dB`** | `[+0.88, +1.70]` | `[+0.84, +1.73]` | `[+1.04, +1.74]` | **`138 / 160`** (`86.3%`) | **`+0.0054`** | **`-0.0521`** | **`+0.5611`** |
| vs `biharmonic_cal` (fair +2 feats) | **`+1.27 dB`** | `[+0.88, +1.70]` | `[+0.84, +1.73]` | `[+1.04, +1.74]` | **`138 / 160`** (`86.3%`) | **`+0.0054`** | **`-0.0521`** | `-0.0255` |
| vs `kalman_rts` (gated RTS) | **`+0.90 dB`** | `[+0.78, +1.02]` | `[+0.74, +1.06]` | `[+0.72, +1.12]` | **`149 / 160`** (`93.1%`) | **`+0.0046`** | `+0.0032` | **`+0.0501`** |
| vs `pconv_v1` (ungated V1 ablation) | **`+0.19 dB`** | `[-0.03, +0.44]` | `[-0.10, +0.52]` | `[+0.05, +0.48]` | `92 / 160` (`57.5%`) | **`+0.0005`** | **`-0.0289`** | **`+0.0068`** |

*Note on Idea 1 impact (zero weight changes):* Adding the Val-fitted Kalman innovation outlier-line gate and top-row-aware uncertainty lifts `pconv_unet_unc` official PSNR from `36.12 -> 36.25 dB` (`+0.13 dB` overall; **`+0.69 dB` at `4×`: `36.83 -> 37.52 dB`**), cuts `spectrum_error` from `0.1982 -> 0.1836` (now **beating `linear 0.1962` overall by `-0.0126`**), raises top-row 90% coverage at `2×` from `61% -> 83.4%`, improves worst-tail `p05` (`0.876 -> 0.880`) and `min` (`0.836 -> 0.846`) coverage at identical `0.0091` mean width, and lifts `kalman_rts` by `+0.33 dB` (`35.02 -> 35.35 dB`, `4×: +1.44 dB`, `SpecErr: 0.2015 -> 0.1804`). Tradeoffs & regressions observed honestly on test (closes V3.6 R2): (i) on `2×` (where row 0 is already missing), gating row 1 on a subset of test images trims `2×` PSNR from `36.08 -> 35.86 dB` (`-0.22 dB`), while `2×` excluding rows 0–3 stays `39.28 dB`; (ii) overall `pconv_unet_unc` `u_r` dipped slightly from **`0.6248 -> 0.6204`** (`-0.0044`), driven by eliminating the large predictable row-1..3 anchor error at `4×` (`0.6985 -> 0.6407`) while lifting `u_r` on `2×`, `r50`, and `r75`; (iii) images with `cov90 >= 0.90` fell from **`140 -> 132` of `160`** (`2×: 32 -> 26`, `random_rows_50: 29 -> 22`, `line_gaps: 32 -> 29`; `2×` mean `cov90: 0.950 -> 0.933`) while improving `p05` and `min`; and (iv) giving `biharmonic_cal` the identical two Val-fitted features raises its `u_r` from `0.6334 -> 0.6459` (at `80/160` `cov90>=0.90` vs our `132/160`).

### Per-Pattern Development Breakdown (`32` Evaluation Images per Pattern)

| Mask Pattern | `linear` Official (`-r0..3`) | `biharm` Official (`-r0..3`) | `kalRTS` Official (`-r0..3`) | **`PConv V2`** Official (`-r0..3`) | Δ vs Bih `[95% CI]` (Wins) | SpecErr (`Lin` / **`P2`**) | `u_r` (`Bcal` / **`P2`**) | `P2` `cov90` (`≥0.90` / `p05`) |
|---|---:|---:|---:|---:|---|---|---|---|
| `undersampled_2x` | `35.52` (`38.40`) | `35.69` (`38.58`) | `35.46` (`38.59`) | **`35.86`** (**`39.28`**) | `+0.17 [-0.11,+0.43]` (`24/32`) | `0.2274` / **`0.2094`** | `0.5834` / `0.5830` | `0.933` (`26/32`, `p05=0.863`) |
| `undersampled_4x` | `34.55` (`36.59`) | `34.73` (`36.71`) | `36.28` (`37.09`) | **`37.52`** (**`38.33`**) | `+2.79 [+1.44,+4.45]` (`30/32`) | `0.2144` / **`0.1624`** | **`0.7251`** / `0.6407` | `0.927` (`25/32`, `p05=0.886`) |
| `random_rows_50` | `34.38` (`36.43`) | `34.49` (`36.56`) | `35.01` (`36.79`) | **`35.84`** (**`37.75`**) | `+1.35 [+0.76,+2.11]` (`29/32`) | `0.1981` / **`0.1858`** | **`0.6467`** / `0.6259` | `0.922` (`22/32`, `p05=0.858`) |
| `random_rows_75` | `31.69` (`33.41`) | `32.45` (`34.25`) | `32.10` (`33.96`) | **`33.32`** (**`35.50`**) | `+0.88 [+0.33,+1.35]` (`27/32`) | **`0.2982`** / `0.3233` | `0.6002` / **`0.6035`** | `0.953` (`30/32`, `p05=0.901`) |
| `line_gaps` | `37.47` (`38.16`) | `37.51` (`38.21`) | `37.88` (`38.39`) | **`38.69`** (**`39.25`**) | `+1.17 [+0.62,+1.97]` (`28/32`) | `0.0432` / **`0.0371`** | **`0.6740`** / `0.6487` | `0.942` (`29/32`, `p05=0.895`) |

*Spectral fidelity:* Combining V2's differentiable radial log10-PSD loss with Idea 1's outlier-line gate cuts `spectrum_error` to **`0.1836`** (`-0.0289` vs V1 `0.2126`), beating `biharmonic` (`0.2357`) and **`linear` (`0.1962`) overall** and on 4 of 5 mask patterns (trailing `linear` only on `random_rows_75`, and trailing gated `kalman_rts 0.1804` by `+0.0032` overall).

### Zero-Shot Generalization Across All 4 Development Subgroups (`40` Cases Each) & Non-Like-for-Like Ayar (2025) Reference

| Development Test Subgroup (Format) | `linear` (Miss / Full dB) | `biharmonic` (Miss / Full dB) | `kalman_rts` (Miss / Full dB) | `pconv_v1` (Miss / Full dB) | **`pconv_v2`** (Miss / Full dB; SSIM) |
|---|---:|---:|---:|---:|---:|
| `seq_2020_06_04` (200×300 u16 live cell) | `37.59 / 40.87` | `38.00 / 41.27` | `38.02 / 41.29` | `39.08 / 42.35` | **`39.31 / 42.58`** (`0.9884 / 0.9890`) |
| `seq_gwy_xx_256` (256×256 u16, non-train res.) | `36.37 / 39.70` | `36.92 / 40.25` | `37.07 / 40.40` | `37.73 / 41.05` | **`37.89 / 41.22`** (`0.9901 / 0.9908`) |
| `seq_2022_test` (256×256×3 u8 TIFF) | `33.62 / 36.97` | `33.60 / 36.95` | `34.53 / 37.89` | `34.89 / 38.24` | **`35.26 / 38.61`** (`0.9780 / 0.9799`) |
| `seq_gwy_0xx_2` (noisy 200×300 u16 TIFF) | `31.30 / 34.56` | `31.38 / 34.64` | `31.77 / 35.02` | `32.53 / 35.79` | **`32.53 / 35.78`** (`0.9582 / 0.9611`) |

**Transparent comparison against Ayar et al. (*Small Methods* 2025, `10.1002/smtd.202501080`) — data, masks, and scoring differ (not like-for-like):**

| Source | Scoring Scope | Dataset & Split | Masks Evaluated | PSNR (dB) | SSIM | Code / Weights |
|---|---|---|---|---:|---:|---|
| **Ours (`PConv-UNet-Unc` V2, `seq_2020_06_04`)** | **Missing pixels only** (`evaluate.py`) | Zenodo `24306933` (590 imgs), sequence-disjoint development live cell | 5 `scar.py` patterns (incl. 75% skip) | **`39.31`** | `0.9884` | Public in repo (`13.66 MB`) |
| **Ours (`PConv-UNet-Unc` V2, `seq_2020_06_04`)** | **Whole image** (`full_PSNR`) | Same development live-cell sequence (`40` cases) | Same 5 `scar.py` patterns (incl. 75% skip) | **`42.58`** | `0.9890` | Public in repo |
| **Ayar et al. (2025)** (PMID `41078001`, PMC12716206 Sec. 2.3) | Whole-image equations (no skip % stated for Fig. 3f; 30% mask on fixed cells gives 43 dB) | 815 greyscale 256×256 imgs (6 cell types, 10% test; split unit unstated) | Different masks (not `scar.py` 75% skip) | `~39.30` *(reported MSE `8e-5` implies `40.97` dB)* | `0.9919` | Not released |

---

## 2b. Wave 3 Bonus Ablation: Weight-Space Merging (WSM) on `PConv-UNet-Unc` (`train_wsm_specialists.py`, `wsm_merge.py`, `eval_wsm_heldout.py`)

To test whether gradient-free Weight-Space Merging can close `745ceeb`'s remaining Pareto gaps (`SpecErr` vs `Linear 0.1962`, `u_r` vs `biharmonic_cal 0.6334`) with **zero extra inference latency** (`13.66 MB` fp16, `0` BatchNorm / `22` GroupNorm layers verified in `wsm_merge.py`), we branched **4 specialist fine-tunes** (`6` epochs each on Apple Silicon MPS, low LR `2.5e-5`–`9e-5` + cosine decay + EMA, strictly on the 380-image Train split, `test_images_seen = 0`, **0 Val images in gradients; Val used for epoch selection**, staying in the linear mode-connectivity basin `rel_L2_drift = 0.012–0.048`):
- `ckpt_psnr`: Charbonnier + per-image RMSE + log-MSE + windowed SSIM (zero spectral loss).
- `ckpt_spec`: `10×` radial log10-PSD (`0.22`) + 2D FFT (`0.18`) + Laplacian (`0.30`) + Sobel gradient (`0.65`).
- `ckpt_unc`: Heteroscedastic Laplace NLL + closed-form Laplace CRPS + masked Pearson + error-weighted pairwise ranking with differential LR on `dec1`/`head_scale` and active Dropout2d.
- `ckpt_heavy`: Heavy-scar mask pool (`40% random_rows_75`, `30% undersampled_4x`, `20% line_gaps`, `10% mixed_hard`).

We compared three fresh MIT merging methods optimized **strictly on the 84-image Val split** (`artifacts/wsm_merge_recipe.json`):
1. **Uniform Weight Soup** (Wortsman et al., ICML 2022)
2. **DARE-TIES** (Yadav et al., NeurIPS 2023; Yu et al., ICML 2024; Val grid sweep selected `drop_p=0.0, density=1.0, lam=0.5`)
3. **Layer-Wise CMA-ES Evolutionary Merging** (Akiba et al., *Nature Machine Intelligence* 2025; pure-NumPy Hansen 2016 CMA-ES, `28` generations × `12` population = `336` Val evals over 7 semantic layer groups: `encoder_shallow`, `encoder_deep`, `bottleneck`, `decoder_deep`, `decoder_shallow`, `head_mu`, `head_scale`; selected as Val winner with `Pareto = +8.095` on full 420-case Val TTA vs `theta_0 0.000`, `ckpt_psnr +3.449`, `Uniform Soup -5.039`, `DARE-TIES -3.104`).

After freezing all 8 checkpoints and their Val-only calibrations (`tmp/wsm_cals/`, `test_images_seen = 0`), we ran **one frozen development evaluation comparison** on the pre-Idea-1 (`78dc61a`) evaluation setup (`n = 160` static + `45` fixed-point `CUTE-MRI` frames; `artifacts/wsm_eval_summary.json`). **Replay disclosure:** the 7 specialist and merged checkpoint rows below are **JSON-only** (`artifacts/wsm_eval_summary.json`) because their 8 intermediate checkpoints (`~109 MB`) live in the git-ignored `tmp/` directory and are not committed to the repository, so those 7 rows cannot be replayed directly from the repo without re-running `train_wsm_specialists.py` and `wsm_merge.py` (the kept `theta_0` weights in `weights/pconv_unet_unc_best.pt` remain byte-identical to `745ceeb`/`78dc61a` and are replayed live).

### Frozen Development Evaluation Comparison (`n = 160`, 7 Sequence-Disjoint Test Sequences)

| Method | Missing PSNR (dB) ↑ | Whole-Img PSNR (dB) ↑ | SSIM ↑ | SpecErr ↓ | Unc `r` ↑ | `cov90` mean (`≥0.90`, `p05`) |
|---|---:|---:|---:|---:|---:|---|
| `linear` | `34.72` | `38.02` | `0.9723` | `0.1962` | `0.0591` | `0.999` (`160/160`, `0.995`) |
| `biharmonic_cal` | `34.98` | `38.28` | `0.9733` | `0.2357` | `0.6334` | `0.894` (`67/160`, `0.849`) |
| `kalman_rts` | `35.02` | `38.32` | `0.9738` | `0.2015` | `0.5908` | `0.953` (`145/160`, `0.877`) |
| **`theta_0 (745ceeb)` [KEPT]** | `36.12` | `39.42` | `0.9786` | `0.1982` | `0.6248` | `0.942` (`140/160`, `0.876`) |
| `ckpt_psnr` (specialist 1) | `36.18` | `39.48` | **`0.9788`** | `0.2115` | `0.6375` | `0.937` (`132/160`, `0.867`) |
| `ckpt_spec` (specialist 2) | `35.64` | `38.94` | `0.9772` | **`0.1299`** | `0.6106` | `0.948` (`144/160`, `0.880`) |
| `ckpt_unc` (specialist 3) | `36.10` | `39.40` | `0.9786` | `0.1991` | `0.6263` | `0.940` (`133/160`, `0.879`) |
| `ckpt_heavy` (specialist 4) | `35.98` | `39.29` | `0.9781` | `0.1500` | `0.6117` | **`0.948`** (`146/160`, `0.889`) |
| `uniform_soup` (WSM-1) | `36.09` | `39.39` | `0.9785` | `0.1767` | `0.6166` | `0.943` (`143/160`, `0.877`) |
| `dare_ties` (WSM-2) | `36.11` | `39.41` | `0.9786` | `0.1838` | `0.6190` | `0.941` (`140/160`, `0.869`) |
| **`cma_es_layerwise` (WSM-3, Val winner)** | **`36.19`** | **`39.49`** | `0.9786` | `0.2126` | **`0.6444`** | `0.933` (`133/160`, `0.860`) |

### Paired Clustered 95% CIs (`n = 160`): Val-Selected `cma_es_layerwise` vs Baselines

| Comparison (`cma_es_layerwise` minus Baseline) | ΔMissPSNR (Img CI / **7-Seq CI**) | Wins | ΔSpecErr ↓ (**7-Seq CI**) | ΔUnc `r` ↑ (**7-Seq CI**) |
|---|---|---:|---|---|
| vs `theta_0 (745ceeb)` | **`+0.071 dB`** (`[-0.028, +0.168]` / **`[+0.010, +0.165]`**) | `86/160` | `+0.0144` (`[+0.0005, +0.0245]`) | **`+0.0196`** (**`[+0.0144, +0.0217]`**) |
| vs `linear` | **`+1.469 dB`** (`[+1.216, +1.701]` / **`[+1.265, +1.664]`**) | `151/160` | `+0.0164` (`[-0.0042, +0.0310]`) | **`+0.5853`** (**`[+0.4790, +0.6477]`**) |
| vs `biharmonic_cal` | **`+1.215 dB`** (`[+0.986, +1.453]` / **`[+1.053, +1.421]`**) | `148/160` | **`-0.0232`** (**`[-0.0283, -0.0168]`**) | **`+0.0110`** (`[-0.0143, +0.0259]`) |
| vs `kalman_rts` | **`+1.176 dB`** (`[+0.934, +1.408]` / **`[+1.030, +1.369]`**) | `148/160` | `+0.0111` (`[-0.0072, +0.0238]`) | **`+0.0535`** (**`[+0.0253, +0.0713]`**) |

### Honest Keep/Kill Verdict & Scientific Finding
- **What WSM proved (zero extra inference cost):** All three WSM recipes sit on the non-dominated Pareto frontier (`dominated_by = []`). **Layer-Wise CMA-ES** has the highest point estimate across `theta_0`, every single specialist, `Uniform Soup`, `DARE-TIES`, and `biharmonic_cal` on **both `MissPSNR` (`36.19 dB`, `+0.071 dB` vs `theta_0`, 7-seq CI `[+0.010, +0.165]`, image-clustered CI `[-0.028, +0.168]` includes 0, `+0.01 dB` over `ckpt_psnr`) and `u_r` (`0.6444`, `+0.0196` vs `theta_0`, 7-seq CI `[+0.0144, +0.0217]`; `+0.0110` over `biharmonic_cal`, though both image `[-0.0055, +0.0254]` and 7-seq `[-0.0143, +0.0259]` CIs include 0)**, and achieves `45/45` (`100%`) frame-level `>=0.90` coverage on `CUTE-MRI` (`44.99 dB`, `44/45` wins, `54.1%` skip, `8/45` cap70 hits). Conversely, **Uniform Soup** (`SpecErr 0.1767`, `143/160`) and **DARE-TIES** (`SpecErr 0.1838`, `140/160`) beat `Linear` (`0.1962`) on `SpecErr` while preserving or improving `cov90`.
- **Honest Keep/Kill Decision — KEEP `745ceeb` weights untouched:** Because `cma_es_layerwise` regresses `SpecErr` (`0.1982 -> 0.2126`, `+0.0144`), static `cov90 >= 0.90` (`140/160 -> 133/160`, `p05 0.876 -> 0.860`), and `CUTE-MRI` Full PSNR (`45.42 -> 44.99 dB`, `44/45` vs `45/45` wins), and no single merged point strictly dominates `theta_0` on all four axes simultaneously without a regression, we follow the strict Keep/Kill rule: **keep `745ceeb` `weights/pconv_unet_unc_best.pt` untouched** as the balanced production checkpoint and ship the complete WSM ablation code, recipes, and frontier results.

---

## 3. Empirical Real-Mask Conformal-Style Calibration (`calibrate_masked.py`)

Replaces Day-0's non-exchangeable holdout scaling with **empirical sequence-weighted conformal-style per-pattern calibration** adapted from `im2im-uq` (Angelopoulos et al. 2022) using heuristic `1/n_seq` sequence weighting with Kish $n_{\text{eff}}$ level adjustment. On all `n = 84` Val images (`n_seq = 4`, Kish $n_{\text{eff}} = 19.6$, **0 test images**) carrying masks drawn from the exact official `starter_kit/scar.py` test generator (`0::2` on `undersampled_2x`):
- Shared exact full-pixel Val-fitted fusion weights (`pc_std: 0.5039, obs_rough: 0.2875, top_row_target: 0.1244, dis_lin_smooth: 0.0640, near_gated_anchor: 0.0100, pc_std_smooth: 0.0084, dis_rts: 0.0018`) improve Val `u_r` across all 5 patterns (`undersampled_2x: 0.3960 -> 0.4272`, `random_rows_50: 0.5684 -> 0.5857`, `random_rows_75: 0.5262 -> 0.5453`, `line_gaps: 0.6178 -> 0.6334`) and lift Val top-row `cov90` from `0.449 -> 0.797` (and development Test `2×` top-row `cov90` from `0.61 -> 0.834`).
- Per-image nonconformity scores $s_i = Q_{0.90}(|x_i - \hat{x}_i| / \hat{u}_i)$ yield per-pattern multipliers $\hat{\lambda}_p$ (`artifacts/conformal_cal.json`) applied strictly via mask-only pattern classification (`classify_mask_pattern`, verified `160/160` exact on test masks).
- **Important statistical caveat:** Because checkpoint early stopping, uncertainty fusion weights, and per-pattern quantiles share the 84-image Val split (and heuristic Kish sequence weighting puts half the total mass on the 6 Val `2022-*` images), this is an **empirical conformal-style calibration** targeting `>= 0.90` per-image coverage rather than a formal distribution-free finite-sample guarantee.

| Uncertainty Method | Absolute `u_r` ↑ | Rel. 90% Width ↓ | `<0.70` | `0.70–0.80` | `0.80–0.85` | `0.85–0.90` | `0.90–0.95` | `0.95–1.00` | Imgs `≥0.90` | `p05` | `mean\|cov90-0.90\|` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `linear` / `biharmonic` (naive `EDT*std`) | `0.059` | `0.3094` | `0` | `0` | `0` | `0` | `0` | `160` | `160/160` | `0.995` | `0.099` |
| `pconv_mc_drop` (MC-Dropout `K=8`) | `0.535` | `0.0002` | `160` | `0` | `0` | `0` | `0` | `0` | `0/160` | `0.020` | `0.861` |
| `kalman_rts` (gated analytical RTS std) | `0.570` | `0.0132` | `0` | `0` | `3` | `16` | `37` | `104` | `141/160` | `0.868` | `0.057` |
| `pconv_v1` (V1 Laplace + Val scalar, ungated) | `0.614` | `0.0101` | `4` | `4` | `11` | `24` | `77` | `40` | `117/160` | `0.808` | `0.047` |
| `pconv_v2_marginal` (V2 gated + marginal) | `0.620` | **`0.0077`** | `0` | `3` | `16` | `50` | `55` | `36` | `91/160` | `0.834` | `0.040` |
| `pconv_ss_cal` (V2 gated + holdout damp) | `0.608` | `0.0086` | `0` | `1` | `12` | `51` | `87` | `9` | `96/160` | `0.840` | `0.028` |
| **`pconv_unet_unc` V2 (gated + conformal)** | `0.620` | **`0.0091`** | **`0`** | **`0`** | **`1`** | `27` | `70` | `62` | **`132/160`** (`82.5%`) | **`0.880`** | `0.042` |
| `biharmonic_cal` (fair +2 top/gated feats) | **`0.646`** | `0.0103` | `0` | `2` | `6` | `72` | `79` | `1` | `80/160` (`50.0%`) | `0.855` | **`0.019`** |

**Honest coverage assessment:** Empirical real-mask conformal-style calibration with Idea 1 top-row/gated features raises development test `2×` top-row 90% coverage from `61%` to **`83.4%`** (`79.9%` across all 77 row-0-missing test cases), lifts worst-tail `p05` from `0.808` (V1) / `0.876` (pre-Idea-1 V2) to **`0.880`** (`min 0.846`, `mean|cov90-0.90| = 0.042`), and achieves `30/32` (`93.8%`) on `random_rows_75`, `29/32` (`90.6%`) on `line_gaps`, and `25/32` (`78.1%`) on `undersampled_4x`. Overall image-level `≥0.90` rate sits at `132/160` (`82.5%`, vs `80/160` for fair `biharmonic_cal`) due to Val→Test shift (Val has `0` noisy `seq_gwy` images) and shared-Val calibration reuse.

---

## 4. Causal Adaptive Line Skipping & Fixed-Point `CUTE-MRI` Precision Stopping on Development Test Sequences

**Closest prior art & narrowed novelty:** **Ye et al. (2025)** (*Optics Express* `10.1364/OE.542640`) is the closest prior art for conformal pixel-wise UQ paired with uncertainty-driven adaptive scanning (demonstrated in confocal and multiphoton microscopy, up to 16× reduced dose/time). Positioned relative to Ye et al. (2025), Bayesian active-learning SPM (Ziatdinov et al. 2022), fixed-spiral GP reconstruction (Kelley et al. 2020), and adaptive AFM under-sampling (Cheng et al. 2024), our specific contribution is **row-budgeted, causal across frames, live-cell SICM time-lapse adaptive skipping and pixel-width precision-targeted stopping paired with a learned Partial-CNN + Kalman-RTS prior**.

We evaluate two closed-loop strategies on **3 sequence-disjoint development Test sequences** (`seq_2020_06_04`, `seq_gwy_0xx_2`, `seq_gwy_xx_256`; **45 causal frames `t=1..15`**). **Fair baseline masks:** `make_staggered_uniform_mask` and `make_random_rows_mask` now force row `0` and row `H-1` measured at identical line count `n_keep` (matching `fixed_uniform` and `adaptive`, removing the `~0.8–1.0 dB` top-row omission penalty those baselines previously suffered). Because only 3 test sequences exist (yielding only 10 distinct cluster bootstrap compositions), the **per-sequence breakdown table below is the primary evidence** and 3-sequence intervals are reported transparently as **range across 3 seqs**:

1. **Fixed-Budget Causal Adaptive Skipping** (`adaptive_params.json`, tuned strictly on Val `seq_2020_06_16_17`; exact scan-line budget asserted per frame).
2. **Fixed-Point Pixel-Width Precision Stopping (adapted from `CUTE-MRI`, Fischer et al. 2025)** (`run_cute_mri_precision_stop`): starts from a 25% causal scaffold and adds 5%-row batches at highest calibrated uncertainty until normalized mean calibrated 90% half-width drops below Val-calibrated target `tau = 0.00245`. Crucially, **`lambda_cute = 1.9123` is calibrated at a self-consistent fixed point** on the 2 Val time-lapse sequences (`n_val_frames = 30`, `n_val_seqs = 2`): running the **exact deployed stop rule** at `lambda = 1.9123` produces `q_hat(1.9123) = 1.9123 <= 1.9123` and verified Val coverage **`28/30` (`93.3% >= 90%`)** at `65.0%` Val skip.
   - **Cap-hit & physical-realism disclosures:** On Test, **`9 of 45` frames** (all `9/15` in noisy `seq_gwy_0xx_2`; `0/15` in `seq_2020_06_04` and `seq_gwy_xx_256`) stop by hitting the `70%` `max_keep_frac` budget cap rather than reaching `tau`. Additionally, iterative multi-pass stopping executes up to 9 non-raster revisit passes against one static ground-truth frame (**frozen-frame assumption**: real live-cell SICM incurs inter-pass sample drift and hopping-mode approach/retract overhead per revisit).

### Primary Evidence: Per-Sequence Breakdown (`15` Causal Frames per Development Test Sequence)

| Test Sequence | Fixed-50% Adaptive Δ vs Fixed (Wins) | Fixed-75% Adaptive Δ vs Fixed (Wins) | `CUTE-MRI` Skip % (`cap70` hits) | `CUTE-MRI` Full PSNR vs Matched Fixed (Δ) | `CUTE-MRI` `cov90` (`≥0.90`) |
|---|---|---|---:|---:|---:|
| `seq_2020_06_04` (clean live cell) | **`+2.82 dB`** (`15/15`) | **`+1.25 dB`** (`14/15`) | **`64.0%`** (`0/15`) | **`45.68`** vs `43.33` (**`+2.35 dB`**) | `0.968` (`15/15`) |
| `seq_gwy_xx_256` (256×256) | **`+1.73 dB`** (`12/15`) | **`+1.03 dB`** (`12/15`) | **`56.0%`** (`0/15`) | **`45.45`** vs `42.04` (**`+3.40 dB`**) | `0.980` (`15/15`) |
| `seq_gwy_0xx_2` (noisy 200×300) | `+0.91 dB` (`11/15`) | `+0.22 dB` (`11/15`) | **`32.7%`** (`9/15` hit cap) | **`45.14`** vs `41.57` (**`+3.56 dB`**) | `0.930` (`14/15`) |

### Overall Development Adaptive & Fixed-Point `CUTE-MRI` Comparison (`45` Frames Across `3` Sequence-Disjoint Test Sequences, Fair Top/Bottom-Anchored Baselines)

| Mode (Mean Skip) | Strategy | Full PSNR (dB) | Full SSIM | Full MSE | Paired ΔPSNR vs Base (Frame 95% CI) | **Range Across 3 Seqs** | Wins | MSE Red. |
|---|---|---:|---:|---:|---|---|---:|---:|
| **Fixed 50% skip** | `fixed_uniform` | `42.30` | `0.9890` | `312,522.2` | **`+1.82 dB`** `[+1.11, +2.46]` | `[+0.91, +2.82]` | `38/45` | `-12.2%` |
| (45 frames) | `staggered_uniform` (fair) | `42.44` | `0.9892` | `289,888.2` | **`+1.68 dB`** `[+0.97, +2.37]` | `[-0.00, +2.95]` | `36/45` | `-5.3%` |
| | `random_rows` (fair) | `40.85` | `0.9842` | `449,974.0` | **`+3.27 dB`** `[+2.48, +4.06]` | `[+2.29, +3.81]` | `41/45` | `-39.0%` |
| | **`adaptive` (causal)** | **`44.12`** | **`0.9903`** | **`274,417.3`** | — | — | — | — |
| **Fixed 75% skip** | `fixed_uniform` | `38.67` | `0.9749` | `756,349.1` | **`+0.84 dB`** `[+0.44, +1.23]` | `[+0.22, +1.25]` | `37/45` | `-2.6%` |
| (45 frames) | `staggered_uniform` (fair) | `38.82` | `0.9747` | `693,378.1` | **`+0.69 dB`** `[+0.04, +1.25]` | `[+0.11, +1.52]` | `35/45` | `+6.3%` |
| | `random_rows` (fair) | `36.31` | `0.9631` | `1,366,255.7` | **`+3.20 dB`** `[+2.55, +3.85]` | `[+2.95, +3.66]` | `41/45` | `-46.1%` |
| | **`adaptive` (causal)** | **`39.50`** | **`0.9764`** | `736,748.2` | — | — | — | — |
| **Fixed-Point `CUTE-MRI`** | `fixed_uniform` (matched) | `42.32` | `0.9895` | `266,479.0` | **`+3.10 dB`** `[+2.35, +3.78]` | `[+2.35, +3.56]` | **`43/45`** | **`-33.0%`** |
| (**50.9% mean skip**, `9/45` cap70) | `staggered_uniform` (fair) | `42.36` | `0.9895` | `268,107.4` | **`+3.06 dB`** `[+2.34, +3.72]` | `[+2.13, +3.60]` | **`43/45`** | **`-33.4%`** |
| | `random_rows` (fair) | `40.50` | `0.9861` | `455,931.1` | **`+4.92 dB`** `[+4.29, +5.58]` | `[+3.64, +6.13]` | **`44/45`** | **`-60.9%`** |
| | **`CUTE-MRI` (`cov90=0.959`, `44/45 ≥0.90`)** | **`45.42`** | **`0.9920`** | **`178,442.5`** | — | — | — | — |

---

## 4b. Wave 4 Live-Cell Physics Upgrade: Single-Sweep Online Variable-Spacing (`revisits = 0`) + Optional Self-Certifying Random Audit Lines + Puglisi-Inspired Static Heuristic (`fit_val_wave4.py`, `eval_single_sweep_heldout.py`)

Multi-pass `CUTE-MRI` achieves `45.42 dB` but executes up to **`9` non-raster revisit passes** under a frozen-frame assumption (physically mismatched to live-cell hopping-mode SICM where a frame takes minutes and inter-pass cell drift corrupts non-sequential passes), and offline calibration rests on only `4` Val sequences (`2` for time-lapse stopping). Wave 4 addresses **both** limitations in **ONE strictly monotone top-to-bottom raster sweep (`sweep_order[i+1] > sweep_order[i]`, `revisits = 0`, zero neural network in the scan loop)** — achieving **`+2.16` to `+2.30 dB` over the strongest static masks** and **`+0.48 dB` over the previous-frame planner** at `50%` skip, with an optional `10`-line exchangeable audit-line certificate (theoretical line-coverage guarantee `10/11 = 0.909`; measured `0.887` at `50%` / `0.933` at `75%`, empirical pixel coverage `0.951` / `0.961`) at a cost of `~0.5–1.0 dB`:

1. **Idea 4 — Single-Sweep Online Variable-Spacing Scan (`method.py::run_single_sweep_scan`):** At each measured planned row `r_k`, the controller computes a strictly causal in-frame physical activity signal combining 1-px fast-scan horizontal gradient (`gx`, lightly smoothed `σ = 1.0`), vertical divided-difference slope (`d1y`), and non-uniform vertical 2nd-difference curvature (`d2y`), blended via a causal correlation-gated trust weight with optional previous-frame feed-forward risk (`t-1, t-2`) to select the next raster step `Δy ∈ {1, 2, 3, 4}` (at `50%` skip; `Δy ∈ {1..8}` at `75%` skip) under exact line-budget tracking (`n_keep` asserted identical to every baseline). **Provenance (V4 R1):** the controller's 11 constants (`DEFAULT_SINGLE_SWEEP_PARAMS`) are **hand-set defaults checked (not searched/tuned) on Val**.
2. **Idea 3 — Optional Self-Certifying Random Audit Lines (`method.py::certify_audit_lines_2d`, no offline calibration set for `λ`; Val-fitted fusion weights):** Inside the exact same monotone sweep (`revisits = 0`), the controller plans `n_plan = n_keep - 10` rows (deterministic skipped count `M = H - n_plan`) while an independent uniformly random `n_audit = 10`-subset `I_audit ⊂ {0, ..., M-1}` (hidden from the controller!) is measured in-pass as the pipette sweeps downward. Because `I_audit` is strictly independent of the controller and the **certified reconstruction `rec_cert`** (reconstructed from the `n_plan` planned rows ONLY, without the 10 audit rows), the 10 audit rows are **exact exchangeable random draws from the skipped set `S` by construction**, yielding a **per-frame finite-sample conformal multiplier `λ̂_cert = s_{(ceil((n+1)·0.9))} = s_{(10)}`** with **no offline calibration set needed for `λ̂_cert`** (the underlying raw uncertainty `raw_u` still uses **Val-fitted fusion weights** from `artifacts/conformal_cal.json`). Theorem guarantee: `P(cov_90(Y*) >= 0.90) >= 10/11 = 0.909` averaged over the random audit draw for a skipped line `Y* ∈ S \ A`. **Accuracy-vs-certificate tradeoff (V4 R3):** the certificate strictly covers `rec_cert` (`43.61 / 38.64 dB`, below `prev_frame_adaptive`'s `44.12 / 39.50 dB`); merging the 10 measured audit rows produces the final full-budget `rec_best` (`44.14 / 39.07 dB`, whose band is not certified). Thus the operator chooses between two distinct modes: **best PSNR without audit lines (`single_sweep_hybrid`)** or a **per-frame certified band (`single_sweep_audit`) at a cost of `~0.5–1.0 dB`**.
3. **Puglisi-Inspired Val Static Heuristic (`method.py::make_puglisi_static_mask`, V4 R5):** Motivated by Puglisi et al. (2026, `arXiv:2611.37548v1`), who learn shared static MRI readout sequences by optimizing a task reward. Our baseline is a simpler **Puglisi-inspired Val heuristic** (not the exact published optimization): it builds a normalized vertical density profile from mean row-interpolation error on Val and selects 1 of 4 non-uniform grid settings on Val (`puglisi_tlval_p0.85_f0.25`, `test_images_seen = 0`, row `0` and `H-1` forced measured, exact `n_keep`).

### Val-Only Kill-Tests, Static Heuristic Fit & Hand-Set Controller Checks (`logs/val_wave4_fit_stdout.txt`, `artifacts/single_sweep_params.json`, `0` Test Images)
- **Idea 4 Gap-Error Spearman Rank Correlation (Val sequences, 30 frames):** `seq_2020_06_16_17`: `inframe_phys = 0.8217` vs `prev_true = 0.7002` (**PASS**); `seq_2020_06_05`: `inframe_phys = 0.8993` vs `prev_true = 0.8034` (**PASS**).
- **Puglisi-Inspired Val Static Heuristic Selection:** `puglisi_tlval_p0.85_f0.25` selected from 4 non-uniform Val candidates (`Val50 = 47.243 dB`, `Val75 = 44.212 dB`, mean `45.728 dB`, `+0.51 dB` over `fixed_uniform 46.729 dB` on clean Val at 50% skip).
- **Hand-Set Single-Sweep Controller Val Check (Clean Val + Synthetic Circular Vertical Shift ±10 rows [`np.roll`] & 1.5× Noise Stress Val, `revisits = 0`, V4 R1 & N3):** Clean Val 50%: `hybrid 48.77 dB` vs `prev_frame 48.74` (**`+0.03 dB`** on clean Val, vs `+0.48 dB` on Test), `puglisi_heur 47.24`, `fixed 46.73`; Clean Val 75%: `hybrid 44.64 dB` vs `prev_frame 44.50`, `puglisi_heur 44.21`; **Synthetic Circular-Shift + Noise Stress Val 50%:** `hybrid 47.18 dB` (`+2.21 dB` over `prev_frame 44.97`, `+3.07 dB` over `puglisi_heur 44.11`); **Stress Val 75%:** `inframe 42.56 / hybrid 42.51 dB` (`+0.89 dB` over `prev_frame 41.62`).
- **Idea 3 Val Kill-Test (`n_audit = 10`, 500 redraws per frame, Clean + Synthetic Doubled-Noise Val):** **4/4 PASS** on both line-coverage target (`>= 0.90`) and width (`<= 1.30×` Val width): Clean Val `line_cov = 0.9102 / 0.9083`, `pix_cov = 0.9485 / 0.9589`, width `1.254× / 1.102×`; Synthetic Doubled-Noise Val (the only tested regime where offline Val calibration fails, at `0.8709` on `seq_2020_06_16_17`) achieves `line_cov = 0.9097 / 0.9082`, `pix_cov = 0.9377 / 0.9550`, width `1.295× / 1.245×`.

### 45-Frame Development Test Comparison (`artifacts/single_sweep_frames_skip{50,75}.csv`, `artifacts/single_sweep_summary.json`)

*Evaluation-history & replay disclosure (V4 R1 & N4):* The 45 development adaptive test frames (`artifacts/replay_adaptive_pack.npz`) have now been scored across 4+ commits (`27bf2f8`, `745ceeb`, `78dc61a`, `d30261e`, `7399696`), while the Wave 4 single-sweep strategies were run once after freezing `artifacts/single_sweep_params.json`. `replay.py --replay` spot-verifies `3/45` frames live at `50%` skip on CPU (`max |diff| <= 4.16e-7 dB`) and loads the remaining `42` frames at `50%` and all `45` frames at `75%` from the committed CSVs (all `90/90` rows regenerate cleanly on CPU via `eval_single_sweep_heldout.py --device cpu`).

| Mode (Matched Budget) | Strategy | Revisits | Full PSNR (dB) | Full SSIM | Full MSE | Hybrid ΔPSNR vs Base `[Frame CI]` (Wins) | Hybrid MSE Red. |
|---|---|---:|---:|---:|---:|---|---:|
| **50% skip** | `fixed_uniform` | `0` | `42.30` | `0.9890` | `312,522.2` | **`+2.30 dB`** `[+1.71, +2.86]` (`41/45`) | **`-27.8%`** |
| (`45` frames, `0` revisits) | `staggered_uniform` (fair, strongest static) | `0` | `42.44` | `0.9892` | `289,888.2` | **`+2.16 dB`** `[+1.52, +2.76]` (`39/45`) | **`-22.2%`** |
| | `random_rows` (fair) | `0` | `40.85` | `0.9842` | `449,974.0` | **`+3.74 dB`** `[+3.06, +4.41]` (`44/45`) | **`-49.9%`** |
| | `puglisi_static` (Puglisi-inspired Val heur.) | `0` | `42.05` | `0.9876` | `426,757.9` | `+2.55 dB` `[+1.94, +3.25]` (`42/45`) | `-47.1%` |
| | `prev_frame_adaptive` (one-shot) | `0` | `44.12` | `0.9903` | `274,417.3` | **`+0.48 dB`** `[+0.15, +0.80]` (`33/45`) | **`-17.8%`** |
| | `single_sweep_inframe` (no prev frame) | `0` | `42.32` | `0.9882` | `305,388.6` | — *(beats `fixed`, `puglisi_heur`, `random` with zero prior)* | — |
| | **`single_sweep_hybrid`** (`Δy ∈ {1..4}`) | **`0`** | **`44.59`** | **`0.9904`** | **`225,593.6`** | **Accuracy mode (no audit)** (`3-seq range [+0.35, +0.65]` vs prev) | — |
| | `single_sweep_audit_best` (`+10` audit, uncert. band) | `0` | `44.14` | `0.9898` | `226,706.1` | `+1.84 dB` vs fix (`42/45`), `+0.02 dB` vs prev `[-0.42, +0.47]` (`20/45`) | — |
| | `single_sweep_audit_cert` (`n_plan` only, certified band) | `0` | `43.61` | `0.9886` | `255,478.0` | Cert. computed on `45/45` (`lineCov=0.887` vs `0.909`; `pixCov=0.951`; `0.98×` Val width) | — |
| *Ref (frozen-frame)* | *Multi-pass `CUTE-MRI` (`50.9%` skip)* | *up to `9`* | *`45.42`* | *`0.9920`* | *`178,442.5`* | *Single-sweep recovers `74%` of PSNR & **`65%`** of MSE gain vs `fixed_uniform` with `0` revisits* | — |
| **75% skip** | `fixed_uniform` | `0` | `38.67` | `0.9749` | `756,349.1` | **`+1.01 dB`** `[+0.67, +1.38]` (`39/45`) | **`-16.9%`** |
| (`45` frames, `0` revisits) | `staggered_uniform` (fair, strongest static) | `0` | `38.82` | `0.9747` | `693,378.1` | **`+0.86 dB`** `[+0.45, +1.25]` (`40/45`) | **`-9.3%`** |
| | `random_rows` (fair) | `0` | `36.31` | `0.9631` | `1,366,255.7` | **`+3.37 dB`** `[+2.87, +3.90]` (`44/45`) | **`-54.0%`** |
| | `puglisi_static` (Puglisi-inspired Val heur.) | `0` | `38.73` | `0.9725` | `816,066.2` | `+0.96 dB` `[+0.57, +1.33]` (`38/45`) | `-23.0%` |
| | `prev_frame_adaptive` (one-shot) | `0` | `39.50` | **`0.9764`** | `736,748.2` | `+0.18 dB` `[-0.13, +0.55]` (`22/45`) | **`-14.7%`** |
| | `single_sweep_inframe` (no prev frame) | `0` | `38.60` | `0.9738` | `756,294.5` | — | — |
| | **`single_sweep_hybrid`** (`Δy ∈ {1..8}`) | **`0`** | **`39.68`** | `0.9760` | **`628,733.1`** | **Accuracy mode (no audit)** (`-14.7%` MSE vs prev) | — |
| | `single_sweep_audit_best` (`+10` audit, uncert. band) | `0` | `39.07` | `0.9737` | `710,322.1` | `+0.40 dB` vs fix (`28/45`), `-0.44 dB` vs prev (`8/45`) *(20% budget in audit)* | — |
| | `single_sweep_audit_cert` (`n_plan` only, certified band) | `0` | `38.64` | `0.9705` | `789,061.1` | Cert. computed on `45/45` (`lineCov=0.933` vs `0.909`; `pixCov=0.961`; `0.94×` Val width) | — |

### Per-Sequence Breakdown & Audit-Line Coverage (`15` Causal Frames per Development Test Sequence, `revisits = 0`)

| Skip % | Development Sequence | `fixed` | `stagg` | `puglisi_heur` | `prev_frame` | `sweep_inframe` | **`sweep_hybrid`** (`Δ` vs prev) | `audit_best` (`cert`) | **True Unmeas LineCov (target `0.909`)** | True Unmeas PixCov (`≥0.90`) | Val-Cal PixCov (`≥0.90`) | Width Ratio vs Val |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **50%** | `seq_2020_06_04` | `44.96` | `44.82` | `45.63` | `47.77` | `45.43` | **`48.12`** (`+0.35`) | `47.34` (`46.81`) | `0.881` | `0.954` (`15/15`) | `0.966` (`15/15`) | `0.91×` |
| **50%** | `seq_gwy_0xx_2` (noisy) | `38.84` | `39.76` | `37.82` | `39.76` | `39.29` | **`40.41`** (**`+0.65`**) | `40.41` (`39.86`) | `0.893` | `0.943` (`15/15`) | `0.932` (`15/15`) | `1.14×` |
| **50%** | `seq_gwy_xx_256` (`256×256`) | `43.10` | `42.73` | `42.69` | `44.82` | `42.26` | **`45.25`** (`+0.43`) | `44.66` (`44.17`) | `0.888` | `0.956` (`15/15`) | `0.977` (`15/15`) | `0.88×` |
| **50%** | **All 3 Sequences (`45` frames)** | `42.30` | `42.44` | `42.05` | `44.12` | `42.32` | **`44.59`** (**`+0.48`**) | `44.14` (`43.61`) | **`0.887`** | `0.951` (`45/45`) | `0.959` (`45/45`) | **`0.98×`** |
| **75%** | `seq_2020_06_04` | `42.01` | `41.75` | `42.24` | **`43.27`** | `42.05` | `43.17` (`-0.10`) | `42.46` (`42.11`) | `0.936` | `0.963` (`15/15`) | `0.978` (`15/15`) | `0.87×` |
| **75%** | `seq_gwy_0xx_2` (noisy) | `35.46` | `35.58` | `34.46` | `35.68` | `35.59` | **`36.02`** (**`+0.34`**) | `35.24` (`34.73`) | `0.936` | `0.957` (`15/15`) | `0.940` (`15/15`) | `1.13×` |
| **75%** | `seq_gwy_xx_256` (`256×256`) | `38.54` | `39.13` | `39.48` | `39.56` | `38.17` | **`39.85`** (`+0.29`) | `39.50` (`39.08`) | `0.926` | `0.963` (`15/15`) | `0.986` (`15/15`) | `0.82×` |
| **75%** | **All 3 Sequences (`45` frames)** | `38.67` | `38.82` | `38.73` | `39.50` | `38.60` | **`39.68`** (`+0.18`) | `39.07` (`38.64`) | **`0.933`** | `0.961` (`45/45`) | `0.968` (`45/45`) | **`0.94×`** |

**Key empirical takeaways:**
1. **Per-frame single-sweep adaptivity beats the strongest static baselines across all 3 development test sequences (`0` revisits, V4 R5):** At `50%` skip, `single_sweep_hybrid` gains **`+2.16 dB`** over `staggered_uniform` (`39/45` wins, `-22.2%` MSE) and **`+2.30 dB`** over `fixed_uniform` (`41/45` wins, `-27.8%` MSE); at `75%` skip it gains **`+0.86 dB`** over `staggered_uniform` (`40/45` wins) and **`+1.01 dB`** over `fixed_uniform` (`39/45` wins). Our **Puglisi-inspired Val static heuristic** (`puglisi_static`) helps when a test cell sits near the Val FOV center (`seq_2020_06_04`: `+0.67 dB` over `fixed_uniform`) but loses to `fixed_uniform` overall at `50%` skip (`42.05` vs `42.30 dB`) because layout shifts on `seq_gwy_0xx_2` (`-1.02 dB` vs `fixed_uniform`), giving `single_sweep_hybrid` a `+2.55 dB` (`42/45`) margin at 50% and `+0.96 dB` (`38/45`) at 75%.
2. **In-frame feedback beats the previous-frame one-shot planner with `0` revisits (V4 R1):** At `50%` skip, `single_sweep_hybrid` beats `prev_frame_adaptive` on **all 3 development test sequences** (`+0.35`, **`+0.65` on noisy `seq_gwy_0xx_2`**, and `+0.43 dB` on 256×256 `seq_gwy_xx_256`; overall `+0.48 dB`, `33/45` wins, `-17.8%` MSE, vs `+0.03 dB` on clean Val). Compared to multi-pass `CUTE-MRI` (`up to 9` revisits, frozen-frame assumption), `single_sweep_hybrid` recovers **`74%` of the PSNR gain** and **`65%` of the MSE gain** over `fixed_uniform` with `0` revisits (V4 R6).
3. **Optional exchangeable audit lines — theorem target, calibration scope, and PSNR cost (V4 R2–R4):** With `n_audit = 10` strictly withheld exchangeable lines inside the single sweep (`0` revisits), a finite-sample conformal multiplier `λ̂_cert` is computed on `45/45` frames with **no offline calibration set for `λ̂_cert`** (raw uncertainty fusion weights remain Val-fitted). The theorem guarantees exchangeable **line coverage** `>= 10/11 = 0.909` on average: measured unmeasured line coverage is **`0.887`** at `50%` skip (`2.2` percentage points / `1.72` SE below `0.909`, `20/45` frames `>= 0.909`, worst `0.69`, consistent with single-draw sampling variance; 500 Val redraws match `0.908–0.910`) and **`0.933`** at `75%` skip; empirical unmeasured pixel coverage is **`0.951`** (`45/45 >= 0.90`, `0.98×` Val width) at `50%` and **`0.961`** (`45/45 >= 0.90`, `0.94×` Val width) at `75%`. Offline Val calibration also covers `45/45` of these development frames (`0.959 / 0.968` pixel coverage; it fails at `0.871` only on the synthetic doubled-noise Val stress test), so on test the practical advantage is `2–6%` narrower intervals plus per-frame exchangeable validity. **Explicit accuracy cost:** the certificate covers `rec_cert` without the 10 audit lines (`43.61 / 38.64 dB`, below `prev_frame_adaptive`); even after merging the 10 audit lines into `rec_best` (`44.14 / 39.07 dB`, band uncertified), reserving 10 audit lines costs `~0.45–0.61 dB` vs `single_sweep_hybrid` (`+0.02 dB`, `20/45` wins vs `prev_frame_adaptive` at `50%`; `-0.44 dB`, `8/45` wins at `75%`).

---

## 5. Wired Bragg-Peakiness Router & Synthetic Periodic STEM Sanity Check

`method.py::routed_reconstruct` is literally executed on all 160 real SICM cases and synthetic STEM cases in both `eval_suite.py` and `replay.py`: it computes `bragg_periodicity_score` strictly from observed rows and routes inputs with `Bragg > 8.0` to `stem_periodic_reconstruct_2d` (Biharmonic-initialized narrowband Bragg-POCS + curvature uncertainty) and `<= 8.0` to `pconv_reconstruct`.
- **Real SICM false-routing verification (live in `eval_suite.py` and `replay.py`):** **`0 / 160` (`0.00%`, `< 5%` requirement)** false routes on development SICM (`Bragg min=1.18, median=1.97, max=3.37 < 8.0`; Val max `5.59 < 8.0`).
- **Synthetic STEM routing verification (separated from Zenodo `24306933`, which has 0 STEM images):** **`3 / 3`** STEM patterns (`Bragg = 27.7–27.8`) route cleanly to `stem_bragg_pocs`, gaining **`+1.99` to `+7.13 dB`** over `pconv_sicm_zero_shot`:

| Pattern (`Bragg = 27.7–27.8`) | Method | PSNR (dB) | SSIM | Grad `r` | SpecErr ↓ | Unc `r` ↑ | `cov90` |
|---|---|---:|---:|---:|---:|---:|---:|
| `undersampled_2x` | `linear` | `35.95` | `0.9968` | `0.9847` | `0.0595` | `0.000` | `1.000` |
| | `biharmonic` | **`39.52`** | **`0.9984`** | **`0.9888`** | **`0.0403`** | `0.000` | `1.000` |
| | `kalman_rts` | `36.95` | `0.9971` | `0.9853` | `0.0476` | `-0.022` | `0.999` |
| | `pconv_sicm_zero_shot` | `37.50` | `0.9974` | `0.9855` | `0.0515` | `-0.047` | `0.963` |
| | **`routed_unified` (`stem_bragg_pocs`)** | `39.49` | `0.9984` | `0.9886` | `0.0473` | **`+0.086`** | `0.641` *(under-covers)* |
| `undersampled_4x` | `linear` | `27.83` | `0.9752` | `0.9188` | `0.1768` | **`+0.262`** | `1.000` |
| | `biharmonic` | **`34.87`** | **`0.9934`** | **`0.9746`** | **`0.1256`** | `+0.197` | `1.000` |
| | `kalman_rts` | `29.43` | `0.9807` | `0.9463` | `0.1394` | `+0.151` | `0.991` |
| | `pconv_sicm_zero_shot` | `30.39` | `0.9833` | `0.9478` | `0.1453` | `-0.247` | `0.881` |
| | **`routed_unified` (`stem_bragg_pocs`)** | `34.70` | `0.9932` | `0.9735` | `0.1568` | `+0.201` | `0.972` |
| `random_rows_50` | `linear` | `25.78` | `0.9667` | `0.9091` | `0.0892` | **`+0.555`** | `1.000` |
| | `biharmonic` | **`34.84`** | **`0.9954`** | **`0.9776`** | **`0.0472`** | `+0.471` | `1.000` |
| | `kalman_rts` | `26.94` | `0.9730` | `0.9348` | `0.0773` | `+0.425` | `0.952` |
| | `pconv_sicm_zero_shot` | `27.70` | `0.9764` | `0.9351` | `0.0661` | `+0.217` | `0.854` |
| | **`routed_unified` (`stem_bragg_pocs`)** | `34.82` | `0.9954` | `0.9776` | `0.0523` | `+0.551` | **`0.933`** |

---

## 6. Complete & Honest "Where We Lose" & Unbenchmarked Closest-SOTA Audit

Every metric/pattern where any baseline outperforms our shipped primary method (`pconv_unet_unc` V2 on SICM; `routed_unified` / `stem_bragg_pocs` on synthetic STEM), plus explicit "not benchmarked" disclosures for the closest 2026 SPM SOTA papers:

| Scope | Metric | Baseline / SOTA | Winner Value | Our Method Value | Gap | Root Cause & Honest Framing |
|---|---|---|---:|---:|---:|---|
| SICM overall & 4 of 5 patterns (`4x`, `r50`, `r75`, `line_gaps`) | `spectrum_error` ↓ | `kalman_rts` (gated) & `linear` (`r75` only) | `0.1804` overall (`linear 0.2982` on `r75`) | `0.1836` (`0.3233` on `r75`) | `+0.0032` vs gated `kalman_rts` (`-0.0126` BETTER than `linear` overall!) | Gated `pconv_unet_unc` now beats `linear` (`0.1962`) overall and on 4/5 masks, trailing `linear` only on `r75` and trailing gated `kalman_rts` slightly (`+0.0032`) while beating `kalman_rts` by `+0.90 dB` PSNR (`149/160`). |
| SICM 4 of 5 patterns (`2x`, `4x`, `r50`, `line_gaps`) & overall | `u_r` ↑ & `mean\|cov90-0.90\|` ↓ | `biharmonic_cal` (fair +2 feats) | `0.6459` (`mae 0.019`) | `0.6204` (`mae 0.042` conformal / `0.028` `ss_cal`) | `-0.0255` `u_r` overall (wins `r75`: `0.6035` vs `0.6002`) | Fair `biharmonic_cal` (given the identical 2 Val-fitted features, ungated) leaves `-1.27 dB` larger deterministic error correlated with `grad*sqrt(EDT)` and ungated row-1..3 error (`4×` `u_r` `0.7251` vs `0.6407`), while covering only `80/160` vs our `132/160` images at `≥0.90`. |
| SICM `2x`, `4x`, `r50` | Image-level `cov90 ≥ 0.90` rate | Nominal `90%` target | `29/32` (`90.6%`) | `26/32`, `25/32`, `22/32` (`132/160` overall) | `-10–21%` on those 3 patterns (`r75`: `30/32`, `line_gaps`: `29/32`) | Val (`n_seq = 4`) contains `0` noisy `seq_gwy` images and shares Val across early stopping, fusion, and quantile fitting; worst-tail `p05` holds `≥ 0.858` across all 5 patterns (`0.880` overall). |
| SICM `undersampled_2x` | `MSE`, `max_error`, `Pearson` | `biharmonic` / `linear` / `kalman_rts` | `MSE 1.22M` / `max 33,554` / `r 0.9806` | `MSE 1.34M` / `max 34,518` / `r 0.9805` | `+113k` MSE / `+964` max_err | On `2×` (row 0 already missing), boundary gating of row 1 on a subset of test images trims `2×` official PSNR (`35.86` vs `35.69` Bih; wins `24/32` and `+0.70 dB` excluding rows 0–3: `39.28` vs `38.58`). |
| Synthetic STEM `undersampled_2x` | `cov90` & `u_r` | Nominal `0.90` | `0.900` | `cov90 = 0.641`, `u_r = +0.086` | `-0.259` `cov90` | Regular 2× holdout creates wider 3-row gaps than 1-row test gaps; `gap_corr = 0.72` over-shrinks the interval and `u_r = +0.086` is near zero. |
| Synthetic STEM (all 3 patterns) | PSNR & `spectrum_error` | `biharmonic` | `39.52 / 34.87 / 34.84 dB` (`spec 0.040–0.126`) | `39.49 / 34.70 / 34.82 dB` (`spec 0.047–0.157`) | `-0.02` to `-0.17 dB` | Non-integer rotated lattice period causes minor FFT sidelobe leakage; `routed_unified` avoids `-2.0` to `-7.13 dB` zero-shot neural degradation while providing non-degenerate uncertainty on `random_rows_50` (`cov90 = 0.933`). |
| Unbenchmarked SOTA: **SPIDER** | Self-supervised AFM restoration | Pan & Scheuring (2026), *Nat. Commun.* `10.1038/s41467-026-76973-8` | Not benchmarked | — | N/A | High-impact 2026 self-supervised AFM restoration method; not benchmarked against our SICM sparse-line suite. |
| Unbenchmarked SOTA: **Zero-Shot SICM SR** | Undersampled SICM reconstruction | Li et al. (2026), *Micron* `10.1016/j.micron.2026.104086` | Not benchmarked | — | N/A | Per-image zero-shot super-resolution for undersampled SICM; code availability not checked and not benchmarked here. |
| Unbenchmarked SOTA: **BrushNet-LoRA** | Generative diffusion SPM restoration | Wei et al. (2026), `arXiv:2603.14850v1` | Not benchmarked | — | N/A | Generative diffusion inpainting for SPM (`+6.61 dB` over zero-shot); no uncertainty calibration or scan planning, and not benchmarked here. |

---

## 7. Verified Citations
- **Ayar et al. (2025)**, *Deep-Learning-Assisted SICM for Enhanced Real-Time Imaging*, *Small Methods*, DOI `10.1002/smtd.202501080` (PMID `41078001`).
- **Liu et al. (2018)**, *Image Inpainting for Irregular Holes Using Partial Convolutions*, ECCV 2018.
- **Li, Shi, Liao, Wu & Cai (2026)**, *Reconstruction of undersampled SICM images through zero-shot learning-based super-resolution*, *Micron* 207:104086, DOI `10.1016/j.micron.2026.104086` (PMID `42520546`).
- **Wu, Liao, Wang, Chen, Zhuang & Zheng (2023)**, *Rapid scanning method for SICM based on autoencoder network*, *Micron*, DOI `10.1016/j.micron.2023.103579` (PMID `38154409`).
- **Pan & Scheuring (2026)**, *Self-supervised image denoising and restoration method for atomic force microscopy* (**SPIDER**), *Nature Communications*, DOI `10.1038/s41467-026-76973-8` (PMID `42754593`).
- **Gelman, ..., Penedo, Fantner, ..., Azuri (2025)**, *Deep learning for enhancement of low-resolution and noisy SPM images*, *Beilstein J. Nanotechnol.* 16:83, DOI `10.3762/bjnano.16.83` (PMID `40692894`).
- **Ye, Han, Liu, Angelopoulos, Griffith, Monakhova & You (2025)**, *Learned, uncertainty-driven adaptive acquisition for photon-efficient scanning microscopy*, *Optics Express* 33(6):12269, DOI `10.1364/OE.542640` (PMID `40798069`).
- **Ye, Li, King & Monakhova (2025 / updated 2026)**, *QUTCC: Quantile Uncertainty Training and Conformal Calibration for Imaging Inverse Problems*, `arXiv:2507.14760v3` (CC-BY-4.0).
- **Reddy & Kalinin (2026)**, `arXiv:2609.10638v1` (Forward Kalman + Backward RTS state-space slow-scan reconstruction & relative posterior uncertainty).
- **Angelopoulos et al. (2022)**, *Image-to-Image Regression with Distribution-Free Uncertainty Quantification* (`im2im-uq`), `arXiv:2202.05265`.
- **Fischer, Morshuis, Küstner & Baumgartner (2025)**, *CUTE-MRI: Conformalized Uncertainty-based framework for Time-adaptivE MRI*, `arXiv:2508.14952`.
- **Puglisi, Jaubert, Levac, ..., Bond-Taylor (2026)**, *Disentangling Policy Design in Task-Driven MRI Acquisition*, `arXiv:2611.37548v1`.
- **Wu, Liao, ..., Zhuang (2026)**, *A spatially local triangular progressive scanning method for high-speed SICM imaging*, OpenAlex `W7222798789`.
- **Giannakopoulos et al. (2026)**, *Pixelwise Uncertainty Quantification of Accelerated MRI Reconstruction*, `arXiv:2601.13236`.
- **Wei et al. (2026)**, *Efficient Low-Rank Adaptation of BrushNet for SPM Image Restoration*, `arXiv:2603.14850v1`.
- **Zhang et al. (2026)**, *Artifact Removal and Image Restoration in AFM: A Structured Mask-Guided Directional Inpainting Approach*, `arXiv:2602.04051`, *Micron* `10.1016/j.micron.2026.104121` (PMID `42800360`).
- **Kent et al. (2026)** (`arXiv:2611.16118`), **Kelley, Ziatdinov et al. (2020)** (`arXiv:2004.11817`), **Ziatdinov et al. (2022)** (`arXiv:2205.15458`), **Cheng et al. (2024)** (*Ultramicroscopy* `10.1016/j.ultramic.2024.113964`, PMID `38579523`), **Luo & Andersson (2015)** (*Nanotechnology* 26(50), 505703, PMID `26585418`), **Nicholls et al. (2021)** (`arXiv:2112.11955`), **Kuo et al. (2019)** (`arXiv:1909.12342v1`).
- **Wortsman, Ilharco, Gadre et al. (2022)**, *Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time*, ICML 2022, `arXiv:2203.05482`.
- **Ilharco, Ribeiro, Wortsman et al. (2023)**, *Editing Models with Task Arithmetic*, ICLR 2023, `arXiv:2212.04089`.
- **Yadav, Tam, Choshen, Raffel & Bansal (2023)**, *TIES-Merging: Resolving Interference When Merging Models*, NeurIPS 2023, `arXiv:2306.01708`.
- **Yu, Yu, Yu, Huang & Li (2024)**, *Language Models are Super Mario: Absorbing Abilities from Homologous Models as a Free Lunch* (DARE), ICML 2024, `arXiv:2311.03099`.
- **Akiba, Shing, Tang, Sun & Ha (2025)**, *Evolutionary optimization of model merging recipes*, *Nature Machine Intelligence* 7, 195–204 (2025), DOI `10.1038/s42256-024-00975-8`, `arXiv:2403.13187`; with pure-NumPy CMA-ES following **Hansen (2016)**, *The CMA Evolution Strategy: A Tutorial*, `arXiv:1604.00772`.
