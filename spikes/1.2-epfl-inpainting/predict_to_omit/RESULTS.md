# Predict-to-Omit: 2D Hopping-Mode Live-Cell SICM (Challenge 1.2)

> Supporting hopping-only reference appendix on branch `pvs-hw-102-ayar-rows`.
> **Open limits:** All numbers below are **development** (45 frames across 3 sequences with 3 local looks per `BLIND_LOOKS.md` §4.2; 0 blind server looks). Uses fixed-pixel budgets and whole-image PSNR (not the equal-hardware-time missing-pixel `pvs_hw/` headline); requires per-pixel hopping rather than line-skipping; naive Mode 2 degrades at `>= 2 px` drift (see drift update below and `fairness_drift_control/RESULTS.md`); Zenodo `24306933` has uncalibrated min-max counts and 0 real STEM images.

> **Update (2026-12-16), drift claims superseded.** The inter-pass drift crossover below compares a naive Mode 2 (stale scout pixels kept) with a Mode 1 that is not drifted within its own sweep. The pre-registered equal-footing control in [`../fairness_drift_control/RESULTS.md`](../fairness_drift_control/RESULTS.md) adds rigid registration: Registered Mode 2 leads Mode 1 at 25% for 1–8 px and at 50% for 4–8 px; Mode 1 leads at 50% for 1–2 px on mean PSNR and frames won only; registration reports false shifts at 0 px in 22–23 of 45 frames (−8.71 dB mean at 50%). Novelty item 2's "outperforms Mode 2 once drift reaches ≥ 2 px" holds only for naive Mode 2. The numbers below are unchanged.

- **Branch**: `feat-102-predict-to-omit` (strictly isolated sub-lineage branched off audited `a38a04c`; **0 existing files or weights modified**)
- **Pre-test rev-0 SHA**: `1daddaaf26a4c91e33787d657acd4e928d8ed3a7` (`test_images_seen = 0`, frozen constants committed prior to the development evaluation run)
- **Visual figure**: [predict_to_omit_masks_unmodified.png](figures/predict_to_omit_masks_unmodified.png)

## Headline Summary (All 4 Aggregations)

Across 45 development frames (the same 3 sequence-disjoint evaluation sequences used to evaluate `a38a04c`; multi-look `development` per `BLIND_LOOKS.md` §4.2) at exact identical pixel-hop budgets `N_hops = round(keep_frac * H * W)`:
- **Keep 50%**:
  - **Mode 2 (1 revisit pass, Fast-Physics)** gains **+12.09 dB** vs 1D `single_sweep_hybrid` (**+11.97 dB** vs `uniform_2d_grid`, best baseline on pooled MSE) on **pooled-MSE PSNR**, **+19.56 dB** on mean per-frame PSNR (**+20.59 dB** vs `uniform_2d_grid`), and **+22.84 dB** on median PSNR (45/45 wins vs both baselines).
  - **Mode 1 Hybrid (0 revisits, Fast-Physics)** gains **+6.17 dB** vs 1D `single_sweep_hybrid` (**+6.05 dB** vs `uniform_2d_grid`) on **pooled-MSE PSNR**, **+8.50 dB** on mean PSNR (**+9.53 dB** vs `uniform_2d_grid`), and **+9.39 dB** on median PSNR (43/45 wins vs both baselines).
- **Keep 25%** (where `uniform_2d_grid` at `39.92 dB` mean / `39.17 dB` pooled is the strongest baseline, edging 1D `single_sweep_hybrid` at `39.68 dB` mean / `38.34 dB` pooled):
  - **Mode 2 (1 revisit pass, Fast-Physics)** gains **+8.87 dB** pooled-MSE PSNR, **+13.02 dB** mean PSNR, and **+14.64 dB** median PSNR over `uniform_2d_grid` (`+9.69 / +13.25 / +14.57 dB` vs 1D hybrid; 45/45 wins vs both).
  - **Mode 1 Hybrid (0 revisits, Fast-Physics)** gains **+3.73 dB** pooled-MSE PSNR, **+4.89 dB** mean PSNR, and **+4.73 dB** median PSNR over `uniform_2d_grid` (`44/45` wins; `+4.55 / +5.12 / +4.66 dB` and `45/45` wins vs 1D hybrid).
- **Val 50% pooled-MSE reversal & Mode 2 tail-risk disclosure**: On the 30 Val time-lapse frames at 50%, Mode 2 (1 revisit pass) wins **29/30** frames (mean `65.43` vs `58.10 dB`, median `68.23` vs `60.13 dB`), but Mode 1 (0 revisits) leads on **pooled-MSE PSNR** (`52.20 dB`, mean MSE `25,890` vs Mode 2's `50.84 dB`, mean MSE `35,363`) due to a single outlier frame (`seq_2020_06_05` `t=9`, Mode 2 MSE `982,975` vs Mode 1 `425,233`). This exposes a genuine Mode 2 failure mode: when the 4×4 coarse scout misses a localized structure, Pass 2 never measures it.
- **Metric conventions**: All reported PSNR values are **whole-image PSNR** using the official challenge formula (`data_range = max(gt) - min(gt) = 65,535` on min–max normalized 16-bit exports). Because measured pixels are copied verbatim, `whole-image PSNR = missing-only PSNR + 3.010 dB` at 50% and `+ 1.249 dB` at 25% identically for every strategy, leaving all paired deltas invariant. Errors reflect `% of frame height range`; above ~65–70 dB, RMSE (~0.03% of range) approaches the ~0.02%–0.10% instrument Laplacian noise floor.

---

## 1. Physics & Novelty Delta vs Closest Prior Art

In hopping-mode SICM, imaging time scales with measured pixel hops `N_hops` rather than whole scan lines, whereas uniform and adaptive 1D row-skipping methods (Ayar et al., *Small Methods* 2025, `doi:10.1002/smtd.202501080`; our `a38a04c` 1D `single_sweep_hybrid`) still spend 40–60% of every measured row hopping across flat glass substrate flanking the cell.

**Closest adaptive hardware SICM prior art**: We explicitly do **not** claim skipping flat glass substrate or adaptive hopping-mode sampling itself as new. Prior hardware SICM literature has already established adaptive hopping-mode and substrate-avoiding scanning:
- **Gu, Zhuang, Wang, Hu, Song & Liao (2024)**, *"The target region focused imaging method for scanning ion conductance microscopy"*, *Ultramicroscopy* 257:113910, `doi:10.1016/j.ultramic.2023.113910` (PMID `38091869`, cited by host paper Ayar et al. 2025): proposes target-region-focused (TRF) hopping-mode SICM avoiding flat glass substrate.
- **Novak et al. (2009)**, *Nature Methods*, `doi:10.1038/nmeth.1306`: foundational adaptive hopping-mode SICM hardware prior art for imaging complex live-cell topography.
- **Jiao, Zhuang, Zhang & He (2021)**, *Anal. Chem.* 93(36):12296–12304, `doi:10.1021/acs.analchem.1c01918`: adaptive sensitivity hopping-mode SICM.
- **Wang et al. (2018)**, *Rev. Sci. Instrum.*, `doi:10.1063/1.5048656` (compressive sensing SICM) and **Zheng et al. (2026)**, *Anal. Chem.* (PMID `42916373`, adaptive approach SICM).

**Our crisp 3-part novelty delta over Gu et al. (2024) TRF-SICM and Ayar et al. (2025)**:
1. **Strictly matched exact pixel-hop benchmarking across 5 strategies on development real live-cell SICM**: Every strategy enforces identical `N_hops = round(keep_frac * H * W)`. Under a matched-solver control (both using the same Fast-Physics 2D Harmonic PDE solver), Mode 2 beats 1D `single_sweep_hybrid` by **+19.91 dB** mean PSNR at 50% (`64.15` vs `44.24 dB`, and `+13.81 dB` at 25%) and beats `uniform_2d_grid` by **+20.59 dB** mean / **+11.97 dB** pooled-MSE PSNR, proving quantitatively that the gain comes from adaptive 2D placement rather than solver swap or 2D geometry alone.
2. **Causal 0-revisit online 2D Mode 1 surviving live-cell lateral drift `>= 2 px`**: Unlike two-pass prescan/ROI methods (Gu et al. 2024 TRF-SICM; our Mode 2) that suffer inter-pass registration seams when live cells migrate, Mode 1 (`revisits == 0`, strictly monotone lexicographic raster order adapting `dx in {1, 2, 4, 8}` and `dy in {1, 2, 3, 4}` causally; 120+100 future-scramble tests with 0 violations) outperforms Mode 2 once lateral inter-pass drift reaches `>= 2 px` at 50% (`+6.08 dB`, 43/45 wins) and `>= 4 px` at 25% (`+3.62 dB`, 43/45 wins).
3. **Finite-sample 5%-hop exchangeable omission-audit conformal certificate**: Reserving 5% of `N_hops` as hidden uniformly random probes inside the omitted "predictable" set yields a per-frame distribution-free error bound valid on average over the random audit draw (~1.00× oracle width, `0.21%–0.51%` certified height error bound) with negligible PSNR cost.

**Hop-time physics caveat**: In real hopping-mode SICM, per-hop dwell time also increases with local surface slope and required backstep/retract height (steep cell membranes and microvilli require larger Z-retraction than flat glass substrate). Consequently, equal `N_hops` is a lower-bound proxy for wall-clock imaging speedup when concentrating hops onto steep cell topography; exact wall-clock gain depends on the microscope's Z-piezo retract schedule and cell-to-substrate height ratio.

---

## 2. Step 1 — Val Redundancy Proof (84 Val Images, `test_images_seen = 0`)

Measured across all 84 Val images (4 disjoint physical sequences):

| Sequence | Images | 4x4 (~6.25% hops) `<0.5%` err | 2x2 (~25% hops) `<0.5%` err | Spearman `r` (`u_scout`, 4x4 block RMS) | Spearman `r` (`u_scout`, pixel) | Spearman `r` (causal top-left 4x4) |
|---|---:|---:|---:|---:|---:|---:|
| `seq_2020_06_05` | 21 | 80.3% | 85.5% | 0.867 | 0.743 | 0.685 |
| `seq_2020_06_16_17` | 57 | 89.7% | 93.4% | 0.881 | 0.691 | 0.745 |
| `seq_2022-02-18` | 2 | 70.5% | 82.3% | 0.801 | 0.555 | 0.582 |
| `seq_2022-04-19` | 4 | 70.2% | 87.5% | 0.808 | 0.573 | 0.475 |
| **All 84 Val (Mean)** | **84** | **85.95%** (med 89.4%) | **90.91%** (med 93.0%) | **0.8725** (med 0.8785, PASS `>=0.70`) | **0.6950** | **0.7131** (PASS `>=0.70`) |

---

## 3. Step 2 — Val Matched-Budget Comparison (30 Causal Frames, Exact `N_hops`, `test_images_seen = 0`)

Per-frame Val CSVs are committed at `artifacts/val_frames_keep50.csv` and `artifacts/val_frames_keep25.csv`. All strategies use Fast-Physics (`solve_gated_harmonic_2d`, 2D Harmonic PDE `L u = 0`) except where frozen `PConv-UNet-Unc V2` (`weights/pconv_unet_unc_best.pt`) is listed:

### Val 30-Frame All-4-Aggregation Summary (Whole-Image PSNR)

| Keep | Strategy | Revisits | Mean PSNR | Median PSNR | PSNR of Mean MSE | Mean MSE | Frozen PConv-V2 Mean PSNR |
|---|---|---:|---:|---:|---:|---:|---:|
| 50% | `uniform_1d_row` (FP) | 0 | 46.62 dB | 43.30 dB | 44.19 dB | 163,712 | 46.73 dB |
| 50% | `uniform_2d_grid` (FP) | 0 | 47.00 dB | 46.44 dB | **45.07 dB** | **133,490** | 47.50 dB |
| 50% | `1D single_sweep_hybrid` (PConv-V2) | 0 | **48.77 dB** | **48.63 dB** | 45.03 dB | 134,803 | 48.77 dB (FP: 48.47 dB) |
| 50% | `mode1_inframe` (FP) | 0 | 52.53 dB | 52.68 dB | 50.24 dB | 40,662 | — |
| 50% | **`mode1_hybrid` (FP)** | **0** | 58.10 dB | 60.13 dB | **52.20 dB** | **25,890** | 45.66 dB* |
| 50% | **`mode2_scout_zoom` (FP, 1 revisit pass)** | **1** | **65.43 dB** | **68.23 dB** | 50.84 dB† | 35,363† | 45.82 dB* |
| 25% | `uniform_1d_row` (FP) | 0 | 43.53 dB | 41.51 dB | 41.00 dB | 341,022 | 44.08 dB |
| 25% | `uniform_2d_grid` (FP) | 0 | 43.87 dB | 42.31 dB | 42.01 dB | 270,673 | 37.28 dB* |
| 25% | `1D single_sweep_hybrid` (PConv-V2) | 0 | **44.64 dB** | **42.31 dB** | **42.27 dB** | **254,594** | 44.64 dB (FP: 44.07 dB) |
| 25% | `mode1_inframe` (FP) | 0 | 45.37 dB | 44.32 dB | 44.07 dB | 168,071 | — |
| 25% | **`mode1_hybrid` (FP)** | **0** | 48.33 dB | 48.92 dB | 45.99 dB | 108,181 | 41.76 dB* |
| 25% | **`mode2_scout_zoom` (FP, 1 revisit pass)** | **1** | **52.28 dB** | **52.44 dB** | **48.01 dB** | **67,891** | 39.54 dB* |

*†Val 50% pooled-MSE reversal: Mode 2 wins 29/30 frames vs Mode 1, but single outlier frame `seq_2020_06_05` `t=9` (Mode 2 MSE `982,975` / `36.40 dB` vs Mode 1 `425,233` / `40.04 dB`) puts Mode 1 ahead on pooled-MSE PSNR (`52.20` vs `50.84 dB`).*
*\*Frozen `PConv-UNet-Unc` V2 was trained strictly on 1D horizontal row masks; sparse 2D point masks are out-of-distribution for its 1D-trained PartialConv residual head.*

### Val 30-Frame Paired Deltas & Win Counts vs Both Baselines

| Keep | Comparison | Delta Mean PSNR | Delta Median PSNR | Delta Pooled-MSE PSNR | Wins |
|---|---|---:|---:|---:|---:|
| 50% | Mode 1 (0 rev) vs 1D hybrid (PConv) | +9.32 dB | +11.50 dB | +7.17 dB | 30/30 |
| 50% | Mode 1 (0 rev) vs `uniform_2d_grid` | +11.10 dB | +13.69 dB | +7.12 dB | 29/30 |
| 50% | Mode 2 (1 revisit pass) vs 1D hybrid (PConv) | +16.66 dB | +19.60 dB | +5.81 dB | 30/30 |
| 50% | Mode 2 (1 revisit pass) vs `uniform_2d_grid` | +18.43 dB | +21.79 dB | +5.77 dB | 29/30 |
| 25% | Mode 1 (0 rev) vs 1D hybrid (PConv, best base) | +3.69 dB | +6.61 dB | +3.72 dB | 27/30 |
| 25% | Mode 1 (0 rev) vs `uniform_2d_grid` | +4.46 dB | +6.61 dB | +3.98 dB | 29/30 |
| 25% | Mode 2 (1 revisit pass) vs 1D hybrid (PConv, best base) | +7.64 dB | +10.13 dB | +5.74 dB | 29/30 |
| 25% | Mode 2 (1 revisit pass) vs `uniform_2d_grid` | +8.40 dB | +10.13 dB | +6.00 dB | 29/30 |

- **All-84 Val standalone check (`prev_rec = None`, Fast-Physics)**:
  - Keep 50%: `u1d=48.60`, `u2d=48.34`, `1D_inf=48.73`, `Mode1_inf (0 rev)=53.14`, `Mode2 (1 revisit pass)=67.97 dB`.
  - Keep 25%: `u1d=45.45`, `u2d=45.19`, `1D_inf=45.20`, `Mode1_inf (0 rev)=45.92`, `Mode2 (1 revisit pass)=56.98 dB`.
- **Mode 1 Causality Scramble Proof**: **120** Val pixel/row future-scramble tests (**0 violations**) + **100** live CPU replay tests across all 3 development evaluation sequences (**0 violations**).
- **Val Kill-Test Bar (`>= +1.0 dB` & `0` causality leaks)**: **PASSED** — Mode 1 (0 rev) clears `+9.32 dB` mean / `+7.17 dB` pooled at 50% and `+3.69 dB` mean / `+3.72 dB` pooled at 25%; Mode 2 (1 revisit pass) clears `+16.66 dB` mean / `+5.81 dB` pooled at 50% and `+7.64 dB` mean / `+5.74 dB` pooled at 25%.

---

## 4. Step 3 — Frozen Development 45-Frame Evaluation & Inter-Pass Drift Crossover

Single frozen pass on the 45 development evaluation frames (`artifacts/replay_adaptive_pack.npz`, 3 sequence-disjoint evaluation sequences × 15 causal frames; multi-look `development` per `BLIND_LOOKS.md` §4.2) using pre-test `rev-0` constants (`1daddaa`):

### Development 45-Frame All-4-Aggregation Summary (Whole-Image PSNR)

| Keep | Strategy | Revisits | Mean PSNR | Median PSNR | PSNR of Mean MSE | Mean MSE | Mean SSIM | PConv-V2 Mean PSNR |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 50% | `uniform_1d_row` (FP) | 0 | 41.72 dB | 42.07 dB | 40.90 dB | 348,801 | 0.9878 | 42.30 dB |
| 50% | `uniform_2d_grid` (FP) | 0 | 43.57 dB | 44.01 dB | **42.92 dB** | **219,394** | 0.9921 | 43.42 dB |
| 50% | `1D single_sweep_hybrid` (PConv-V2) | 0 | **44.59 dB** | **46.06 dB** | 42.80 dB | 225,594 | 0.9904 | 44.59 dB (FP: 44.24 dB) |
| 50% | `mode1_inframe` (FP) | 0 | 48.64 dB | 48.37 dB | 45.15 dB | 131,260 | 0.9940 | — |
| 50% | **`mode1_hybrid` (FP)** | **0** | **53.10 dB** | **55.45 dB** | **48.97 dB** | **54,454** | **0.9969** | 41.88 dB* |
| 50% | `mode1_audit_best` (+5% audit, FP) | 0 | 51.88 dB | 53.15 dB | 48.65 dB | 58,583 | 0.9968 | — |
| 50% | **`mode2_scout_zoom` (FP, 1 revisit pass)** | **1** | **64.15 dB** | **68.90 dB** | **54.89 dB** | **13,944** | **0.9979** | 41.40 dB* |
| 50% | `mode2_audit_best` (+5% audit, FP, 1 rev) | 1 | 63.90 dB | 68.91 dB | 54.93 dB | 13,798 | 0.9979 | — |
| 25% | `uniform_1d_row` (FP) | 0 | 37.71 dB | 37.90 dB | 36.84 dB | 889,562 | 0.9703 | 38.67 dB |
| 25% | **`uniform_2d_grid` (FP, best base)** | **0** | **39.92 dB** | 40.29 dB | **39.17 dB** | **520,485** | 0.9815 | 34.39 dB* |
| 25% | `1D single_sweep_hybrid` (PConv-V2) | 0 | 39.68 dB | **40.36 dB** | 38.34 dB | 628,733 | 0.9760 | 39.68 dB (FP: 39.12 dB) |
| 25% | `mode1_inframe` (FP) | 0 | 42.01 dB | 43.36 dB | 40.92 dB | 347,224 | 0.9847 | — |
| 25% | **`mode1_hybrid` (FP)** | **0** | **44.80 dB** | **45.03 dB** | **42.90 dB** | **220,430** | **0.9885** | 38.61 dB* |
| 25% | `mode1_audit_best` (+5% audit, FP) | 0 | 44.41 dB | 44.29 dB | 42.58 dB | 237,180 | 0.9880 | — |
| 25% | **`mode2_scout_zoom` (FP, 1 revisit pass)** | **1** | **52.93 dB** | **54.93 dB** | **48.04 dB** | **67,485** | **0.9922** | 37.83 dB* |
| 25% | `mode2_audit_best` (+5% audit, FP, 1 rev) | 1 | 52.10 dB | 53.90 dB | 47.84 dB | 70,587 | 0.9918 | — |

### Development 45-Frame Paired Deltas vs 1D Hybrid, `uniform_2d_grid`, and Best Baseline

Best baseline = `max(uniform_2d_grid, 1D single_sweep_hybrid)` per budget and per aggregation. Mode 2 beats Mode 1 on **45/45** development frames at both budgets (at 0 px drift):

| Keep | Strategy vs Baseline | Delta Mean PSNR [95% frame CI] | Delta Median PSNR | Delta Pooled-MSE PSNR | Wins |
|---|---|---:|---:|---:|---:|
| 50% | Mode 1 (0 rev) vs 1D hybrid (PConv) | +8.50 dB [+7.46, +9.45] | +9.39 dB | +6.17 dB | 43/45 |
| 50% | Mode 1 (0 rev) vs `uniform_2d_grid` (FP) | +9.53 dB [+8.20, +10.81] | +11.44 dB | +6.05 dB | 43/45 |
| 50% | **Mode 1 (0 rev) vs Best Baseline** | **+8.50 dB** | **+9.39 dB** | **+6.05 dB** | 43/45 |
| 50% | Mode 2 (1 rev pass) vs 1D hybrid (PConv) | +19.56 dB [+17.37, +21.72] | +22.84 dB | +12.09 dB | 45/45 |
| 50% | Mode 2 (1 rev pass) vs `uniform_2d_grid` (FP) | +20.59 dB [+18.12, +22.90] | +24.90 dB | +11.97 dB | 45/45 |
| 50% | **Mode 2 (1 rev pass) vs Best Baseline** | **+19.56 dB** | **+22.84 dB** | **+11.97 dB** | 45/45 |
| 25% | Mode 1 (0 rev) vs 1D hybrid (PConv) | +5.12 dB [+4.66, +5.58] | +4.66 dB | +4.55 dB | 45/45 |
| 25% | Mode 1 (0 rev) vs `uniform_2d_grid` (FP) | +4.89 dB [+4.20, +5.54] | +4.73 dB | +3.73 dB | 44/45 |
| 25% | **Mode 1 (0 rev) vs Best Baseline** | **+4.89 dB** | **+4.66 dB** | **+3.73 dB** | 44/45 |
| 25% | Mode 2 (1 rev pass) vs 1D hybrid (PConv) | +13.25 dB [+11.68, +14.91] | +14.57 dB | +9.69 dB | 45/45 |
| 25% | Mode 2 (1 rev pass) vs `uniform_2d_grid` (FP) | +13.02 dB [+11.35, +14.72] | +14.64 dB | +8.87 dB | 45/45 |
| 25% | **Mode 2 (1 rev pass) vs Best Baseline** | **+13.02 dB** | **+14.57 dB** | **+8.87 dB** | 45/45 |

**Per-sequence breakdown (50% mean PSNR, 15 frames/seq — 3-sequence spread)**:
- `seq_2020_06_04` (200×300): `u2d=45.88`, `1D_hyb=48.12`, `Mode 1 (0 rev)=57.51`, `Mode 2 (1 rev)=71.02 dB`.
- `seq_gwy_0xx_2` (200×300): `u2d=40.70`, `1D_hyb=40.41`, `Mode 1 (0 rev)=47.34`, `Mode 2 (1 rev)=51.13 dB`.
- `seq_gwy_xx_256` (256×256): `u2d=44.11`, `1D_hyb=45.25`, `Mode 1 (0 rev)=54.44`, `Mode 2 (1 rev)=70.31 dB`.

### Per-Frame 5%-Hop Exchangeable Omission Audit Certificate (90% Target, `alpha = 0.10`)

Per-frame conformal certificate valid **on average over the random audit draw** (without offline calibration). On the 45-frame development split, `N_audit` is `1,500 / 750` on the two 200×300 sequences (`seq_2020_06_04`, `seq_gwy_0xx_2`) and `1,638 / 819` on the 256×256 sequence (`seq_gwy_xx_256`):

| Split / Budget | Mode | `N_audit` / frame | Unmeas Abs Cov | Cert 90% Bound `q_abs` (% range) | Width Ratio vs Oracle | Unmeas Het Cov | Omitted `<0.5%` err |
|---|---|---:|---:|---:|---:|---:|---:|
| Val 50% (30 fr) | Mode 1 Audit (0 rev) | 1500 | 0.8995 | 0.104% | 1.005x | 0.9015 | 98.5% |
| Val 50% (30 fr) | Mode 2 Audit (1 revisit pass) | 1500 | 0.9001 | 0.069% | 1.002x | 0.8990 | 99.9% |
| Val 25% (30 fr) | Mode 1 Audit (0 rev) | 750 | 0.8965 | 0.337% | 0.973x | 0.8963 | 93.6% |
| Val 25% (30 fr) | Mode 2 Audit (1 revisit pass) | 750 | 0.9020 | 0.273% | 1.033x | 0.8987 | 95.4% |
| **Test 50% (45 fr)** | **Mode 1 Audit (0 rev)** | 1500 / 1638 | **0.9002** | **0.248%** | **1.003x** | **0.8996** | **94.9%** |
| **Test 50% (45 fr)** | **Mode 2 Audit (1 revisit pass)** | 1500 / 1638 | **0.9004** | **0.207%** | **1.002x** | **0.9008** | **96.3%** |
| **Test 25% (45 fr)** | **Mode 1 Audit (0 rev)** | 750 / 819 | **0.8983** | **0.507%** | **0.984x** | **0.8976** | **88.0%** |
| **Test 25% (45 fr)** | **Mode 2 Audit (1 revisit pass)** | 750 / 819 | **0.8969** | **0.379%** | **0.981x** | **0.8999** | **90.3%** |

### Inter-Pass Lateral Cell-Drift Crossover (45 Development Frames)

Mode 2 (1 revisit pass) acquires Pass 1 coarse scout pixels on unshifted `gt` and Pass 2 zoom pixels on laterally shifted `shift(gt, delta_x)` (`scipy.ndimage.shift`, `mode='nearest'`, no wrap-around), retaining the stale Pass-1 pixels directly. Mode 1 (0 revisits) scans `shift(gt, delta_x)` in a single monotone sweep (with stale unshifted `prev_rec` for `mode1_hybrid`):

| Budget | Lateral Shift `delta_x` | Mode 1 Hybrid (0 rev) | Mode 1 In-Frame (0 rev) | Mode 2 Scout-Zoom (1 revisit pass) | Mode 1 Hybrid - Mode 2 [95% CI] | Mode 1 Wins |
|---|---:|---:|---:|---:|---|---:|
| **50%** | 0 px | 53.10 dB | 48.64 dB | **64.15 dB** | -11.05 dB [-13.38, -8.84] | 0/45 |
| **50%** | **2 px** | **51.79 dB** | 48.51 dB | 45.71 dB | **+6.08 dB** [+4.76, +7.38] | **43/45** |
| **50%** | **4 px** | **50.92 dB** | 48.19 dB | 41.19 dB | **+9.73 dB** [+8.25, +11.14] | **43/45** |
| **50%** | **8 px** | **49.25 dB** | 47.50 dB | 37.11 dB | **+12.14 dB** [+10.61, +13.62] | **44/45** |
| **25%** | 0 px | 44.80 dB | 42.01 dB | **52.93 dB** | -8.13 dB [-9.70, -6.62] | 0/45 |
| **25%** | **2 px** | 44.00 dB | 41.68 dB | 44.17 dB | **-0.17 dB** [-0.67, +0.31] *(near parity)* | 23/45 |
| **25%** | **4 px** | **43.45 dB** | 41.39 dB | 39.83 dB | **+3.62 dB** [+3.05, +4.18] | **43/45** |
| **25%** | **8 px** | **42.41 dB** | 40.94 dB | 35.39 dB | **+7.02 dB** [+6.21, +7.82] | **45/45** |

**Interpolated crossover & modeling caveats**:
- **Interpolated crossover across tested discrete lateral shifts `{0, 2, 4, 8}` px**: between `0` and `2` px at 50% budget (linearly interpolated `~1.3 px`; no `1 px` shift was run) and `~2 px` at 25% budget (`-0.17 dB`, 23/45 wins at `2 px`, `+3.62 dB`, 43/45 wins at `4 px`).
- **Modeling caveat (asymmetric intra-sweep drift)**: Mode 1 is evaluated as drift-free within its own single sweep (only its `prev_rec` planning prior is stale by `delta_x`). Real live cells moving continuously would also undergo slow intra-frame shear during Mode 1's single sweep, though without the high-frequency inter-pass step discontinuity between interleaved Pass 1 and Pass 2 samples.
- **Naive Mode 2 implementation**: Stale Pass-1 scout pixels are retained directly without motion registration or rejection; dropping or registering Pass-1 samples was not tested. Under this naive implementation, Mode 2 degrades below drift-free non-adaptive baselines (`uniform_2d_grid` 43.57 dB, `1D hybrid` 44.59 dB) at `>= 4 px` (`41.19` and `37.11 dB` at 50%).
- **Rigid horizontal shift only**: Vertical drift, non-rigid cell deformation, and z-drift were not simulated.

---

## 5. Stripped-Environment Plain-CPU Replay (Fail-Loud Tamper Protected)

```sh
env -i PATH="$(dirname "$(command -v python3)"):/usr/bin:/bin" \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 spikes/1.2-epfl-inpainting/predict_to_omit/replay_predict_to_omit.py --replay --workers 4
```

- **Runtime dependencies**: Requires `numpy`, `scipy`, `scikit-image`, and `torch` (CPU) — not bare Python stdlib — and zero external dataset paths beyond committed repository artifacts.
- Pins SHA-256 checksums of all 9 committed artifacts (`val_killtest_summary.json`, `val_frames_keep{50,25}.csv`, `heldout_test_summary.json`, `heldout_frames_keep{50,25}.csv`, `heldout_drift_keep{50,25}.csv`, and `predict_to_omit_masks_unmodified.png`).
- Cross-checks every mean/median/pooled-MSE/SSIM/win-count/audit/drift aggregate directly from all 30 Val rows and all 45 development evaluation rows.
- Live-runs 100 causality scramble tests + live `t=1` spot-checks across all 3 development evaluation sequences (`seq_2020_06_04`, `seq_gwy_0xx_2`, `seq_gwy_xx_256`) at both 50% and 25% budgets across all strategies + drift crossover (`shift=4 px`).
