# Pre-Registration: Track 1.2 Next Improvement to Submitted Routed Headline (`side-102-next`)

> **STATUS: STAGE 0 PRE-REGISTRATION COMMITTED STRICTLY BEFORE ANY SCORED RUN.**
> Branch: `side-102-next` (branched from judge candidate `final-102` @ `f3f49022970ca3fe47703884d8967341a782a9b0`; `final-102` and all existing `results/` / `results_routed_a1/` files are left untouched).
> Evidence level of all numbers produced by this study: **`development`** (the 4 primary timestamped live-cell SICM sequences and 3 secondary stale-prior sequences were previously scored in `pvs_hw/`, `side_102b/`, `side_102_pvs_vs_ayar/`, and `routed_a2/`). Zero held-out or hidden-truth server scorings are requested or used; zero `BLIND_LOOKS.md` rows.

---

## 1. Stage 0 Choice, Source, and Rationale

### Chosen Single Change to the Submitted Method
Apply a **$D_2$ 4-flip geometric test-time self-ensemble** (`id`, horizontal flip, vertical flip, horizontal+vertical flip) to the existing frozen **flip-trained** author-network narrow-gap filler **A1** (`ayar2025_pcnn_paper_flips`, `--aug flips`) inside our submitted Track 1.2 domain-routed PVS pipeline:

- **Control (current submitted headline on `final-102` @ `f3f4902`):** `pvs_rows__ayar_paper_a1_routed_bih` (PVS line planner + `MAX_RUN = 3` routing + Stage-1 `biharmonic_2d` on `L >= 4` + single-pass OOF A1 Partial-CNN on `L <= 3`).
- **Variant (this study):** `pvs_rows__ayar_paper_a1_flip4_routed_bih` (identical PVS masks, identical `MAX_RUN = 3` routing, identical Stage-1 `biharmonic_2d`, identical frozen OOF A1 checkpoints; Stage-2 narrow-gap inference averages the 4 inverse-flipped raw predictions over $D_2 = \{\text{id}, H, V, HV\}$ before `[0, dtype_max]` clipping and exact observed-pixel paste).

### Source in Prior Track 1.2 Reports
1. **`side-102-flip-route` (`32c17a3`, Option 3 — `ayar_reconstruct_flip4`):** Previously tested the exact 4-flip geometric self-ensemble (`id`, `hflip`, `vflip`, `hvflip`) **only on unaugmented A0** (`ayar2025_pcnn_paper`). On unaugmented A0, 4-flip TTA **dropped** paper-like whole-image PSNR by `-0.085 dB` (`43.919 -> 43.834 dB`) because A0 was trained without flips, making flipped inputs slightly out-of-distribution.
2. **`side-102-aug-flips` (`cc7c5ac`, Arm A1) and `side-102-routed-a1` (`372c961`, promoted to `final-102` @ `f3f4902`):** Retrained the exact Partial-CNN with random independent horizontal ($p=0.5$) and vertical ($p=0.5$) flips of paired `(image, row_mask)` crops — the exact 4-element group $D_2$. Swapping A0 -> A1 inside the routed headline raised primary 4-sequence missing-pixel and whole-image PSNR by `+0.101 dB` `[+0.041, +0.160]` (`4/4` sequences) at `B50` and `+0.011 dB` `[+0.005, +0.015]` (`4/4` sequences) at `B25`.
3. **`side-102-routed-a2` (`6cc1b81`), `side-102-aug-rot8` (`b3288c5`), and `side-102-aug-intensity` (`3a19d71`):** Evaluated rotation+flip (A2) and intensity (A3) weight replacements.

### Why This Candidate Has the Highest Expected Gain on the Routed Headline
| Candidate | Available Weights / Runtime | Expected Gain on Routed B50 Headline | Decision |
|---|---|---|---|
| **(a) A3 intensity weights in routed headline** | Only fold 1 trained on remote GPU host; folds 0 & 2 would need ~50 min training | **Negative expected gain:** On fold 1 paper-like narrow-row masks (`L <= 3`, matching B50), A3 scored `44.022 dB` vs A0 `44.028 dB` (`-0.006 dB`, `DO NOT KEEP`) and **`-0.119 dB` below A1 (`44.141 dB`)**. Likely to `DROP` vs A1 like A2 did. | Rejected |
| **(b) Per-gap choice between A1 and A3/A2 (validation-selected)** | A2 has 3 folds; A3 only fold 1 on remote GPU host | **Zero/negative expected gain:** At B50 (100% narrow gaps `L in {1, 2, 3}`), A2 lost to A1 on `4/4` primary sequences (`-0.132 dB` `[-0.180, -0.102]`; `-0.203, -0.096, -0.120, -0.109 dB`), and A3 trails A1 by `-0.119 dB` on fold-1 paper-like. Wide gaps (`L >= 4`, B25 only) are already routed to `biharmonic_2d`. | Rejected |
| **(c) $D_2$ 4-flip TTA on flip-trained A1 (`a1_flip4`)** | All 3 frozen OOF A1 checkpoints already pinned and present on remote GPU host; **~3 min inference + scoring**, zero new training | **Strictly positive expected gain:** A1 was trained symmetrically under $D_2 = \{\text{id}, H, V, HV\}$; every $g \in D_2$ preserves whole-row masks and exact run lengths (`L <= 3`), so all 4 views are strictly in-distribution for A1 (unlike unaugmented A0 in `side-102-flip-route` or $90^\circ$ rotations in A2 that break SICM row-scan anisotropy). By Jensen's inequality for strictly convex MSE, averaging 4 equal-risk views strictly lowers MSE by the inter-flip variance $\frac{1}{4}\sum_g \|g^{-1}(f_{\text{A1}}(g(x))) - \bar{f}(x)\|_2^2 > 0$, lifting both `full_PSNR` and `PSNR` at B50 and B25 with zero extra parameters or tuning. | **Selected** |

---

## 2. Fold-Matched Weight Verification (Zero Leakage)

Both Control and Variant use the exact same 3 frozen OOF A1 (`--aug flips`, `side-102-aug-flips` @ `cc7c5ac`) checkpoints trained under `--mode paper` (`max_run = 3`) on the K=3 outer sequence-grouped split (`spikes/1.2-epfl-inpainting/drunet_fwsp_k3/k3_split_manifest.json`, SHA-256 `84d127c3614a97dc750887bfd98a08d37b79acc0af7464a8c7eb20464e980fb3`), with identical `init_hash` (`f90feaf78d160474c070e0f2f53273dbf1e8181cb27fda52ec0289ff28a15aba`) and per-fold steps (`10,449 / 12,199 / 11,937`):

| Sequence | Set | Frames | Assigned OOF Fold | Frozen A1 (`aug=flips`) `state_dict_sha256` |
|---|---|---:|---:|---|
| `seq_2020_06_04` | Primary | 43 | 0 | `69d67e71a2da1d9ff7664701f2100ba21687989c1a3228f95e0edf187806afd9` |
| `seq_2020_06_05` | Primary | 21 | 0 | `69d67e71a2da1d9ff7664701f2100ba21687989c1a3228f95e0edf187806afd9` |
| `seq_2020_06_09_11` | Primary | 270 | 1 | `c126f5c530d7020f0459140ecd4a0771bd3a59514aae364c382cbbe4ad89548b` |
| `seq_2020_06_16_17` | Primary | 57 | 2 | `1e477cfd756c3b20a03ef2a33a513812c4ef775a4bb0ec5824cf22bbc32b0941` |
| `seq_gwy_0xx_1` | Secondary (stale) | 80 | 2 | `1e477cfd756c3b20a03ef2a33a513812c4ef775a4bb0ec5824cf22bbc32b0941` |
| `seq_gwy_0xx_2` | Secondary (stale) | 46 | 0 | `69d67e71a2da1d9ff7664701f2100ba21687989c1a3228f95e0edf187806afd9` |
| `seq_gwy_xx_256` | Secondary (stale) | 27 | 1 | `c126f5c530d7020f0459140ecd4a0771bd3a59514aae364c382cbbe4ad89548b` |

Every scored frame is strictly out-of-fold (`test_sequences` disjoint from `fit_sequences` and `val_sequences`, verified programmatically before inference). Both arms run on the identical remote GPU host (RTX 3090) with `torch.backends.cudnn.deterministic = True`, TF32 disabled, and single-threaded BLAS/OpenMP (`OMP_NUM_THREADS=1`).

---

## 3. Arms (Single-Factor Swap)

1. **Control (`pvs_rows__ayar_paper_a1_routed_bih`):** Unmodified submitted routed headline (`run_routed_pvs_ayar.routed_reconstruct_single`, `MAX_RUN = 3`, Stage-1 `biharmonic_2d` on `L >= 4`, single-pass OOF A1 on `L <= 3`). Rerun in the same session and verified per-frame against committed `../results_routed_a1/routed_a1_primary_per_frame.csv.gz` and `../results_routed_a1/routed_a1_stale_per_frame.csv.gz`.
2. **Variant (`pvs_rows__ayar_paper_a1_flip4_routed_bih`):** Identical PVS masks, `MAX_RUN = 3`, Stage-1 `biharmonic_2d` precomputed wide-gap fill (`rec_fb`), and fold-matched frozen A1 weights. Stage-2 narrow-gap (`L <= 3`) inference runs `ayar_reconstruct_flip4`:
   - Evaluates unmodified `ayar_reconstruct` on all 4 orientations `FLIPS = ((), (1,), (0,), (0, 1))` of `(y_stage2, mask_narrow)`.
   - Inverse-flips each raw prediction `pred_f` and support mask `mfin_f` back to the original frame orientation.
   - Computes the exact `float64` average `pred_raw = (pred_id + pred_h + pred_v + pred_hv) / 4.0`.
   - Applies physical `[0, dtype_max]` clipping via `clip_physical(pred_raw, mask_narrow, dmax)` and exact observed-pixel paste (`np.where(mask_narrow, pred_c, rec_fb)`).
   - Counts `hole_mask0_px = int((mask_narrow & ~mfin_all).sum())` where `mfin_all = mfin_id & mfin_h & mfin_v & mfin_hv`.
   - Records exact `stage1_bih_ms`, `stage2_ayar_ms`, and `fill_ms` per frame to disclose the 4x neural inference latency cost transparently.

---

## 4. Datasets, Budgets, Metrics, and Scorer

- **Primary set (`development`):** 4 timestamped live-cell SICM sequences (`seq_2020_06_04`: 43, `seq_2020_06_05`: 21, `seq_2020_06_09_11`: 270, `seq_2020_06_16_17`: 57; total **391 frames**, `200x300 uint16`).
- **Secondary set (`development`):** 3 untimestamped stale-prior sequences (`seq_gwy_0xx_1`: 80, `seq_gwy_0xx_2`: 46, `seq_gwy_xx_256`: 27; total **153 frames**), reported for completeness without entering the keep bar.
- **Budgets:** Both `B50` (`B=0.50`, `T=100.0`, `dy_max=4`, `0` wide rows) and `B25` (`B=0.25`, `T=50.0`, `dy_max=8`).
- **Scorer:** Unmodified `starter_kit/scar.py` (`to_organizer_case`) and unmodified `starter_kit/evaluate.py --manifest`.
- **Metrics:** Whole-image `full_PSNR` (dB) and missing-pixel `PSNR` (dB) — note that for paired equal-mask reconstructions with exact observed-pixel paste, `Δfull_PSNR == ΔPSNR` identically on every frame modulo scorer display rounding — plus `SSIM`, `full_SSIM`, `MAE`, and `fill_ms`.

---

## 5. Bootstrap and Keep Bar (Copied from `routed_a2/PREREG.md` §5, Committed Before Scoring)

- **Bootstrap (identical to `PREREG_ROUTED.md`, `PREREG_ROUTED_A1.md`, and `routed_a2/PREREG.md`):**
  - Paired 4-sequence cluster bootstrap on `variant - control` (`pvs_rows__ayar_paper_a1_flip4_routed_bih` minus `pvs_rows__ayar_paper_a1_routed_bih`), `n_boot = 10,000`, `seed = 20261217`, linear quantile interpolation at `0.025` and `0.975`, exact summation (`math.fsum`).
  - Primary estimator: equal-sequence mean (`pt_eq`, 95% CI `[lo_eq, hi_eq]`).
  - Sensitivity estimator: frame-pooled cluster bootstrap (`pt_pool`, 95% CI `[lo_pool, hi_pool]`).
  - Verdict rule per budget: `win` if `lo_eq > 0.0`, `loss` if `hi_eq < 0.0`, `tie` otherwise.
  - Small-cluster disclosure: `N_seq = 4` implies `4^4 = 256` ordered draws; per-sequence mean deltas, `k/4` sequence sign counts, and `w/391` frame win counts are reported alongside every CI.
- **KEEP BAR (`development`):** Report **KEEP** if and only if, on the full primary 4-sequence comparison (`variant - control`):
  1. At `B50` (50% budget): whole-image `full_PSNR` (and missing-pixel `PSNR`) gain has a strictly positive 95% 4-sequence bootstrap CI lower bound (`lo_eq_B50 > 0.0`, i.e., `win`), **AND**
  2. At `B25` (25% budget): no loss beyond the 95% CI on whole-image `full_PSNR` (and missing-pixel `PSNR`) (`hi_eq_B25 >= 0.0`, i.e., `win` or `tie`, not `loss`).
- Otherwise report **DROP**.
- **No merge:** A `KEEP` verdict does **not** merge into `final-102`; promotion requires owner approval.

---

## 6. Hard-Stop Integrity Gates (Fail Loud)

1. **Checkpoint integrity & zero leakage:** Verify `k3_split_manifest.json` SHA-256, zero overlap between `fit_sequences`/`val_sequences` and `test_sequences`, `aug == 'flips'`, exact `steps_completed` (`10,449 / 12,199 / 11,937`), exact `init_hash`, and exact `state_dict_sha256` against committed `../results_routed_a1/routed_a1_run_meta.json` on all 3 folds.
2. **Forced-failure checks:** Assert `ValueError` on `all_masked`, `nan_observed`, `zero_variance`, and `non_whole_row_mask` for both Control A1 and Variant A1-flip4.
3. **NaN-poisoning leak test & flip-equivariance check:** Assert `0.0` max abs diff when masked ground-truth pixels are replaced by `NaN` before entering `routed_reconstruct_flip4`, and assert `D_2` flip invariance of `ayar_reconstruct_flip4` on synthetic/test-free inputs (`max |diff| <= 1e-3` in `[0, 65535]` units).
4. **Control reproduction gate:** Rerun Control (`pvs_rows__ayar_paper_a1_routed_bih`) must match committed `../results_routed_a1/routed_a1_primary_per_frame.csv.gz` (782 rows) and `../results_routed_a1/routed_a1_stale_per_frame.csv.gz` (306 rows) within `max |diff| <= 1e-5` on `PSNR` and `full_PSNR` (and exact `lines_traversed`, `wide_rows`, `narrow_rows`, `missing_fraction` within `1e-12`).
5. **Coverage & equal-mask parity gates:** Every scored row (2,176 rows total: 1,564 primary + 612 stale) must satisfy `abs(missing_fraction - mask_coverage) <= 1e-4`, exact control/variant mask & budget parity, and `over_budget == 0`.
