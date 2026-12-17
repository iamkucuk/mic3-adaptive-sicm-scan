# Pre-Registration: Side Study 1.2 — Line-Skip PVS vs Ayar et al. (2025) Partial-CNN

> **STATUS: PRE-REGISTRATION COMMITTED BEFORE ANY SCORED RUN.**
> Branch: `side-102-pvs-vs-ayar` (branched from `fb0f080`).
> Evidence level of all numbers produced by this study: **`development`** (the 4 timestamped sequences and 3 untimestamped stale-prior sequences were previously scored in `pvs_hw/` and `side_102b/`; PVS underwent the V1→V2 redesign on the 4 timestamped sequences; frozen Ayar checkpoints were trained on `k3_split_manifest.json`). Zero blind looks are requested or used.

## 1. Scientific Question

At the same line-skipping hardware budgets used by `pvs_hw` (50% and 25% of dense frame scan time), on the same live-cell SICM sequences and frames, how does Predict-Verify-Skip (PVS: adaptive line selection + spatial/temporal-fused fill) compare against the faithful re-implementation of the host's Partial-CNN (Ayar et al. 2025, *Small Methods* 9(12):e01080; frozen row-a `ayar2025_pcnn_paper` and row-b `ayar2025_pcnn_10recipe` checkpoints, zero retraining) and against `biharmonic`?

The comparison is designed as a single-factor factorial matrix so every adjacent pair of arms differs in one stated factor:
- **Row choice**: PVS adaptive line-skipping (`RasterPVS`), equal-hardware-time uniform line-skipping (`RasterUniform`), and (as a clearly separated fixed-line-count secondary reference) organizer-default `undersampled_2x` / `undersampled_4x`.
- **Filler**: PVS shipped fill (audit-selected spatial vs temporal-fused bridge, withholding audit lines from fill), PVS spatial-only fill, PVS spatial bridge seeing all observed rows (`~rec.mask`, isolating audit-row withholding), `biharmonic_2d`, `ayar2025_pcnn_paper` (frozen row a), and `ayar2025_pcnn_10recipe` (frozen row b).
- **Prior feedback loop**: open-loop filler swap on PVS's exact masks (`pvs_rows__*`) vs closed-loop PVS driven by Ayar row a's previous-frame reconstruction (`pvs_closedloop__ayar_paper`).

## 2. Hardware Cost Model, Budgets & Scope Caveats

The line-skipping hardware assumptions from `spikes/1.2-epfl-inpainting/README.md` remain unchanged:
- Zenodo `24306933` stores per-frame min-max stretched `uint16` (`0..65535`) exports with no calibrated nm/µm Z-scale metadata.
- All masks are applied retrospectively to completed scans (no sparse scan acquired on hardware; Ayar et al. 2025 reports 28.86 dB between two consecutive full scans of a fixed sample).
- Line-skipping uses `pvs_hw/hw_generator.py`'s `TimeModel(k_y=0.01, k_s=0.05)` (`dx_max = 1`, monotone slow axis, row 0 and last row always scanned, `time_total <= T` enforced by `ScanViolation`). Dense time `T_dense = H` line-times.

| Budget Tag | Fraction `B` | Time Budget `T` (`H=200` / `H=256`) | `dy_max` / `age_max` | Equal-Time `RasterUniform` Lines (`H=200`) | Organizer-Default Secondary Reference (Fixed Line Count, `k_y=k_s=0`) |
|---|---:|---|---:|---|---|
| `B50` | `0.50` | `100.0` / `128.0` line-times | `4` / `4` | 93 lines (`53.50%` missing, `T=99.78 <= 100.0`) | `undersampled_2x`: 100 lines (`50.00%` missing, `T=106.0 > 100.0`, masks row 0) |
| `B25` | `0.25` | `50.0` / `64.0` line-times | `8` / `8` | 43 lines (`78.50%` missing, `T=49.40 <= 50.0`) | `undersampled_4x`: 50 lines (`75.00%` missing, `T=56.5 > 50.0`, masks row 199) |

## 3. Sequences, Frames & Out-of-Fold Mapping

All frozen Ayar checkpoints are evaluated strictly **out-of-fold** using the frozen K=3 split `spikes/1.2-epfl-inpainting/drunet_fwsp_k3/k3_split_manifest.json` (SHA-256 `84d127c3614a97dc750887bfd98a08d37b79acc0af7464a8c7eb20464e980fb3`). Before any inference, the script asserts that every checkpoint's `meta["fit_sequences"]` and `meta["val_sequences"]` are disjoint from its `test_sequences` and match the split manifest.

### 3.1 Primary Set: 4 Timestamped Live-Cell SICM Sequences (391 Frames, all 200×300 `uint16`)

PVS uses its committed LOSO hyperparameters from `pvs_hw/results/pvs_loso_summary.json` (`seed=2026`):

| Sequence | Frames | Shape / Dtype | Ayar OOF Fold | PVS LOSO `(kappa, tau)` at B50 | PVS LOSO `(kappa, tau)` at B25 |
|---|---:|---|---:|---|---|
| `seq_2020_06_04` | 43 | `200×300 uint16` | Fold 0 | `(8.0, 4.0)` | `(8.0, 4.0)` |
| `seq_2020_06_05` | 21 | `200×300 uint16` | Fold 0 | `(8.0, 4.0)` | `(8.0, 4.0)` |
| `seq_2020_06_09_11` | 270 | `200×300 uint16` | Fold 1 | `(8.0, 2.0)` | `(8.0, 4.0)` |
| `seq_2020_06_16_17` | 57 | `200×300 uint16` | Fold 2 | `(8.0, 4.0)` | `(8.0, 4.0)` |
| **Total** | **391** | | | | |

### 3.2 Secondary Set: 3 Untimestamped Stale-Prior Stress Sequences (153 Frames)

PVS uses `all4_for_stale_stress` `(kappa=8.0, tau=4.0)` at both B50 and B25 (`seed=2026`):

| Sequence | Frames | Shape / Dtype | Ayar OOF Fold |
|---|---:|---|---:|
| `seq_gwy_0xx_1` | 80 | `200×300 uint16` | Fold 2 |
| `seq_gwy_0xx_2` | 46 | `200×300 uint16` | Fold 0 |
| `seq_gwy_xx_256` | 27 | `256×256 uint16` | Fold 1 |
| **Total** | **153** | | |

## 4. Arms

### 4.1 Primary Equal-Hardware-Time Arms (11 Arms × 2 Budgets = 22 Runs on 391 Frames)

Every arm enforces `time_total <= T`, `0` budget overshoots, physical sensor-dtype bounds `[0, 65535]` only (no `[obs_lo, obs_hi]` clipping), and exact observed-pixel pasting (`recon = np.where(mask, pred_clipped, gt)`).

| Arm ID | Row Choice | Observed Input to Filler | Filler | Temporal Info Used | Single-Factor Role |
|---|---|---|---|---|---|
| `pvs_shipped` | PVS shipped (`RasterPVS`, LOSO) | `~rec.mask & ~rec.audit` | PVS shipped (audit-selected spatial vs temporal-fused bridge) | Prior frame for row choice + fused fill | (a) Shipped PVS anchor (verified against `loso_per_frame.csv.gz`) |
| `pvs_spatial` | PVS shipped (`RasterPVS`, LOSO, `mode="spatial"`) | `~rec.mask & ~rec.audit` | PVS spatial bridge | Prior frame for row choice only | Removes temporal fusion from fill vs `pvs_shipped` |
| `pvs_rows__bridge_allobs` | Exact `pvs_shipped` mask (`rec.mask`) | All `~rec.mask` (incl. audit rows) | PVS spatial bridge | Prior frame for row choice only | Isolates withholding ~5% audit rows from fill vs `pvs_spatial` |
| `pvs_rows__biharmonic` | Exact `pvs_shipped` mask (`rec.mask`) | All `~rec.mask` | `biharmonic_2d` | Prior frame for row choice only | Swaps filler to biharmonic on identical PVS masks |
| `pvs_rows__ayar_paper` | Exact `pvs_shipped` mask (`rec.mask`) | All `~rec.mask` | `ayar2025_pcnn_paper` (frozen row a, OOF) | Prior frame for row choice only | (b1) Swaps filler to Ayar row a on identical PVS masks |
| `pvs_rows__ayar_10recipe` | Exact `pvs_shipped` mask (`rec.mask`) | All `~rec.mask` | `ayar2025_pcnn_10recipe` (frozen row b, OOF) | Prior frame for row choice only | (b2) Swaps filler to Ayar row b on identical PVS masks |
| `pvs_closedloop__ayar_paper` | Closed-loop `RasterPVS` (`pol.prior` = Ayar row a recon of `t-1`) | All `~rec.mask` | `ayar2025_pcnn_paper` (frozen row a, OOF) | Ayar prior for row choice only | Closes prior feedback loop vs `pvs_rows__ayar_paper` |
| `uniform__bridge` | Equal-time `RasterUniform` | All `~rec.mask` | PVS spatial bridge | None | Shipped `pvs_hw` uniform anchor |
| `uniform__biharmonic` | Exact `RasterUniform` mask | All `~rec.mask` | `biharmonic_2d` | None | (d) Equal-time uniform rows + biharmonic |
| `uniform__ayar_paper` | Exact `RasterUniform` mask | All `~rec.mask` | `ayar2025_pcnn_paper` (frozen row a, OOF) | None | (c1) Equal-time uniform rows + Ayar row a |
| `uniform__ayar_10recipe` | Exact `RasterUniform` mask | All `~rec.mask` | `ayar2025_pcnn_10recipe` (frozen row b, OOF) | None | (c2) Equal-time uniform rows + Ayar row b |

### 4.2 Secondary Reference Arms

1. **Organizer-default fixed-line-count masks on the 4 timestamped sequences (391 frames, NOT equal hardware time under `k_y=0.01, k_s=0.05`)**:
   - `org_default__biharmonic`, `org_default__ayar_paper`, `org_default__ayar_10recipe` at `undersampled_2x` (50% lines = 100/200) and `undersampled_4x` (25% lines = 50/200). Scored both with and without row 0 (`nr0`).
2. **Stale-prior stress set on the 3 untimestamped sequences (153 frames, equal-hardware-time B50 & B25)**:
   - `pvs_shipped`, `pvs_rows__bridge_allobs`, `pvs_rows__biharmonic`, `pvs_rows__ayar_paper`, `pvs_rows__ayar_10recipe`, `uniform__bridge`, `uniform__biharmonic`, `uniform__ayar_paper`, `uniform__ayar_10recipe`.

## 5. Metrics & Scoring Contract

Every frame of every arm is round-tripped through unmodified `starter_kit/scar.py` (`to_organizer_case`, SHA-256 `039e7e5ac118aa8a37987539084a7bed9f4aef6ba1fa830d7fec3ea0c0e9cf59`) and scored via unmodified `starter_kit/evaluate.py --manifest` (SHA-256 `817eb4631c6b6164a1544a43c4affbf852c2cb39a4c2c53296a83178093c6f09`), asserting 0 skipped rows.

Metrics recorded per frame in raw `.csv.gz` logs:
- **Primary accuracy**: missing-pixel `PSNR` (dB, challenge headline) and whole-image `full_PSNR` (dB, Ayar et al. 2025 Eq. 4).
- **Structure & fidelity**: missing-pixel `SSIM`, whole-image `full_SSIM`, `MAE`, `NRMSE`, `spectrum_error`.
- **Row-0-excluded (`nr0_*`)**: recorded for organizer-default arms (where `undersampled_2x` masks row 0). On equal-time `RasterPVS` and `RasterUniform`, row 0 is always measured (`nr0 == all`).
- **Diagnostics & cost**: `missing_fraction`, `lines_traversed`, `time_total`, `time_budget`, `over_budget`, `n_clipped_px`, `hole_mask0_px` (hidden pixels where Ayar's updated mask stays 0), and per-frame filler wall-clock `fill_ms`.

## 6. Aggregation, Sequence Bootstrap & Win/Tie/Loss Rule

- **Primary aggregation**: **equal-sequence mean** across the 4 timestamped sequences (`mean_4seq = (1/4) * sum_s mean_t(metric[s, t])`), matching `pvs_hw/RESULTS.md` so the 270-frame sequence `seq_2020_06_09_11` does not dominate 69% of the summary.
- **Secondary aggregation**: **frame-pooled mean** across all 391 frames (matching unmodified `evaluate.py` stdout), reported alongside `mean_4seq` in every summary table.
- **Paired sequence bootstrap**: For each pre-registered pairwise comparison `(A vs B)` and metric (`PSNR`, `full_PSNR`), compute the per-sequence mean paired differences `d_s = mean_t(M_A[s, t] - M_B[s, t])` for the 4 sequences. Draw `B = 10,000` bootstrap resamples (`random.Random(20261217)`) of size `K = 4` with replacement from the 4 sequences; compute the resample equal-sequence mean `(1/4) * sum_{j=1}^4 d_{s_j*}`; take linear-interpolated 2.5th and 97.5th percentiles `[lo, hi]`. Also compute the frame-pooled sequence cluster bootstrap CI (`sum S_{s_j*} / sum n_{s_j*}`) as a sensitivity check.
- **Win / Tie / Loss decision rule** (on the primary equal-sequence 95% bootstrap CI `[lo, hi]` for `A - B`):
  - **win**: `lo > 0`
  - **loss**: `hi < 0`
  - **tie**: `lo <= 0 <= hi`
- **Small-cluster disclosure**: With `N_seq = 4`, a sequence cluster bootstrap samples from `4^4 = 256` ordered draws (35 distinct multisets). Every pairwise table therefore reports per-sequence deltas, `k/4` sequence sign counts, `w/391` frame win counts, and the frame-pooled cluster-bootstrap CI alongside the primary CI.

### Pre-Registered Pairwise Comparisons (Evaluated at B50 and B25, on `PSNR` and `full_PSNR`)

1. `pvs_shipped` vs `uniform__ayar_paper` (end-to-end: PVS vs equal-time uniform + Ayar row a)
2. `pvs_shipped` vs `uniform__ayar_10recipe` (end-to-end: PVS vs equal-time uniform + Ayar row b)
3. `pvs_shipped` vs `uniform__biharmonic` (end-to-end: PVS vs equal-time uniform + biharmonic)
4. `pvs_rows__ayar_paper` vs `pvs_shipped` (filler swap on PVS rows: Ayar row a vs PVS shipped fill)
5. `pvs_rows__ayar_10recipe` vs `pvs_shipped` (filler swap on PVS rows: Ayar row b vs PVS shipped fill)
6. `pvs_rows__ayar_paper` vs `pvs_rows__bridge_allobs` (audit-controlled filler swap on PVS rows: Ayar row a vs PVS spatial bridge, both seeing all `~rec.mask`)
7. `pvs_rows__ayar_paper` vs `pvs_rows__biharmonic` (Ayar row a vs biharmonic on PVS rows)
8. `pvs_rows__ayar_paper` vs `uniform__ayar_paper` (row-choice isolation holding Ayar row a fixed)
9. `pvs_rows__ayar_10recipe` vs `uniform__ayar_10recipe` (row-choice isolation holding Ayar row b fixed)
10. `pvs_rows__biharmonic` vs `uniform__biharmonic` (row-choice isolation holding biharmonic fixed)
11. `uniform__ayar_paper` vs `uniform__biharmonic` (filler isolation on equal-time uniform rows: Ayar row a vs biharmonic)
12. `uniform__ayar_10recipe` vs `uniform__biharmonic` (filler isolation on equal-time uniform rows: Ayar row b vs biharmonic)
13. `pvs_closedloop__ayar_paper` vs `pvs_rows__ayar_paper` (closed-loop Ayar prior vs open-loop PVS bridge prior)
14. `pvs_closedloop__ayar_paper` vs `pvs_shipped` (full closed-loop PVS+Ayar hybrid vs shipped PVS)

## 7. Anchor & Forced-Failure Checks

1. **PVS anchor check**: `pvs_shipped` and `uniform__bridge` per-frame `PSNR`, `full_PSNR`, `SSIM`, `lines_traversed`, and `missing_fraction` must match committed `pvs_hw/results/loso_per_frame.csv.gz` within `1e-5` dB.
2. **Forced-failure checks**: All-masked input, NaN observed input, zero-variance observed input, and an over-budget raster schedule must raise (`ValueError` / `ScanViolation`) before scoring starts.
3. **Zero-leakage check**: Checkpoint metadata (`fit_sequences`, `val_sequences`, `test_sequences`) checked against `k3_split_manifest.json` on all 6 checkpoints (3 folds × row a & row b).
