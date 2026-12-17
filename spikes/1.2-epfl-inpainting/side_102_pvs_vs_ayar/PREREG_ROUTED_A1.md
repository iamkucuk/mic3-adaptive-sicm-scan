# Pre-Registration: Domain-Routed Headline with Flip-Trained Author-Network Weights (A1)

> **STATUS: PRE-REGISTRATION COMMITTED BEFORE ANY SCORED RUN OF THIS STUDY.**
> Branch: `side-102-routed-a1` (branched from `pvs-hw-102-routed` @ `abbe4c62e2ec4d6ac40b1936ba295a0958665697`; existing `PREREG.md`, `PREREG_ROUTED.md`, `RESULTS.md`, and committed `results/` left untouched).
> Evidence level of all numbers produced by this study: **`development`** (the 4 primary timestamped sequences and 3 secondary stale-prior sequences were previously looked at in `pvs_hw/`, `side_102b/`, and `side_102_pvs_vs_ayar/`). Zero held-out or blind looks are requested or used; zero `BLIND_LOOKS.md` rows.

## 1. Question & Context

Does the Track 1.2 routed headline (`pvs_rows__ayar_paper_routed_bih`, branch `pvs-hw-102-routed`, `PREREG_ROUTED.md`, `run_routed_pvs_ayar.py`) improve when its author-network filler (`ayar2025_pcnn_paper`, trained without augmentation) is swapped to the flip-trained author-network weights from side study A1 (`side-102-aug-flips` @ `cc7c5ac`, `ayar2025_pcnn_paper_flips`), holding every other component identical?

- **Inference only:** Zero new training is performed.
- **No tuning:** Routing threshold (`MAX_RUN = 3`), Stage-1 fallback (`biharmonic_2d`), PVS line-selection parameters (`loso_selection`), budgets (`B50`, `B25`), fold assignments, and scorer (`evaluate.py`) are held 100% fixed.

## 2. Fold-Matched Weight Verification (Zero Leakage)

Both control (A0) and variant (A1) checkpoints were trained under `--mode paper` (`max_run = 3`) on the identical K=3 outer sequence-grouped split (`spikes/1.2-epfl-inpainting/drunet_fwsp_k3/k3_split_manifest.json`, SHA-256 `84d127c3614a97dc750887bfd98a08d37b79acc0af7464a8c7eb20464e980fb3`) with identical initialization hash (`f90feaf78d160474c070e0f2f53273dbf1e8181cb27fda52ec0289ff28a15aba`), identical `fit_sequences`, identical `val_sequences`, identical `test_sequences`, and equal per-fold optimizer steps (`fold 0: 10,449`, `fold 1: 12,199`, `fold 2: 11,937`):

| Sequence | Set | Frames | Assigned OOF Fold | A0 (`aug=None`) `state_dict_sha256` | A1 (`aug=flips`, `cc7c5ac`) `state_dict_sha256` |
|---|---|---:|---:|---|---|
| `seq_2020_06_04` | Primary | 43 | 0 | `2c992572f9f7518a55f105b847b925c39b2dcf5ae3175f3ac8f66c1306719b35` | `69d67e71a2da1d9ff7664701f2100ba21687989c1a3228f95e0edf187806afd9` |
| `seq_2020_06_05` | Primary | 21 | 0 | `2c992572f9f7518a55f105b847b925c39b2dcf5ae3175f3ac8f66c1306719b35` | `69d67e71a2da1d9ff7664701f2100ba21687989c1a3228f95e0edf187806afd9` |
| `seq_2020_06_09_11` | Primary | 270 | 1 | `ba67fbf7062f9bee8182de5b402486e52195cece7efa37245f39e6a38d5bf1b5` | `c126f5c530d7020f0459140ecd4a0771bd3a59514aae364c382cbbe4ad89548b` |
| `seq_2020_06_16_17` | Primary | 57 | 2 | `06f76f61b70f3769faefb9a632dad68825452493afa07d8d587348797f286cf4` | `1e477cfd756c3b20a03ef2a33a513812c4ef775a4bb0ec5824cf22bbc32b0941` |
| `seq_gwy_0xx_1` | Secondary (stale) | 80 | 2 | `06f76f61b70f3769faefb9a632dad68825452493afa07d8d587348797f286cf4` | `1e477cfd756c3b20a03ef2a33a513812c4ef775a4bb0ec5824cf22bbc32b0941` |
| `seq_gwy_0xx_2` | Secondary (stale) | 46 | 0 | `2c992572f9f7518a55f105b847b925c39b2dcf5ae3175f3ac8f66c1306719b35` | `69d67e71a2da1d9ff7664701f2100ba21687989c1a3228f95e0edf187806afd9` |
| `seq_gwy_xx_256` | Secondary (stale) | 27 | 1 | `ba67fbf7062f9bee8182de5b402486e52195cece7efa37245f39e6a38d5bf1b5` | `c126f5c530d7020f0459140ecd4a0771bd3a59514aae364c382cbbe4ad89548b` |

Every scored frame is evaluated strictly out-of-fold (`test_sequences` disjoint from `fit_sequences` and `val_sequences`, verified programmatically before inference).

## 3. Arms (Equal Footing, Single-Factor Swap)

Both arms execute through the identical code path (`routed_reconstruct_single` in `run_routed_pvs_ayar.py`, `MAX_RUN = 3`, Stage-1 `biharmonic_2d` on `L >= 4` runs, Stage-2 Partial-CNN on `L <= 3` runs, physical `[0, dtype_max]` clip, exact observed-pixel paste):

1. **Control (`pvs_rows__ayar_paper_routed_bih`):** Routed headline as is, using frozen OOF A0 unaugmented `ayar2025_pcnn_paper` checkpoints. Rerun from the same code path as the variant and verified per-frame against committed `results/routed_primary_per_frame.csv.gz` and `results/routed_stale_per_frame.csv.gz`.
2. **Variant (`pvs_rows__ayar_paper_a1_routed_bih`):** Identical routed code path, PVS masks, Stage-1 biharmonic fill, and fold assignment, swapping only the Partial-CNN checkpoints to frozen OOF A1 flip-trained `ayar2025_pcnn_paper_flips` checkpoints (`side-102-aug-flips` @ `cc7c5ac`).

## 4. Datasets, Budgets, Metrics & Scorer

- **Primary set (`development`):** 4 timestamped live-cell SICM sequences (`seq_2020_06_04`: 43, `seq_2020_06_05`: 21, `seq_2020_06_09_11`: 270, `seq_2020_06_16_17`: 57; total **391 frames**, `200x300 uint16`).
- **Secondary set (`development`):** 3 untimestamped stale-prior sequences (`seq_gwy_0xx_1`: 80, `seq_gwy_0xx_2`: 46, `seq_gwy_xx_256`: 27; total **153 frames**), reported for completeness without entering the keep bar.
- **Budgets:** Both `B50` (`B=0.50`, `T=100.0`, `dy_max=4`, `0` wide rows) and `B25` (`B=0.25`, `T=50.0`, `dy_max=8`).
- **Metrics:**
  - **Primary metric:** Missing-pixel `PSNR` (dB).
  - **Secondary metric:** Whole-image `full_PSNR` (dB).
  - Additional organizer metrics (`SSIM`, `full_SSIM`, `MAE`, etc.) are logged from unmodified `starter_kit/evaluate.py --manifest` after round-tripping through unmodified `starter_kit/scar.py` (`to_organizer_case`).

## 5. Bootstrap & Keep Bar (Committed Before Scoring)

- **Bootstrap (identical to `PREREG_ROUTED.md` / `replay_pvs_vs_ayar.py`):** Paired 4-sequence cluster bootstrap on `variant - control` (`pvs_rows__ayar_paper_a1_routed_bih` minus `pvs_rows__ayar_paper_routed_bih`), `n_boot = 10,000`, `seed = 20261217`, linear quantile interpolation at `0.025` and `0.975`.
  - Primary estimator: equal-sequence mean (`pt_eq`, 95% CI `[lo_eq, hi_eq]`).
  - Sensitivity estimator: frame-pooled cluster bootstrap (`pt_pool`, 95% CI `[lo_pool, hi_pool]`).
  - Verdict rule per budget (identical to `replay_pvs_vs_ayar.py:218`): `win` if `lo_eq > 0.0`, `loss` if `hi_eq < 0.0`, `tie` otherwise.
  - Small-cluster disclosure: `N_seq = 4` implies `4^4 = 256` ordered draws; per-sequence mean deltas, `k/4` sequence sign counts, and `w/391` frame win counts are reported alongside every CI.
- **KEEP BAR (`development`):** Report **KEEP** if and only if, on the primary 4-sequence missing-pixel `PSNR` comparison (`variant - control`):
  1. At `B50` (50% budget): 95% bootstrap CI lower bound is strictly positive (`lo_eq_B50 > 0.0`, i.e., `win`), **AND**
  2. At `B25` (25% budget): no loss (`hi_eq_B25 >= 0.0`, i.e., `win` or `tie`, not `loss`).
- Otherwise report **DROP**.
- No changes are made to the candidate branch `pvs-hw-102-routed`; merging is the owner's decision.

## 6. Hard Stop & Integrity Gates (Fail Loud)

1. **Control reproduction gate:** Rerun control must match committed `results/routed_primary_per_frame.csv.gz` (782 rows) and `results/routed_stale_per_frame.csv.gz` (306 rows) on `PSNR` and `full_PSNR` within `max |diff| <= 1e-5` (and exact `lines_traversed` and `missing_fraction` within `1e-12`). Any mismatch aborts the study.
2. **Coverage integrity gate:** Every scored row (primary and stale, control and variant, B50 and B25) must satisfy `abs(missing_fraction - mask_coverage) <= 1e-4`, where `mask_coverage = float(mask.mean())`. Any violation aborts the run.
3. **Forced-failure checks:** Before scoring, assert `routed_reconstruct_single` raises `ValueError` on all-masked, NaN observed, zero-variance observed, and non-whole-row mask inputs for both A0 and A1 models.
4. **Equal-mask parity:** Assert exact per-frame equality of `lines_traversed`, `missing_fraction`, `wide_rows`, and `narrow_rows` between control and variant, and `over_budget == 0` on every row.
