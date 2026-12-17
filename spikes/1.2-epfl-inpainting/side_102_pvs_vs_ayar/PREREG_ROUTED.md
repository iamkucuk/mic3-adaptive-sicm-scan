# Pre-Registration Addendum: Domain-Routed Filler on PVS-Chosen Rows

> **STATUS: PRE-REGISTRATION COMMITTED BEFORE ANY SCORED RUN OF THE ROUTED ARM.**
> Branch: `side-102-pvs-vs-ayar` (on top of `30d4f26605d4ecccaca131b776241d948d4d9aca`; original [`PREREG.md`](PREREG.md) from `5a7a128` left untouched).
> Evidence level of all numbers produced by this follow-up: **`development`** (the 4 timestamped sequences and 3 stale-prior sequences were previously scored in `pvs_hw/`, `side_102b/`, and `30d4f26`). Zero blind looks are requested or used.

## 1. Motivation & Question

Can the Challenge 1.2 candidate use PVS line choice with the faithful Ayar et al. (2025) Partial-CNN (`ayar2025_pcnn_paper`, frozen row a) as filler at **both** line-skipping hardware budgets (`B50` and `B25`)?

In commit `30d4f26`, `pvs_rows__ayar_paper` beat `pvs_shipped` at `B50` (`+1.210 dB`, 95% CI `[+1.037, +1.438]`) where `RasterPVS` enforces `dy_max = 4` (every missing-row run has length `<= 3`), but collapsed at `B25` (`-16.487 dB`) where `dy_max = 8` creates contiguous missing-row runs of length `4..7`.

## 2. Pre-Registered Routed Arm (`pvs_rows__ayar_paper_routed_bih`)

### 2.1 Domain Threshold & Committed Source (Zero Tuning on These 4 Sequences)

- **Threshold:** `MAX_RUN = 3` consecutive missing rows.
  - Contiguous vertical runs of missing rows of length `L <= 3` (`mask_narrow`) are routed to frozen `ayar2025_pcnn_paper` (row a, out-of-fold).
  - Contiguous vertical runs of missing rows of length `L >= 4` (`mask_wide`) are routed to the fallback filler.
- **Exact committed source:**
  1. Ayar et al. (2025) SI Table S2 ("random selection of horizontal lines with restriction of no masking more than 3 consecutive lines", blueprint `research-ayar2025-pconv-blueprint.md` §2.2 & §5.1).
  2. Committed training mask generator `spikes/1.2-epfl-inpainting/side_102b/ayar_faithful/train_ayar_faithful.py:70-92` (`paper_row_mask(..., max_run=3)`), which enforced `b - a + 1 <= 3` on every training sample of `ayar2025_pcnn_paper`.
- Zero hyperparameter tuning is performed on the 4 timestamped sequences (or on the 3 stale-prior sequences).

### 2.2 Pre-Registered Fallback Choice & Committed Prior Rationale

- **Chosen fallback:** **`biharmonic`** (`models_102b.biharmonic_2d`, `skimage.restoration.inpaint_biharmonic`, physical `[0, dtype_max]` clip only).
- **Committed rationale (prior to and independent of the `30d4f26` B25 scores):**
  1. **No gap-width domain boundary:** Biharmonic inpainting solves $\Delta^2 u = 0$ directly from boundary rows with `0` no-support pixels and `0` physical-bounds clipped pixels across all 5,900 K=3 official-recipe cases (`spikes/1.2-epfl-inpainting/side_102b/RESULTS_AYAR_FAITHFUL.md` §2, `spikes/1.2-epfl-inpainting/README.md` §2.1).
  2. **Stronger general-hole baseline in committed K=3 results:** On the committed 10-recipe K=3 benchmark (`RESULTS_AYAR_FAITHFUL.md` §1–2), `biharmonic` beats `ayar2025_pcnn_10recipe` (`35.384` vs `34.830 dB`; `ayar2025_pcnn_10recipe` vs `biharmonic` = loss, `-0.554 dB`, 95% CI `[-1.333, -0.079]`, `0/3` folds) without `ayar2025_pcnn_10recipe`'s `8,203,233` no-support pixels on large holes.
  3. **No second custom-trained network:** Pairing the author's paper network (`ayar2025_pcnn_paper`) with the organizer's untrained starter baseline (`biharmonic`) adds zero extra trained checkpoints or team-modified training recipes.
  4. **Structural alignment with PVS:** `RasterPVS` only selects strides `g >= 5` (`L >= 4` consecutive skipped rows) where its 9-px windowed linear-bridge error table `E[y, g]` is smallest (smooth, low-curvature regions), where a biharmonic PDE fill is naturally suited.

### 2.3 Two-Stage Domain-Preserving Routing Rule

Given PVS's exact shipped frame mask `mask` (`True` = missing; verified whole-row mask, fail-loud if not whole-row) and observed pixels `y_in = np.where(mask, 0.0, gt)`:
1. Partition `mask` into `mask_wide` (all contiguous vertical missing-row runs of length `L > 3`) and `mask_narrow` (all contiguous vertical missing-row runs of length `1 <= L <= 3`). Assert `mask == mask_wide | mask_narrow` and `~(mask_wide & mask_narrow)`.
2. **If `mask_wide` is empty** (holds for 100% of `B50` frames since `dy_max = 4` enforces `L <= 3`): run frozen out-of-fold `ayar2025_pcnn_paper` directly on `(y_in, mask)`, apply physical `[0, dtype_max]` clip, paste exact observed pixels. `biharmonic` is not invoked (`wide_rows = 0`).
3. **If `mask_wide` is non-empty:**
   - **Stage 1 (Wide-gap fallback):** Run `biharmonic_2d(y_in, mask)` on the true observed pixels `~mask`, physically clip to `[0, dtype_max]`, and form `rec_fb = np.where(mask, bih_clipped, gt)`.
   - **If `mask_narrow` is empty:** return `rec_fb` directly.
   - **Stage 2 (In-domain `ayar_paper` on `mask_narrow` only):** Form `y_stage2 = np.where(mask_narrow, 0.0, rec_fb)` so every out-of-domain wide gap is already filled by `rec_fb` and the mask passed to `ayar2025_pcnn_paper` is strictly `mask_narrow` (assert `max_consecutive(mask_narrow[:, 0]) <= 3`, fail loud). Run `ayar_reconstruct(model_paper, y_stage2, mask_narrow, dmax, dev)`, physically clip on `mask_narrow`, and output `recon = np.where(mask_narrow, pred_clipped, rec_fb)`.
   - Note: By definition of contiguous missing runs, every `mask_narrow` run is bracketed immediately above and below by **true measured rows** in `~mask`. Passing `rec_fb` on farther-away `mask_wide` runs prevents out-of-domain `L >= 4` black holes from entering `ayar_paper`'s 3-pool receptive field.

## 3. Sequences, Budgets, Scorer & Bootstrap (Identical to `PREREG.md`)

- **Primary set:** Exact same 4 timestamped sequences (`seq_2020_06_04`: 43, `seq_2020_06_05`: 21, `seq_2020_06_09_11`: 270, `seq_2020_06_16_17`: 57; total **391 frames**, `200×300 uint16`), budgets `B50` (`T=100.0`, `dy_max=4`) and `B25` (`T=50.0`, `dy_max=8`), frozen out-of-fold `ayar2025_pcnn_paper` checkpoints (fold 0 / 0 / 1 / 2), unmodified `scar.py` (`to_organizer_case`) and `evaluate.py --manifest`.
- **Secondary set:** Exact same 3 untimestamped stale-prior sequences (`seq_gwy_0xx_1`: 80, `seq_gwy_0xx_2`: 46, `seq_gwy_xx_256`: 27; total **153 frames**) at `B50` and `B25`.
- **Bootstrap:** Exact same paired 4-sequence bootstrap (`n_boot = 10,000`, `seed = 20261217`), equal-sequence mean primary + frame-pooled cluster-bootstrap sensitivity CI, with small-cluster disclosure (`N_seq = 4` -> `4^4 = 256` ordered draws, per-sequence means, `k/4` seq sign counts, `w/391` frame win counts).

## 4. Pre-Registered Comparisons & Keep Bar (Written Before Scoring)

### 4.1 Keep Bar

- **KEEP BAR:** `pvs_rows__ayar_paper_routed_bih` passes **if and only if** the 95% 4-sequence bootstrap CI lower bound of `(pvs_rows__ayar_paper_routed_bih - pvs_shipped)` on **missing-pixel `PSNR`** is strictly **`> 0` at BOTH `B50` AND `B25`** (`lo_B50 > 0` AND `lo_B25 > 0`).
- Failing at either budget is reported explicitly as **KEEP BAR NOT MET** (no threshold tuning, no post-hoc fallback swap).

### 4.2 Pre-Registered Pairwise Comparisons (Evaluated at `B50` and `B25`, on `PSNR` and `full_PSNR`)

1. `pvs_rows__ayar_paper_routed_bih` vs `pvs_shipped` (**keep-bar comparison**)
2. `pvs_rows__ayar_paper_routed_bih` vs `pvs_rows__ayar_paper` (effect of routing `L >= 4` runs to biharmonic)
3. `pvs_rows__ayar_paper_routed_bih` vs `pvs_rows__ayar_10recipe` (routed row a + biharmonic vs unrouted row b)
4. `pvs_rows__ayar_paper_routed_bih` vs `pvs_rows__biharmonic` (value of `ayar_paper` on `L <= 3` runs vs biharmonic everywhere)
5. `pvs_rows__ayar_paper_routed_bih` vs `pvs_rows__bridge_allobs` (audit-controlled comparison on identical `~rec.mask`)

## 5. Forced-Failure Checks

Before scoring, assert that the routed filler raises `ValueError` on:
- All-masked input
- NaN observed input
- Zero-variance observed input
- Non-whole-row mask input (e.g., partial-row pixel mask)
