# Pre-Registration: Track 1.2 Final Short Experiment (`side-102-next6`): Combined `2/3 A1 + 1/3 A0` $D_2$ 4-Flip Ensemble + Damped Observed-Row Residual Bias Correction

> **STATUS: PRE-REGISTRATION COMMITTED STRICTLY BEFORE ANY SCORED RUN.**
> Branch: `side-102-next6` (branched from `promote-102-tta` @ `d2fc2136b23301ce9dd70c0118bdb688ad7ce26f`; `final-102` and `promote-102-tta` are untouched).
> Evidence level of all numbers produced by this study: **`development`** (the 4 primary timestamped live-cell SICM sequences and 3 secondary stale-prior sequences were previously scored, and prior side studies `side-102-next4` and `side-102-next5` motivated combining their two complementary mechanisms). Zero held-out or hidden-truth server scorings are requested or used; zero `BLIND_LOOKS.md` rows.

---

## 1. Choice, Source, and Rationale

### Chosen Single Combination on Top of the `promote-102-tta` Routed Headline
Combine the two orthogonal frozen-weight mechanisms evaluated individually in `side-102-next4` (`A1+A0` 4-flip variance reduction) and `side-102-next5` (damped smoothed observed-row residual bias removal) on Stage-2 narrow gaps (`L <= 3`), forming arm `pvs_rows__ayar_paper_a1a0w_flip4_obsres_routed_bih`:

1. **Variance reduction via flip-aligned 2-model ensemble (`2/3 A1 + 1/3 A0`, both under $D_2$ 4-flip TTA):**
   $$\text{pred}_{\text{ens}} = \frac{2}{3}\,\text{flip4}_{A1}(y_{\text{stage2}}, m_{\text{narrow}}) + \frac{1}{3}\,\text{flip4}_{A0}(y_{\text{stage2}}, m_{\text{narrow}})$$
   weighting flip-trained `A1` (`../a1/`, `--aug flips`) 2:1 over no-aug `A0` (`../a0/`, `--aug none`) because `A1` is directly trained for flip symmetry.
2. **Smooth DC/intensity bias removal strictly from true observed rows `obs = ~mask`:**
   $$e_{\text{obs}} = \mathbb{I}[\sim\text{mask}] \cdot (y_{\text{in}} - \text{pred}_{\text{ens}})$$
   $$e_{\text{sm}} = \mathbb{I}[\sim\text{mask}] \cdot \text{gaussian\_filter1d}(e_{\text{obs}}, \sigma=8.0, \text{axis}=1, \text{mode}=\text{"reflect"})$$
   $$\text{pred}_{\text{corr}} = \text{pred}_{\text{ens}} + 0.50 \cdot \text{linear\_2d}(e_{\text{sm}}, \text{mask})$$
   followed by identical physical `[0, dtype_max]` clipping and observed/Stage-1 pixel paste-back.

- **Control (`promote-102-tta` @ `d2fc213`):** `pvs_rows__ayar_paper_a1_flip4_routed_bih`.
- **Variant (this study):** `pvs_rows__ayar_paper_a1a0w_flip4_obsres_routed_bih` (identical PVS row masks, identical budgets `B50`/`B25`, identical Stage-1 `biharmonic_2d` on `L >= 4`, 6 already-committed `WEIGHTS_SHA256SUMS`-pinned OOF checkpoints, zero new training).

### Why This Option Has the Largest Expected Gain and Fits Before 20:12 CET
1. **Complementary per-fold mechanisms:**
   - In `side-102-next4`, `A1+A0` 4-flip ensembling gained `+0.041 dB` (fold 1) and `+0.040 dB` (fold 2) at `B50` and won `4/4` sequences at `B25`, dipping only on fold 0 (`-0.015`, `-0.002 dB`).
   - In `side-102-next5`, damped observed-row residual bias correction (`sigma_x=8.0, gamma=0.50`) gained `+0.012`, `+0.029`, `+0.017 dB` on folds 0 and 1 (307/391 frames) and won `4/4` at `B25` and `3/3` on stale `B50`, dipping only on fold 2 (`-0.022 dB`).
   - Combining variance reduction (`2/3 A1 + 1/3 A0`) with observed-row DC bias removal addresses every fold simultaneously while preserving exact `0.0` NaN-poisoning diff and exact `0.0` $D_2$ 4-flip equivariance.
2. **Pre-run check on 46 disjoint non-primary, non-stale OOF images (`seq_2022-*`):**
   - `A1A0 (0.65/0.35) + obsres (sigma_x=8.0, gamma=0.50)` was super-additive across all 3 folds (`f0 +0.226`, `f1 +0.099`, `f2 +0.166 dB`; overall mean `+0.201 dB`, highest median `+0.062 dB`, `33/46` wins, p10 `-0.063 dB` — half the downside tail of equal 50/50 `-0.121 dB`).
3. **Fits comfortably before 20:12 CET:**
   - Uses only the 6 frozen committed checkpoints (`a1/` and `a0/`), 8 forward passes/frame + 1× shared Stage-1 biharmonic + `< 0.5 ms` CPU `obsres`. Expected runtime on the remote RTX 3090: `~3.5–4.5 min`, finishing ~19:55 CET (~17 min before 20:12 CET).

---

## 2. Datasets, Budgets, Scorer, and Keep Bar

- **Primary set (`development`):** 4 timestamped live-cell SICM sequences (`391` frames).
- **Secondary set (`development`):** 3 stale-prior sequences (`153` frames), reported for completeness without entering the keep bar.
- **Budgets:** `B50` (`B=0.50`, `T=100.0`) and `B25` (`B=0.25`, `T=50.0`).
- **Scorer:** Unmodified `starter_kit/scar.py` and `starter_kit/evaluate.py --manifest`.
- **Bootstrap & KEEP BAR (`development`, identical to `PREREG_NEXT.md` §5):** Paired 4-sequence cluster bootstrap on `variant - control` (`pvs_rows__ayar_paper_a1a0w_flip4_obsres_routed_bih` minus `pvs_rows__ayar_paper_a1_flip4_routed_bih`), `n_boot = 10,000`, `seed = 20261217`, exact summation (`math.fsum`):
  1. At `B50`: `lo_eq_B50 > 0.0` (`win`) on whole-image `full_PSNR` and missing-pixel `PSNR`, **AND**
  2. At `B25`: `hi_eq_B25 >= 0.0` (no loss beyond 95% CI) on whole-image `full_PSNR` and missing-pixel `PSNR`.
- Otherwise report **DROP**. README side study only; neither `KEEP` nor `DROP` alters `final-102` or `promote-102-tta`.

---

## 3. Hard-Stop Integrity Gates (Fail Loud)

1. **Checkpoint integrity & zero leakage:** Verify `k3_split_manifest.json` SHA-256 and pinned `A1` + `A0` `file_sha256`, `state_dict_sha256`, `init_hash`, `steps_completed`, `aug`, and `test_sequences` across all 6 committed checkpoints.
2. **Forced-failure checks:** Assert `ValueError` on `all_masked`, `nan_observed`, `zero_variance`, and `non_whole_row_mask` for both Control and Variant.
3. **NaN-poisoning & $D_2$ flip-equivariance checks (on `200×300`):** Assert `0.0` max abs diff when `gt[mask] = np.nan` and exact `<= 1e-10` flip equivariance across all 3 non-identity $D_2$ axes `(0,)`, `(1,)`, `(0, 1)`.
4. **Control reproduction gate:** Rerun Control matches committed `../routed_next/results/routed_next_*_per_frame.csv.gz` within `max |diff| <= 1e-5`.
5. **Coverage & equal-mask parity gates:** `abs(missing_fraction - mask_coverage) <= 1e-4`, exact per-frame mask/budget parity between Control and Variant, and `over_budget == 0` on all `2,176` scored rows.
