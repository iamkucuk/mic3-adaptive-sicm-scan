# Pre-registration V2: Gate-2 Blocker Fixes, Physics Upgrades, and Equal-Footing Controls (`pvs_hw`)

Status: **frozen before running the updated V2 GPU evaluation.** This file and all code
changes below are committed together before executing the V2 LOSO, Tier B, and equal-footing K=3
runs. Every result is auto-generated from raw per-frame / per-case `.csv.gz` logs by
`generate_results_md.py` with zero hand-transcribed numbers.

**Clarification on V1 pre-registration (`PREREG.md`):** The V1 freeze commit (`efae1b7`) cited
upstream commit `1fa9b3c` by typo while pinning the exact SHA-256 digests of upstream
`KalininGroup/2026_ML_for_Microscopy` commit `1f534a2` (`scar.py` `039e7e5a...cf59`, `evaluate.py`
`817eb463...6f09`); commit `31e6d22` corrected only that commit-hash string with identical file
hashes.

## 1. Pre-Registered Fixes Closing All 6 Mid-Sprint BLOCKERs + Finding 7–9

1. **KQ4 Leak-Free LOSO Calibration & UQ Scale Parity (Finding 4):**
   - `uniform_rotating_fused` is integrated directly into `run_pvs_loso.py`. For each held-out
     sequence `s`, its offline calibration factor `lam_rot_fused` is computed by running the 3
     non-scored sequences `o != s` using strictly `sel[s]["tau"]` and `sel[s]["uniform_family"]`
     (never `sel[o]`), eliminating cross-fold hyperparameter contamination.
   - In `pvs.py`, `uniform`, `slads_erd`, and `mode2_upper` use the identical `fo["spatial"]["s"]`
     uncertainty scale (`sqrt(sigma_n^2 + (jump * 4u(1-u))^2)`) as `pvs`, removing the `s_oneline`
     asymmetry.

2. **Physics & Robustness Fixes in `pvs.py` (Finding 7):**
   - **Budget-proportional raster audit lines:** `audit_lines = max(2, int(round(0.05 * budget)))`
     (`5` lines at `B = 0.50`, `2`–`3` lines at `B = 0.25`) instead of fixed `10` lines, removing
     the 20% audit-budget starvation at `B = 0.25` (K1).
   - **Severe-loss-only scar wake-up:** `RasterPVS.next_line` forces `wake = max(wake, 1)` only
     when `valid.mean() < 0.85` (severe line loss), not on a single partial-scar pixel (K8).
   - **Scale-invariant 2D local-roughness normalized surprise:** Before `win_max_mean`, pixel
     innovation `|values - (a * p + b)|` is divided by
     `maximum(|a| * local_range_9x9(prior), max(|a| * prior_sn, 0.005 * |a| * prior_range))`,
     where `local_range_9x9 = max_9x9(prior) - min_9x9(prior)`. This suppresses normal cell-rim
     displacements while preserving high SNR on flat-substrate emerging bumps (K4b).

3. **External Baselines & Modality Scope (Finding 5):**
   - **`slads_erd` (SLADS-style Expected Reduction in Distortion, Godaliyadda et al. 2018 / Zhang
     et al. 2018):** Causal dynamic sampler allocating lines (raster) or 2D points (hopping) from
     a local weighted-gradient + local-variance ERD proxy on the prior reconstruction at the exact
     same hardware-time budget `T`, scored via unmodified `evaluate.py --manifest`.
   - **`gp_kriging` (2D Anisotropic Matérn-3/2 Gaussian Process / Kriging):** Probabilistic spatial
     reconstructor with per-frame estimated pitch ratio `rho` and analytical GP posterior standard
     deviation evaluated on equal-time uniform scans via unmodified `evaluate.py --manifest`.
   - **Modality Scope Disclaimer:** Zenodo record `24306933` contains 590 real live-cell SICM/AFM
     images and **0 real STEM images**. All real-data claims apply strictly to live-cell SICM/AFM
     topography; real STEM remains out of scope. Synthetic hexagonal lattice Bragg-POCS in
     `method.py` is upgraded to symmetric-boundary DCT-II soft-thresholded POCS so it beats
     `biharmonic` on periodic lattices, and is labelled explicitly as a synthetic sanity check.

4. **Equal-Footing Static K=3 10-Recipe Evaluation, Unclipped Predictions & Fail-Loud (Findings 1 & 6):**
   - `run_k3_10recipes.py` evaluates `linear`, `biharmonic`, `kalman_rts`, and `drunet_ft` on all
     5,900 official `scar.py` CLI cases (`--seed 2026`) under **both** equal-footing regimes:
     (i) `gate_outliers = False` on all 4 fillers, and (ii) identical `detect_outlier_rows_2d`
     (`gate_outliers = True`) applied equally to all 4 fillers.
   - Silent `[obs_lo, obs_hi]` / `[0, 1]` peak clipping is removed from `kalman_rts.py`,
     `method.py`, and `run_k3_10recipes.py`; predictions are bounded only to the physical sensor
     dtype range (`[0, 65535]` for uint16, `[0, 255]` for uint8) and exact clipped-pixel counts
     are logged.
   - `kalman_rts_reconstruct_2d` and `linear_reconstruct` raise loud `ValueError` on `~obs.any()`
     or non-finite observed pixels. The buggy fallback mask generator in `calibrate_masked.py` is
     deleted (fails loud if pinned `scar.py` is absent).

5. **100% Traceable Raw Logs, Auto-Generated `RESULTS.md`, and Live Replay Spot-Check (Findings 3, 8, 9):**
   - Every table (Tier A LOSO, stale-prior stress, time sweeps, K2 adaptive hop, K4 events, K5
     warp, K7 latency, K8 perturbations, and K=3 10-recipe) writes a raw per-frame / per-case
     `.csv.gz` trace under `pvs_hw/results/`.
   - `generate_results_md.py` renders `pvs_hw/RESULTS.md` directly from those `.csv.gz` traces,
     including per-frame steep-edge MAE and P95 error (top-10% GT gradient stratum, Finding 9).
   - `replay_pvs_hw.py` keeps its pure-stdlib SHA-pinned CSV-to-JSON verifier AND adds `--live`
     to execute `pvs.run_sequence` + `hw_generator` live on CPU over `artifacts/replay_adaptive_pack.npz`
     (`seq_2020_06_04`, `t = 0..15`) and assert exact parity against `loso_per_frame.csv.gz`.


## 2. Paired Referee Audit Addendum (Frozen Before V2 GPU Execution)

6. **3-Group Stratified Split-Conformal Audit Calibration (Audit BLOCKER F-2):**
   - `pvs.py` partitions skipped and audit pixels strictly without ground truth into 3
     reconstruction-gradient strata (`0–50%`, `50–85%`, `85–100%` of `hypot(grad_y(F_raw), grad_x(F_raw))`)
     and computes exact finite-sample split-conformal quantiles `lam_g` per group over a rolling
     window (`8` frames for line-skipping with height-stratified non-cannibalizable audit target rows;
     `3` frames for hopping). Pass bar: overall `cov90` within `0.90 ± 0.01` AND steepest-10%
     cell-edge `cov90 >= 0.85` at both 50% and 25% budgets.
7. **Retract-Height Hop Time (`phi_z > 0`), Physical Seconds Table & Profile Naming (Audit F-4):**
   - `run_pvs_loso.py` evaluates `phi_z in {0.3, 0.6}` under both fixed safe retract (`base_h = -1`,
     0 crashes) and causal slope-dependent retract (`base_h in {0.15, 0.30, 0.50}`), reporting
     equal-retract-weighted-time missing-pixel PSNR deltas (`PVS - Uniform`) alongside crash counts.
   - Adds a physical seconds-per-frame table anchored to the measured `500 s` `200×300` frame
     interval across the host's `1–2 µm` flat cells and `5–8 µm` neurons (`settle = 0 ms` and
     `2.0 ms` assumed).
   - Labels the line-scan profile explicitly as **"line-skipping cost model (continuous-raster AFM /
     line-skipped SICM)"** rather than claiming AFM hardware data.
8. **Additional Fail-Loud Guards (Audit F-9):**
   - `hw_generator.simulate_raster` raises `ScanViolation` if `time_total > time_budget` (verified
     as violation #6 in `compliance_tests.py` C5).
   - `pvs.run_sequence` and `run_k3_10recipes.py` raise `RuntimeError` instead of substituting a
     default uncertainty scale when calibration pools or `lam_offline` are absent.

## 3. Owner Priority Addendum — Organizer Paper (`pconv_k3`, Ayar et al. 2025) on All 10 Official Recipes

9. **Full 5-Filler Equal-Footing K=3 Benchmark on All 10 Official `scar.py` Recipes (`5,900` Cases):**
   - `train_pconv_k3_cuda.py` retrains `PConvUNetUnc` (`pconv_k3`, 6.8M params, exact `fairness_k3_pconv/run_k3_pconv.py` `CFG`, fresh init `seed=102`, identical init state hash across all 3 folds) on the exact sequence-grouped K=3 folds (`143/303/144`, 0 sequence overlap, same row-mask training distribution as `drunet_ft`).
   - `run_k3_10recipes.py` evaluates all 5 fillers (`linear`, `biharmonic`, `kalman_rts`, `drunet_ft`, `pconv_k3`) across all `5,900` official `scar.py` CLI cases (`--seed 2026`) under BOTH equal-footing regimes (`ungated` and `gated`, unclipped to `[obs_lo, obs_hi]`, bounded only to physical sensor dtype), saving all `59,000` rows (`5,900 × 5 × 2`) to `k3_10recipes_per_case.csv.gz` and verifying them in `replay_pvs_hw.py`.
   - Paper-reported reference from Ayar et al. (2025, *Small Methods*, DOI `10.1002/smtd.202501080`: `~43 dB` on 815-image dataset / `39.30 dB` real partial scan vs full scan) is cited clearly as a paper-reported reference next to our exact 590-image K=3 reproduction.
