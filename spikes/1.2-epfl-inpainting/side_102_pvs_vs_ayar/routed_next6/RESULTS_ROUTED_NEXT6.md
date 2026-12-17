# RESULTS_ROUTED_NEXT6 — Combined 2/3 A1 + 1/3 A0 4-Flip Ensemble + Damped Observed-Row Residual Correction (`side-102-next6`)

> Branch: `side-102-next6` (branched from `promote-102-tta` @ `d2fc213`). `final-102` and `promote-102-tta` are untouched.
> Evidence level of every number in this report: **`development`** (4 primary timestamped live-cell sequences and 3 secondary stale-prior sequences were previously scored). Held-out / blind looks: **none**; this scoring is recorded as development look 8 (not held out) in `BLIND_LOOKS.md` §7.

## 1. Pre-Registered Verdict (`PREREG_NEXT6.md` §2, `development`)

- **Decision against pre-registered keep bar:** **`KEEP`**
  - Keep bar requires `variant - control` (`pvs_rows__ayar_paper_a1a0w_flip4_obsres_routed_bih` minus `pvs_rows__ayar_paper_a1_flip4_routed_bih`) on primary 4-sequence whole-image `full_PSNR` and missing-pixel `PSNR` (equal-sequence 95% cluster bootstrap CI, `n_boot=10,000`, `seed=20261217`) to satisfy `lo_eq(B50) > 0` **and** `hi_eq(B25) >= 0`.
  - **`B50` (50% budget, `T=100.0`, `dy_max=4`):** `Δfull_PSNR = +0.030 dB`, 95% 4-seq CI `[+0.012, +0.046]` (`win` → **PASS**; `4/4` seqs positive, `322/391` frames improved; frame-pooled cluster CI `+0.044 [+0.011, +0.052]`). Missing-pixel `ΔPSNR = +0.030 dB`, 95% CI `[+0.012, +0.046]` (`win`).
  - **`B25` (25% budget, `T=50.0`, `dy_max=8`):** `Δfull_PSNR = +0.003 dB`, 95% 4-seq CI `[+0.002, +0.006]` (`win` → **PASS (no loss)**; `4/4` seqs positive, `245/391` frames improved; frame-pooled cluster CI `+0.003 [+0.002, +0.007]`). Missing-pixel `ΔPSNR = +0.003 dB`, 95% CI `[+0.002, +0.006]` (`win`).
  - Small-cluster disclosure: `N_seq = 4` implies `4^4 = 256` ordered draws; per-sequence means and frame win counts are given in §3.

## 2. Integrity & Control Reproduction Gates

- **Control reproduction (primary, 782 frames vs committed `../routed_next/results/routed_next_primary_per_frame.csv.gz`):** `max |ΔPSNR| = 0.000e+00 dB`, `max |Δfull_PSNR| = 0.000e+00 dB`, `max |ΔSSIM| = 0.000e+00`, `max |Δmissing_fraction| = 0.000e+00` (**PASS**, tol `1e-5`).
- **Control reproduction (stale, 306 frames vs committed `../routed_next/results/routed_next_stale_per_frame.csv.gz`):** `max |ΔPSNR| = 0.000e+00 dB`, `max |Δfull_PSNR| = 0.000e+00 dB`, `max |ΔSSIM| = 0.000e+00`, `max |Δmissing_fraction| = 0.000e+00` (**PASS**, tol `1e-5`).
- **Coverage integrity (`abs(missing_fraction - mask_coverage) <= 1e-4`):** `2176/2176` rows passed (`max_abs_cov_diff = 5.000e-07`).
- **Forced-failure, NaN-poisoning & D2-equivariance checks (`results/routed_next6_forced_failure.json`):** 4/4 `ValueError` checks passed on control (`A1-flip4`) and 4/4 on variant (`A1A0w-flip4 + obsres`); NaN-poisoning max abs diff `0.0` on both; D2 flip equivariance on `200x300` max abs diff `<= 1e-10` across all 3 flip axes.
- **Verbatim `evaluate.py` stdout (`results/routed_next6_evaluate_stdout.txt`):** `8/8` sections matched raw CSV pooled means.
- **Hardware & threads:** remote GPU host (NVIDIA GeForce RTX 3090), `workers = 6` (`<= 24` CPU thread cap), peak GPU `309.4 MB`, runtime `236.83 s`.

## 3. Primary 4-Sequence Results (`development`, 391 frames per budget)

| Budget | Arm (`development`, identical PVS masks) | PSNR mean4 | PSNR pool391 | full_PSNR mean4 | full_PSNR pool391 | SSIM mean4 | No-sup px | Fill med ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| B50 | Control (A1 4-flip) (`pvs_rows__ayar_paper_a1_flip4_routed_bih`) | 44.613 | 43.988 | 47.229 | 46.587 | 0.9911 | 0 | 25.8 |
| B50 | Variant (2/3 A1 + 1/3 A0 4-flip + obsres) (`pvs_rows__ayar_paper_a1a0w_flip4_obsres_routed_bih`) | 44.643 | 44.032 | 47.259 | 46.631 | 0.9912 | 0 | 57.0 |
| B25 | Control (A1 4-flip) (`pvs_rows__ayar_paper_a1_flip4_routed_bih`) | 39.851 | 39.175 | 40.889 | 40.207 | 0.9701 | 0 | 300.4 |
| B25 | Variant (2/3 A1 + 1/3 A0 4-flip + obsres) (`pvs_rows__ayar_paper_a1a0w_flip4_obsres_routed_bih`) | 39.854 | 39.178 | 40.892 | 40.210 | 0.9701 | 0 | 324.4 |

### 3.1 Paired Bootstrap: Variant (2/3 A1 + 1/3 A0 4-flip + obsres) − Control (A1 4-flip)

| Budget | Metric | Δ mean4 | 95% 4-seq CI | Verdict | Δ pool391 [95% CI] | Seqs+ | Frames+ |
|---|---|---:|---:|---:|---:|---:|---:|
| B50 | full_PSNR (whole) | +0.030 | [+0.012, +0.046] | win | +0.044 [+0.011, +0.052] | 4/4 | 322/391 |
| B50 | PSNR (missing) | +0.030 | [+0.012, +0.046] | win | +0.044 [+0.011, +0.052] | 4/4 | 322/391 |
| B50 | SSIM (missing) | +0.0001 | [+0.0000, +0.0003] | win | +0.0001 [+0.0000, +0.0002] | 4/4 | 347/391 |
| B25 | full_PSNR (whole) | +0.003 | [+0.002, +0.006] | win | +0.003 [+0.002, +0.007] | 4/4 | 245/391 |
| B25 | PSNR (missing) | +0.003 | [+0.002, +0.006] | win | +0.003 [+0.002, +0.007] | 4/4 | 246/391 |
| B25 | SSIM (missing) | +0.0000 | [-0.0000, +0.0000] | tie | +0.0000 [-0.0000, +0.0000] | 3/4 | 242/391 |

### 3.2 Per-Sequence Breakdown (Primary 4 Sequences)

| Budget | Sequence (frames, OOF fold) | Ctrl PSNR | Var PSNR | ΔPSNR | Ctrl full_PSNR | Var full_PSNR | Δfull_PSNR |
|---|---|---:|---:|---:|---:|---:|---:|
| B50 | `seq_2020_06_04` (n=43, f0) | 44.158 | 44.162 | +0.004 | 46.782 | 46.786 | +0.004 |
| B50 | `seq_2020_06_05` (n=21, f0) | 40.727 | 40.753 | +0.026 | 43.392 | 43.419 | +0.026 |
| B50 | `seq_2020_06_09_11` (n=270, f1) | 42.778 | 42.831 | +0.053 | 45.373 | 45.426 | +0.053 |
| B50 | `seq_2020_06_16_17` (n=57, f2) | 50.789 | 50.826 | +0.037 | 53.369 | 53.406 | +0.037 |
| B25 | `seq_2020_06_04` (n=43, f0) | 38.327 | 38.329 | +0.002 | 39.368 | 39.370 | +0.002 |
| B25 | `seq_2020_06_05` (n=21, f0) | 36.316 | 36.317 | +0.001 | 37.368 | 37.370 | +0.001 |
| B25 | `seq_2020_06_09_11` (n=270, f1) | 37.913 | 37.915 | +0.002 | 38.943 | 38.945 | +0.002 |
| B25 | `seq_2020_06_16_17` (n=57, f2) | 46.848 | 46.856 | +0.008 | 47.877 | 47.885 | +0.008 |

### 3.3 Context vs `pvs_shipped` (from committed `../results/primary_per_frame.csv.gz`)

| Budget | Comparison (missing-pixel PSNR) | Δ mean4 | 95% 4-seq CI | Verdict | Seqs+ | Frames+ |
|---|---|---:|---:|---:|---:|---:|
| B50 | Control (A1 4-flip) − pvs_shipped | +1.371 | [+1.131, +1.648] | win | 4/4 | 389/391 |
| B50 | Variant (2/3 A1 + 1/3 A0 4-flip + obsres) − pvs_shipped | +1.401 | [+1.172, +1.657] | win | 4/4 | 390/391 |
| B25 | Control (A1 4-flip) − pvs_shipped | +0.411 | [+0.094, +0.716] | win | 3/4 | 311/391 |
| B25 | Variant (2/3 A1 + 1/3 A0 4-flip + obsres) − pvs_shipped | +0.415 | [+0.095, +0.718] | win | 3/4 | 311/391 |

## 4. Secondary Stale-Prior Sequences (`development`, 3 sequences / 153 frames, not in keep bar)

| Budget | Ctrl PSNR mean3 | Var PSNR mean3 | ΔPSNR [95% 3-seq CI] | Seqs+ | Frames+ | Δfull_PSNR [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| B50 | 38.882 | 38.941 | +0.059 [+0.017, +0.118] (win) | 3/3 | 113/153 | +0.059 [+0.017, +0.118] |
| B25 | 34.071 | 34.059 | -0.012 [-0.063, +0.019] (tie) | 2/3 | 113/153 | -0.012 [-0.063, +0.019] |

| Budget | Stale Sequence (frames, OOF fold) | Ctrl PSNR | Var PSNR | ΔPSNR | Ctrl full_PSNR | Var full_PSNR | Δfull_PSNR |
|---|---|---:|---:|---:|---:|---:|---:|
| B50 | `seq_gwy_0xx_1` (n=80, f2) | 40.666 | 40.682 | +0.017 | 43.268 | 43.285 | +0.017 |
| B50 | `seq_gwy_0xx_2` (n=46, f0) | 35.040 | 35.158 | +0.118 | 37.636 | 37.754 | +0.118 |
| B50 | `seq_gwy_xx_256` (n=27, f1) | 40.941 | 40.983 | +0.042 | 43.578 | 43.619 | +0.042 |
| B25 | `seq_gwy_0xx_1` (n=80, f2) | 35.679 | 35.699 | +0.019 | 36.711 | 36.731 | +0.019 |
| B25 | `seq_gwy_0xx_2` (n=46, f0) | 30.889 | 30.895 | +0.006 | 31.920 | 31.926 | +0.006 |
| B25 | `seq_gwy_xx_256` (n=27, f1) | 35.645 | 35.583 | -0.063 | 36.702 | 36.640 | -0.063 |

## 5. Raw Artifacts & Replay

- Pre-registration: `PREREG_NEXT6.md`
- Runner: `run_routed_next6.py`
- Raw per-frame CSVs: `results/routed_next6_primary_per_frame.csv.gz` (1,564 rows), `results/routed_next6_stale_per_frame.csv.gz` (612 rows)
- Verbatim `evaluate.py` stdout: `results/routed_next6_evaluate_stdout.txt`
- Bootstrap JSON: `results/routed_next6_bootstrap.json`
- Run metadata & forced-failure logs: `results/routed_next6_run_meta.json`, `results/routed_next6_forced_failure.json`
- Replay command: `env -i PATH=/usr/bin:/bin /usr/bin/python3 -O spikes/1.2-epfl-inpainting/side_102_pvs_vs_ayar/routed_next6/replay_routed_next6.py`
