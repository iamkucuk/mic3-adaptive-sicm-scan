# RESULTS_ROUTED_NEXT — Track 1.2 Routed Headline with D2 4-Flip TTA on Flip-Trained A1 (`side-102-next`)

> Branch: `side-102-next` (branched from `final-102` @ `f3f4902`). `final-102` is untouched; promotion requires owner approval.
> Evidence level of every number in this report: **`development`** (the 4 primary timestamped live-cell sequences and 3 secondary stale-prior sequences were previously scored). Held-out / blind looks: **none**; this scoring is recorded as development look 7 (not held out) in `BLIND_LOOKS.md` §7.

## 1. Pre-Registered Verdict (`PREREG_NEXT.md` §5, `development`)

- **Decision against pre-registered keep bar:** **`KEEP`**
  - Keep bar requires `variant - control` (`pvs_rows__ayar_paper_a1_flip4_routed_bih` minus `pvs_rows__ayar_paper_a1_routed_bih`) on primary 4-sequence whole-image `full_PSNR` (and missing-pixel `PSNR`, equal-sequence 95% cluster bootstrap CI, `n_boot=10,000`, `seed=20261217`) to satisfy `lo_eq(B50) > 0` **and** no loss beyond the 95% CI at `B25` (`hi_eq(B25) >= 0`).
  - **`B50` (50% budget, `T=100.0`, `dy_max=4`):** `Δfull_PSNR = +0.060 dB`, 95% 4-seq CI `[+0.055, +0.066]` (`win` → **PASS**; `4/4` seqs positive, `310/391` frames improved; frame-pooled cluster CI `+0.063 [+0.055, +0.066]`). Missing-pixel `ΔPSNR = +0.060 dB`, 95% CI `[+0.055, +0.066]` (`win`).
  - **`B25` (25% budget, `T=50.0`, `dy_max=8`):** `Δfull_PSNR = +0.007 dB`, 95% 4-seq CI `[+0.004, +0.010]` (`win` → **PASS (no loss)**; `4/4` seqs positive, `279/391` frames improved; frame-pooled cluster CI `+0.009 [+0.005, +0.010]`). Missing-pixel `ΔPSNR = +0.007 dB`, 95% CI `[+0.004, +0.010]` (`win`).
  - Small-cluster disclosure: `N_seq = 4` implies `4^4 = 256` ordered draws; per-sequence means and frame win counts are given in §3.

## 2. Integrity & Control Reproduction Gates

- **Control reproduction (primary, 782 frames vs committed `../results_routed_a1/routed_a1_primary_per_frame.csv.gz`):** `max |ΔPSNR| = 0.000e+00 dB`, `max |Δfull_PSNR| = 0.000e+00 dB`, `max |ΔSSIM| = 0.000e+00`, `max |Δmissing_fraction| = 0.000e+00` (**PASS**, tol `1e-5`).
- **Control reproduction (stale, 306 frames vs committed `../results_routed_a1/routed_a1_stale_per_frame.csv.gz`):** `max |ΔPSNR| = 0.000e+00 dB`, `max |Δfull_PSNR| = 0.000e+00 dB`, `max |ΔSSIM| = 0.000e+00`, `max |Δmissing_fraction| = 0.000e+00` (**PASS**, tol `1e-5`).
- **Coverage integrity (`abs(missing_fraction - mask_coverage) <= 1e-4`):** `2176/2176` rows passed (`max_abs_cov_diff = 5.000e-07`).
- **Forced-failure, NaN-poisoning & D2-equivariance checks (`results/routed_next_forced_failure.json`):** 4/4 `ValueError` checks passed on control (A1) and 4/4 on variant (A1-flip4); NaN-poisoning max abs diff `0.0` on both; D2 flip equivariance on `200x300` max abs diff `0.0` across all 3 flip axes.
- **Verbatim `evaluate.py` stdout (`results/routed_next_evaluate_stdout.txt`):** `8/8` sections matched raw CSV pooled means.
- **Hardware & threads:** remote GPU host (NVIDIA GeForce RTX 3090), `workers = 6` (`<= 6` CPU thread cap), peak GPU `261.79 MB`, runtime `440.97 s`.

## 3. Primary 4-Sequence Results (`development`, 391 frames per budget)

| Budget | Arm (`development`, identical PVS masks) | PSNR mean4 | PSNR pool391 | full_PSNR mean4 | full_PSNR pool391 | SSIM mean4 | No-sup px | Fill med ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| B50 | Control (A1, 1-pass) (`pvs_rows__ayar_paper_a1_routed_bih`) | 44.553 | 43.925 | 47.168 | 46.524 | 0.9909 | 0 | 56.5 |
| B50 | Variant (A1, D2 4-flip) (`pvs_rows__ayar_paper_a1_flip4_routed_bih`) | 44.613 | 43.988 | 47.229 | 46.587 | 0.9911 | 0 | 211.5 |
| B25 | Control (A1, 1-pass) (`pvs_rows__ayar_paper_a1_routed_bih`) | 39.844 | 39.166 | 40.882 | 40.198 | 0.9701 | 0 | 407.8 |
| B25 | Variant (A1, D2 4-flip) (`pvs_rows__ayar_paper_a1_flip4_routed_bih`) | 39.851 | 39.175 | 40.889 | 40.207 | 0.9701 | 0 | 567.7 |

### 3.1 Paired Bootstrap: Variant (A1 4-flip) − Control (A1 1-pass)

| Budget | Metric | Δ mean4 | 95% 4-seq CI | Verdict | Δ pool391 [95% CI] | Seqs+ | Frames+ |
|---|---|---:|---:|---:|---:|---:|---:|
| B50 | full_PSNR (whole) | +0.060 | [+0.055, +0.066] | win | +0.063 [+0.055, +0.066] | 4/4 | 310/391 |
| B50 | PSNR (missing) | +0.060 | [+0.055, +0.066] | win | +0.063 [+0.054, +0.066] | 4/4 | 310/391 |
| B50 | SSIM (missing) | +0.0001 | [+0.0001, +0.0002] | win | +0.0002 [+0.0001, +0.0002] | 4/4 | 343/391 |
| B25 | full_PSNR (whole) | +0.007 | [+0.004, +0.010] | win | +0.009 [+0.005, +0.010] | 4/4 | 279/391 |
| B25 | PSNR (missing) | +0.007 | [+0.004, +0.010] | win | +0.009 [+0.005, +0.010] | 4/4 | 279/391 |
| B25 | SSIM (missing) | +0.0000 | [+0.0000, +0.0000] | win | +0.0000 [+0.0000, +0.0000] | 4/4 | 295/391 |

### 3.2 Per-Sequence Breakdown (Primary 4 Sequences)

| Budget | Sequence (frames, OOF fold) | Ctrl PSNR | Var 4-flip PSNR | ΔPSNR | Ctrl full_PSNR | Var 4-flip full_PSNR | Δfull_PSNR |
|---|---|---:|---:|---:|---:|---:|---:|
| B50 | `seq_2020_06_04` (n=43, f0) | 44.103 | 44.158 | +0.055 | 46.726 | 46.782 | +0.055 |
| B50 | `seq_2020_06_05` (n=21, f0) | 40.660 | 40.727 | +0.067 | 43.326 | 43.392 | +0.067 |
| B50 | `seq_2020_06_09_11` (n=270, f1) | 42.713 | 42.778 | +0.066 | 45.307 | 45.373 | +0.066 |
| B50 | `seq_2020_06_16_17` (n=57, f2) | 50.735 | 50.789 | +0.054 | 53.315 | 53.369 | +0.054 |
| B25 | `seq_2020_06_04` (n=43, f0) | 38.320 | 38.327 | +0.007 | 39.361 | 39.368 | +0.007 |
| B25 | `seq_2020_06_05` (n=21, f0) | 36.314 | 36.316 | +0.002 | 37.367 | 37.368 | +0.002 |
| B25 | `seq_2020_06_09_11` (n=270, f1) | 37.903 | 37.913 | +0.010 | 38.933 | 38.943 | +0.010 |
| B25 | `seq_2020_06_16_17` (n=57, f2) | 46.838 | 46.848 | +0.010 | 47.867 | 47.877 | +0.010 |

### 3.3 Context vs `pvs_shipped` (from committed `../results/primary_per_frame.csv.gz`)

| Budget | Comparison (missing-pixel PSNR) | Δ mean4 | 95% 4-seq CI | Verdict | Seqs+ | Frames+ |
|---|---|---:|---:|---:|---:|---:|
| B50 | Control (A1 1-pass) − pvs_shipped | +1.310 | [+1.074, +1.589] | win | 4/4 | 387/391 |
| B50 | Variant (A1 4-flip) − pvs_shipped | +1.371 | [+1.131, +1.648] | win | 4/4 | 389/391 |
| B25 | Control (A1 1-pass) − pvs_shipped | +0.404 | [+0.085, +0.711] | win | 3/4 | 310/391 |
| B25 | Variant (A1 4-flip) − pvs_shipped | +0.411 | [+0.094, +0.716] | win | 3/4 | 311/391 |

## 4. Secondary Stale-Prior Sequences (`development`, 3 sequences / 153 frames, not in keep bar)

| Budget | Ctrl PSNR mean3 | Var 4-flip PSNR mean3 | ΔPSNR [95% 3-seq CI] | Seqs+ | Frames+ | Δfull_PSNR [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| B50 | 38.835 | 38.882 | +0.048 [-0.031, +0.102] (tie) | 2/3 | 102/153 | +0.048 [-0.031, +0.102] |
| B25 | 34.079 | 34.071 | -0.007 [-0.022, +0.001] (tie) | 1/3 | 90/153 | -0.007 [-0.022, +0.001] |

| Budget | Stale Sequence (frames, OOF fold) | Ctrl PSNR | Var 4-flip PSNR | ΔPSNR | Ctrl full_PSNR | Var 4-flip full_PSNR | Δfull_PSNR |
|---|---|---:|---:|---:|---:|---:|---:|
| B50 | `seq_gwy_0xx_1` (n=80, f2) | 40.697 | 40.666 | -0.031 | 43.299 | 43.268 | -0.031 |
| B50 | `seq_gwy_0xx_2` (n=46, f0) | 34.938 | 35.040 | +0.102 | 37.534 | 37.636 | +0.102 |
| B50 | `seq_gwy_xx_256` (n=27, f1) | 40.869 | 40.941 | +0.072 | 43.506 | 43.578 | +0.072 |
| B25 | `seq_gwy_0xx_1` (n=80, f2) | 35.681 | 35.679 | -0.001 | 36.713 | 36.711 | -0.001 |
| B25 | `seq_gwy_0xx_2` (n=46, f0) | 30.888 | 30.889 | +0.001 | 31.919 | 31.920 | +0.001 |
| B25 | `seq_gwy_xx_256` (n=27, f1) | 35.667 | 35.645 | -0.022 | 36.724 | 36.702 | -0.022 |

## 5. Raw Artifacts & Replay

- Pre-registration: `PREREG_NEXT.md`
- Runner: `run_routed_next.py`
- Raw per-frame CSVs: `results/routed_next_primary_per_frame.csv.gz` (1,564 rows), `results/routed_next_stale_per_frame.csv.gz` (612 rows)
- Verbatim `evaluate.py` stdout: `results/routed_next_evaluate_stdout.txt`
- Bootstrap JSON: `results/routed_next_bootstrap.json`
- Run metadata & forced-failure logs: `results/routed_next_run_meta.json`, `results/routed_next_forced_failure.json`
- Replay command: `env -i PATH=/usr/bin:/bin /usr/bin/python3 -O spikes/1.2-epfl-inpainting/side_102_pvs_vs_ayar/routed_next/replay_routed_next.py`
