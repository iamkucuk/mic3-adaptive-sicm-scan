# RESULTS_ROUTED_A1 — Track 1.2 Routed Headline with Flip-Trained Author-Network Weights (A1)

> Branch: `side-102-routed-a1` (branched from `pvs-hw-102-routed` @ `abbe4c6`). Candidate branch `pvs-hw-102-routed` is untouched.
> Evidence level of every number in this report: **`development`** (the 4 primary timestamped sequences and 3 secondary stale-prior sequences were previously scored). Held-out / blind looks: **none** (0 blind server looks; recorded as Look #6 in `BLIND_LOOKS.md` §7).

## 1. Pre-Registered Verdict (`PREREG_ROUTED_A1.md` §5, `development`)

- **Decision against pre-registered keep bar:** **`KEEP`**
  - Keep bar requires `variant - control` (`pvs_rows__ayar_paper_a1_routed_bih` minus `pvs_rows__ayar_paper_routed_bih`) on primary 4-sequence missing-pixel `PSNR` (equal-sequence 95% bootstrap CI, `n_boot=10,000`, `seed=20261217`) to satisfy `lo_eq(B50) > 0` **and** no loss at `B25` (`hi_eq(B25) >= 0`).
  - **`B50` (50% budget, `T=100.0`, `dy_max=4`):** `ΔPSNR = +0.101 dB`, 95% 4-seq CI `[+0.041, +0.160]` (`win` → **PASS**; `4/4` seqs positive, `275/391` frames improved; frame-pooled cluster CI `+0.127 [+0.024, +0.157]`). Secondary `Δfull_PSNR = +0.101 dB`, 95% CI `[+0.041, +0.160]` (`win`).
  - **`B25` (25% budget, `T=50.0`, `dy_max=8`):** `ΔPSNR = +0.011 dB`, 95% 4-seq CI `[+0.005, +0.015]` (`win` → **PASS (no loss)**; `4/4` seqs positive, `226/391` frames improved; frame-pooled cluster CI `+0.013 [+0.007, +0.015]`). Secondary `Δfull_PSNR = +0.011 dB`, 95% CI `[+0.005, +0.015]` (`win`).
  - Small-cluster disclosure: `N_seq = 4` implies `4^4 = 256` ordered draws; per-sequence means and frame win counts are given in §3.

## 2. Integrity & Control Reproduction Gates

- **Control reproduction (primary, 782 frames vs committed `results/routed_primary_per_frame.csv.gz`):** `max |ΔPSNR| = 0.000e+00 dB`, `max |Δfull_PSNR| = 0.000e+00 dB`, `max |ΔSSIM| = 0.000e+00`, `max |Δmissing_fraction| = 0.000e+00` (**PASS**, tol `1e-5`).
- **Control reproduction (stale, 306 frames vs committed `results/routed_stale_per_frame.csv.gz`):** `max |ΔPSNR| = 0.000e+00 dB`, `max |Δfull_PSNR| = 0.000e+00 dB`, `max |ΔSSIM| = 0.000e+00`, `max |Δmissing_fraction| = 0.000e+00` (**PASS**, tol `1e-5`).
- **Coverage integrity (`abs(missing_fraction - mask_coverage) <= 1e-4`):** `2176/2176` rows passed (`max_abs_cov_diff = 5.000e-07`).
- **Forced-failure checks (`results_routed_a1/routed_a1_forced_failure.json`):** 4/4 `ValueError` checks passed on control (A0) and 4/4 passed on variant (A1).
- **Verbatim `evaluate.py` stdout (`results_routed_a1/routed_a1_evaluate_stdout.txt`):** `8/8` sections matched raw CSV pooled means.
- **Hardware & threads:** remote GPU host (NVIDIA GeForce RTX 3090), `workers = 6` (`<= 6` CPU thread cap), peak GPU `309.4 MB`, runtime `135.93 s`.

## 3. Primary 4-Sequence Results (`development`, 391 frames per budget)

| Budget | Arm (`development`, identical PVS masks) | PSNR mean4 | PSNR pool391 | full_PSNR mean4 | full_PSNR pool391 | SSIM mean4 | No-sup px | Fill med ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| B50 | Control (A0, no aug) (`pvs_rows__ayar_paper_routed_bih`) | 44.452 | 43.798 | 47.068 | 46.397 | 0.9907 | 0 | 5.3 |
| B50 | Variant (A1, flips) (`pvs_rows__ayar_paper_a1_routed_bih`) | 44.553 | 43.925 | 47.168 | 46.524 | 0.9909 | 0 | 5.5 |
| B25 | Control (A0, no aug) (`pvs_rows__ayar_paper_routed_bih`) | 39.833 | 39.153 | 40.871 | 40.185 | 0.9700 | 0 | 241.8 |
| B25 | Variant (A1, flips) (`pvs_rows__ayar_paper_a1_routed_bih`) | 39.844 | 39.166 | 40.882 | 40.198 | 0.9701 | 0 | 242.8 |

### 3.1 Paired Bootstrap: Variant (A1) − Control (A0)

| Budget | Metric | Δ mean4 | 95% 4-seq CI | Verdict | Δ pool391 [95% CI] | Seqs+ | Frames+ |
|---|---|---:|---:|---:|---:|---:|---:|
| B50 | PSNR (missing, primary) | +0.101 | [+0.041, +0.160] | win | +0.127 [+0.024, +0.157] | 4/4 | 275/391 |
| B50 | full_PSNR (whole, secondary) | +0.101 | [+0.041, +0.160] | win | +0.127 [+0.024, +0.157] | 4/4 | 275/391 |
| B50 | SSIM (missing) | +0.0002 | [+0.0001, +0.0004] | win | +0.0003 [+0.0001, +0.0004] | 4/4 | 304/391 |
| B25 | PSNR (missing, primary) | +0.011 | [+0.005, +0.015] | win | +0.013 [+0.007, +0.015] | 4/4 | 226/391 |
| B25 | full_PSNR (whole, secondary) | +0.011 | [+0.005, +0.015] | win | +0.013 [+0.007, +0.015] | 4/4 | 225/391 |
| B25 | SSIM (missing) | +0.0000 | [+0.0000, +0.0001] | win | +0.0001 [+0.0000, +0.0001] | 4/4 | 260/391 |

### 3.2 Per-Sequence Breakdown (Primary 4 Sequences)

| Budget | Sequence (frames, OOF fold) | Ctrl PSNR | Var A1 PSNR | ΔPSNR | Ctrl full_PSNR | Var A1 full_PSNR | Δfull_PSNR |
|---|---|---:|---:|---:|---:|---:|---:|
| B50 | `seq_2020_06_04` (n=43, f0) | 43.932 | 44.103 | +0.171 | 46.555 | 46.726 | +0.171 |
| B50 | `seq_2020_06_05` (n=21, f0) | 40.582 | 40.660 | +0.078 | 43.247 | 43.326 | +0.078 |
| B50 | `seq_2020_06_09_11` (n=270, f1) | 42.563 | 42.713 | +0.150 | 45.157 | 45.307 | +0.150 |
| B50 | `seq_2020_06_16_17` (n=57, f2) | 50.731 | 50.735 | +0.004 | 53.311 | 53.315 | +0.004 |
| B25 | `seq_2020_06_04` (n=43, f0) | 38.304 | 38.320 | +0.016 | 39.345 | 39.361 | +0.016 |
| B25 | `seq_2020_06_05` (n=21, f0) | 36.312 | 36.314 | +0.001 | 37.365 | 37.367 | +0.002 |
| B25 | `seq_2020_06_09_11` (n=270, f1) | 37.888 | 37.903 | +0.015 | 38.918 | 38.933 | +0.015 |
| B25 | `seq_2020_06_16_17` (n=57, f2) | 46.828 | 46.838 | +0.010 | 47.857 | 47.867 | +0.010 |

### 3.3 Context vs `pvs_shipped` (from committed `results/primary_per_frame.csv.gz`)

| Budget | Comparison (missing-pixel PSNR) | Δ mean4 | 95% 4-seq CI | Verdict | Seqs+ | Frames+ |
|---|---|---:|---:|---:|---:|---:|
| B50 | Control (A0) − pvs_shipped | +1.210 | [+1.037, +1.438] | win | 4/4 | 387/391 |
| B50 | Variant (A1) − pvs_shipped | +1.310 | [+1.074, +1.589] | win | 4/4 | 387/391 |
| B25 | Control (A0) − pvs_shipped | +0.394 | [+0.074, +0.703] | win | 3/4 | 306/391 |
| B25 | Variant (A1) − pvs_shipped | +0.404 | [+0.085, +0.711] | win | 3/4 | 310/391 |

## 4. Secondary Stale-Prior Sequences (`development`, 3 sequences / 153 frames, not in keep bar)

| Budget | Ctrl PSNR mean3 | Var A1 PSNR mean3 | ΔPSNR [95% 3-seq CI] | Seqs+ | Frames+ | Δfull_PSNR [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| B50 | 38.676 | 38.835 | +0.159 [-0.004, +0.245] (tie) | 2/3 | 120/153 | +0.159 [-0.004, +0.245] |
| B25 | 34.087 | 34.079 | -0.008 [-0.034, +0.007] (tie) | 2/3 | 89/153 | -0.008 [-0.034, +0.007] |

| Budget | Stale Sequence (frames, OOF fold) | Ctrl PSNR | Var A1 PSNR | ΔPSNR | Ctrl full_PSNR | Var A1 full_PSNR | Δfull_PSNR |
|---|---|---:|---:|---:|---:|---:|---:|
| B50 | `seq_gwy_0xx_1` (n=80, f2) | 40.452 | 40.697 | +0.245 | 43.054 | 43.299 | +0.245 |
| B50 | `seq_gwy_0xx_2` (n=46, f0) | 34.942 | 34.938 | -0.004 | 37.538 | 37.534 | -0.004 |
| B50 | `seq_gwy_xx_256` (n=27, f1) | 40.634 | 40.869 | +0.235 | 43.271 | 43.506 | +0.235 |
| B25 | `seq_gwy_0xx_1` (n=80, f2) | 35.674 | 35.681 | +0.007 | 36.706 | 36.713 | +0.007 |
| B25 | `seq_gwy_0xx_2` (n=46, f0) | 30.885 | 30.888 | +0.003 | 31.916 | 31.919 | +0.003 |
| B25 | `seq_gwy_xx_256` (n=27, f1) | 35.702 | 35.667 | -0.034 | 36.759 | 36.724 | -0.034 |

## 5. Raw Artifacts & Replay

- Pre-registration: `PREREG_ROUTED_A1.md`
- Runner: `run_routed_a1.py`
- Raw per-frame CSVs: `results_routed_a1/routed_a1_primary_per_frame.csv.gz` (1,564 rows), `results_routed_a1/routed_a1_stale_per_frame.csv.gz` (612 rows)
- Verbatim `evaluate.py` stdout: `results_routed_a1/routed_a1_evaluate_stdout.txt`
- Bootstrap JSON: `results_routed_a1/routed_a1_bootstrap.json`
- Run metadata & forced-failure logs: `results_routed_a1/routed_a1_run_meta.json`, `results_routed_a1/routed_a1_forced_failure.json`
- Replay command: `env -i PATH=/usr/bin:/bin /usr/bin/python3 -O spikes/1.2-epfl-inpainting/side_102_pvs_vs_ayar/replay_routed_a1.py`
