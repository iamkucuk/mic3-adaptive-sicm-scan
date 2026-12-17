# Challenge 1.2 Hardware-Faithful Rebuild — Routed PVS + Author-Network Filler & Equal-Footing Results

> Submitted version, branch `promote-102-final` (routed PVS with 4-flip-averaged 2/3 A1 + 1/3 A0 author-network ensemble and damped observed-row bias correction on `L <= 3`, pre-registered in `PREREG_NEXT.md` and `PREREG_NEXT6.md` on top of `PREREG_ROUTED_A1.md` @ `1f2d052`, no-flip routed control `025362f`, and factorial pre-registrations `5a7a128` / `f5f21a3`).

> **AUTO-GENERATED FROM RAW PER-FRAME / PER-CASE `.csv.gz` LOGS** by `generate_results_md.py` (0 hand-transcribed numbers). Every Tier A, routed/factorial line-skipping, and K=3 metric is scored via unmodified `starter_kit/evaluate.py --manifest` (commit `1f534a2`, SHA-256 pinned). The **organizer missing-pixel PSNR** (`PSNR`, both all-missing and without Row 0 `nr0`) is always reported first as the headline; **whole-image PSNR** (`full_PSNR`, Ayar et al. 2025 Eq. 4) is reported second for every method per challenge-host advice to verify measured pixels are not degraded. Every method copies measured pixels back unchanged (`max |recon[~mask] - gt[~mask]| = 0.0` counts: `pvs.py:1368`, `run_k3_10recipes.py:143,150,155,263,310`, `eval_ayar_faithful.py:199,338`, `run_routed_pvs_ayar.py:137-166`, `run_routed_a1.py`), so `full_PSNR = PSNR - 10*log10(missing_fraction)` exactly up to `.6g` formatting precision. All reported numbers are **`development`** (4 timestamped sequences, earlier looks per `BLIND_LOOKS.md`; 0 blind server looks; 4-sequence bootstrap disclosed: `N_seq = 4` draws from `4^4 = 256` ordered draws, 35 distinct multisets).

> **Units, Retrospective Scope, Closed-Loop X Scanner & Modality Disclaimer:** Zenodo `24306933` contains 590 real live-cell SICM scans exported as per-frame min-max stretched `uint16` (`0..65535`) or `uint8` (`0..255`) images with **no calibrated nm/µm Z-scale metadata**. All masks are applied retrospectively to completed scans (no closed-loop scan was executed on a real X/Y piezo scanner; the host paper Ayar et al. 2025, PMC12716206 Results 2.3 Fig. 3f, reports **28.86 dB whole-image PSNR** [MSE `0.0013`, SSIM `0.8619`] between two consecutive full scans of a fixed sample, so reported PSNR measures agreement with one acquisition). In prior-feedback simulation, closed-loop `pvs_closedloop__ayar_paper` ties open-loop `pvs_rows__ayar_paper` at 50% (`44.444` vs `44.452 dB`, `-0.008 [-0.041, +0.024]`), while the 25% routed arm was evaluated open-loop on shipped PVS masks (closed-loop B25 routed not run). The author-network checkpoints (`ayar2025_pcnn_paper` row a, `ayar2025_pcnn_paper_flips` A1, `ayar2025_pcnn_10recipe` row b) were **trained by our team** as a scratch re-implementation of Ayar et al. (2025) Fig. S2b (not the paper's own weights or numbers). Hopping PVS and Mode 2 require per-pixel positioning (jumps up to 8 px), whereas the host SICM instrument skips whole lines; the line-scan benchmark uses a **line-skipping cost model (continuous-raster fast-X / skipped-slow-Y AFM or line-skipped SICM)** rather than claiming AFM hardware data. Zenodo `24306933` includes **0 real STEM images**; all real-data claims apply strictly to live-cell SICM topography (real STEM remains out of scope).

**Executive Summary — Candidate Headline (`pvs_rows__ayar_paper_a1a0w_flip4_obsres_routed_bih`, `development`, 4 timestamped sequences, 391 frames, earlier looks; 4-sequence bootstrap disclosed):** Pairing PVS row choice with the pre-registered domain-routed filler (`PREREG_NEXT.md`, `PREREG_NEXT6.md` on top of `PREREG_ROUTED_A1.md`, `1f2d052`: a 4-flip-averaged 2/3 A1 + 1/3 A0 ensemble of our team-trained Ayar 2025 Partial-CNN with damped observed-row bias correction for missing-row runs `L <= 3` [Ayar et al. 2025 SI Table S2 threshold, zero tuning on these 4 sequences], starter `biharmonic_2d` for `L >= 4`; the Ayar et al. (2025) Partial-CNN component uses flip-trained weights (the same flips as `pconv_k3` and `drunet_ft`), which I chose after comparing both versions on these same 4 development sequences under a pre-registered bar; the no-flip version is shown beside it. Both subsequent additions — 4-flip averaging and the ensemble + observed-row bias correction — were also chosen on these same 4 development sequences, sequence-grouped K=3 folds.) reaches: **50% line-skipping hardware time (`B50`, `T=100.0`):** **44.643 dB missing-pixel PSNR** (pooled 391-frame stdout `44.032 dB`) / **47.259 dB whole-image PSNR** (pooled `46.631 dB`), gaining **+0.191 dB** `[+0.129, +0.249]` over the previous no-flip routed headline (`pvs_rows__ayar_paper_routed_bih` `44.452 / 47.068`, `4/4` seqs, `353/391` frames), **+1.401 dB** `[+1.172, +1.657]` over previous PVS (`pvs_shipped`, `4/4` seqs, `390/391` frames), **+2.053 dB** `[+1.714, +2.530]` over `uniform__ayar_paper` (`4/4` seqs), **+1.336 dB** `[+1.132, +1.504]` over `pvs_rows__biharmonic` (`4/4` seqs), and **+3.954 dB** over `uniform__bridge` (`4/4` seqs); **25% line-skipping hardware time (`B25`, `T=50.0`):** **39.854 dB missing-pixel PSNR** (pooled `39.178 dB`) / **40.892 dB whole-image PSNR** (pooled `40.210 dB`), gaining **+0.021 dB** `[+0.010, +0.027]` over no-flip routed (`39.833 / 40.871`, `4/4` seqs, `298/391` frames) and **+0.415 dB** with 95% 4-sequence bootstrap CI **`[+0.095, +0.718]`** (`3/4` seqs, `311/391` frames) over `pvs_shipped` **while the frame-pooled cluster-bootstrap CI spans 0 (`+0.121 dB`, `[-0.043, +0.764]`)** due to 270-frame `seq_2020_06_09_11` (`-0.067 dB`), gaining **+0.239 dB** `[+0.169, +0.302]` over `pvs_rows__biharmonic` (`4/4` seqs), **tying** the strongest equal-time uniform arm `uniform__ayar_10recipe` (**+0.444 dB** `[-0.639, +1.528]` missing / **+0.431 dB** `[-0.644, +1.506]` whole-image, `2/4` seqs; `uniform__ayar_paper` runs unrouted at B25 on 4-row gaps and is not an equal-wrapper contrast), and **losing** to organizer `undersampled_4x` + host network (`org_default__ayar_paper`, `56.37` line-times = `+12.7%` over `T=50.0` under assumed stride costs) by **-1.586 dB** `[-1.893, -1.027]` missing / **-1.798 dB** `[-2.103, -1.241]` whole-image (`0/4` seqs). On the 3 development untimestamped stale-prior sequences (153 frames, not used for tuning; scored 8 times per `BLIND_LOOKS.md`), the current routed headline leads `3/3` sequences over `pvs_shipped` at both `B50` (`38.941 dB`; no-flip `38.676 dB`) and `B25` (`34.059 dB`; no-flip `34.087 dB`; trails the 4-flip control by `-0.063 dB` on `seq_gwy_xx_256`), and wins `3/3` over `uniform__ayar_paper` at `B50` (wins `seq_gwy_0xx_2` `35.158` vs `35.036`, `+0.123 dB`; earlier no-flip routed A0 led `2/3` and lost `seq_gwy_0xx_2` at `34.942`, `-0.094 dB`). **Honest limits preserved:** on **Hopping SICM**, `slads_erd` (SLADS-style heuristic ERD) beats PVS across `4/4` sequences (`-4.374 dB` at 50%, `-1.317 dB` at 25%), and PVS misses the overall coverage bar at Hopping 25% (`0.886 < 0.89`, steep `0.862 >= 0.85`).

> **Side-branch scorings:** besides the 8 looks on this branch, 6 side branches (all dropped, verdict `DROP`) also scored these 4 + 3 development sequences; they are listed in `BLIND_LOOKS.md` §7.

![Challenge 1.2 Hardware-Faithful Rebuild Summary](pvs_hw_summary.png)

## 0. Candidate Headline: Routed PVS + Author-Network Filler & Equal-Footing Line-Skipping Comparison

Sources: `side_102_pvs_vs_ayar/routed_next6/results/routed_next6_primary_per_frame.csv.gz` (`1,564` rows, `PREREG_NEXT6.md`, current promoted headline `pvs_rows__ayar_paper_a1a0w_flip4_obsres_routed_bih`), `side_102_pvs_vs_ayar/routed_next/results/routed_next_primary_per_frame.csv.gz` (`1,564` rows, `PREREG_NEXT.md`, 4-flip control), `side_102_pvs_vs_ayar/results_routed_a1/routed_a1_primary_per_frame.csv.gz` (`1,564` rows, commit `372c961`, pre-registered in `PREREG_ROUTED_A1.md` @ `1f2d052`, prior `final-102` single-pass A1 arm), `side_102_pvs_vs_ayar/results/routed_primary_per_frame.csv.gz` (`782` rows, commit `025362f`, pre-registered in `PREREG_ROUTED.md` @ `f5f21a3`, reproduced bit-for-bit `max|dPSNR| = 0.000e+00`), and `side_102_pvs_vs_ayar/results/primary_per_frame.csv.gz` (`8,602` rows, commit `30d4f26`, pre-registered in `PREREG.md` @ `5a7a128`), anchored bit-for-bit to `pvs_hw/results/loso_per_frame.csv.gz` (`max|dPSNR| = 0.00e+00`). For the candidate headline `pvs_rows__ayar_paper_a1a0w_flip4_obsres_routed_bih`, the Ayar et al. (2025) Partial-CNN component uses flip-trained weights (the same flips as `pconv_k3` and `drunet_ft`), which I chose after comparing both versions on these same 4 development sequences under a pre-registered bar; the no-flip version is shown beside it. Both subsequent additions — 4-flip test-time averaging and the 2/3 A1 + 1/3 A0 weighted ensemble with damped observed-row bias correction — were also selected on these same 4 development sequences (sequence-grouped K=3 folds) under pre-registered keep bars (`PREREG_NEXT.md`, `PREREG_NEXT6.md`). All arms share the identical 4 timestamped sequences (`391` frames, **`development`**, earlier looks per `BLIND_LOOKS.md`, 0 blind server looks), equal simulated line-skipping hardware time (assumed `TimeModel(k_y=0.01, k_s=0.05)` line-time stride costs, `T = 100.0` at 50%, `T = 50.0` at 25%, `0` overshoots), unmodified `starter_kit/evaluate.py --manifest`, and exact measured-pixel pasting (`Meas. max |Δ| = 0.0`). **4-sequence bootstrap disclosure:** `N_seq = 4` (`43, 21, 270, 57` frames) samples from `4^4 = 256` ordered draws (`35` distinct multisets; `10,000` resamples, seed `20261217`); both equal-sequence and frame-pooled cluster-bootstrap 95% CIs are reported.

### 0.1 Equal-Footing Line-Skipping Comparison (`B50` & `B25`, Missing-Pixel First, Whole-Image Second)

| Budget | Arm (`development`, 4 seqs / 391 frames) | Missing PSNR mean4 (dB) | Pooled 391 PSNR (dB) | Whole-img PSNR mean4 (dB) | SSIM mean4 | Δ vs `pvs_shipped` [95% 4-seq CI] (Seqs) | Frame-Pooled Δ [95% CI] | Fill med ms | Meas. max |Δ| |
|---|---|---:|---:|---:|---:|---|---|---:|---:|
| **Line-skip 50%** (`T=100.0`) | **`pvs_rows__ayar_paper_a1a0w_flip4_obsres_routed_bih` (headline: PVS rows + routed 4-flip 2/3 A1 + 1/3 A0 ensemble with damped observed-row bias correction [L<=3] / biharmonic [L>=4])** | **44.643** | **44.032** | **47.259** | **0.9912** | **+1.401 `[+1.172, +1.657]` (4/4)** | +1.402 `[+1.156, +1.624]` | 57.0 | 0.0 |
|  | `pvs_rows__ayar_paper_routed_bih` (previous headline: PVS rows + routed no-flip A0 [L<=3] / biharmonic [L>=4]) | 44.452 | 43.798 | 47.068 | 0.9907 | +1.210 `[+1.037, +1.438]` (4/4) | +1.168 `[+1.040, +1.412]` | 22.1 | 0.0 |
|  | `pvs_shipped` (previous PVS fill, audit-selected bridge) | 43.242 | 42.630 | 45.858 | 0.9884 | baseline (`0.000`) | baseline (`0.000`) | 42.6 | 0.0 |
|  | `pvs_rows__biharmonic` (PVS rows + starter biharmonic) | 43.307 | 42.645 | 45.923 | 0.9887 | +0.065 `[-0.003, +0.154]` (3/4) | +0.015 `[-0.021, +0.155]` | 98.4 | 0.0 |
|  | `pvs_rows__ayar_paper` (PVS rows + scratch-trained Ayar et al. 2025 row a, no flips, unrouted) | 44.452 | 43.798 | 47.068 | 0.9907 | +1.210 `[+1.037, +1.438]` (4/4) | +1.168 `[+1.040, +1.412]` | 5.4 | 0.0 |
|  | `pvs_rows__ayar_10recipe` (PVS rows + scratch-trained Ayar et al. 2025 row b, no flips) | 43.883 | 43.107 | 46.499 | 0.9898 | +0.641 `[+0.207, +1.074]` (3/4) | +0.477 `[+0.227, +1.115]` | 5.4 | 0.0 |
|  | `pvs_closedloop__ayar_paper` (closed-loop PVS prior + scratch-trained Ayar et al. 2025 row a) | 44.444 | 43.806 | 47.061 | 0.9907 | +1.202 `[+1.024, +1.451]` (4/4) | +1.176 `[+1.011, +1.414]` | 5.7 | 0.0 |
|  | `uniform__ayar_paper` (equal-time uniform + scratch-trained Ayar et al. 2025 row a) | 42.590 | 42.196 | 45.306 | 0.9912 | -0.652 `[-0.965, -0.340]` (0/4) | -0.434 `[-0.957, -0.254]` | 5.4 | 0.0 |
|  | `uniform__ayar_10recipe` (equal-time uniform + scratch-trained Ayar et al. 2025 row b) | 42.025 | 41.265 | 44.741 | 0.9902 | -1.218 `[-1.454, -0.819]` (0/4) | -1.364 `[-1.431, -0.974]` | 5.4 | 0.0 |
|  | `uniform__biharmonic` (equal-time uniform + starter biharmonic) | 40.895 | 40.191 | 43.611 | 0.9893 | -2.348 `[-2.786, -1.824]` (0/4) | -2.439 `[-2.772, -2.187]` | 226.6 | 0.0 |
|  | `uniform__bridge` (equal-time uniform + PVS spatial bridge) | 40.690 | 40.045 | 43.406 | 0.9889 | -2.553 `[-3.060, -1.997]` (0/4) | -2.584 `[-3.087, -2.349]` | 15.1 | 0.0 |
| **Line-skip 25%** (`T=50.0`) | **`pvs_rows__ayar_paper_a1a0w_flip4_obsres_routed_bih` (headline: PVS rows + routed 4-flip 2/3 A1 + 1/3 A0 ensemble with damped observed-row bias correction [L<=3] / biharmonic [L>=4])** | **39.854** | **39.178** | **40.892** | **0.9701** | **+0.415 `[+0.095, +0.718]` (3/4)** | +0.121 `[-0.043, +0.764]` | 324.4 | 0.0 |
|  | `pvs_rows__ayar_paper_routed_bih` (previous headline: PVS rows + routed no-flip A0 [L<=3] / biharmonic [L>=4]) | 39.833 | 39.153 | 40.871 | 0.9700 | +0.394 `[+0.074, +0.703]` (3/4) | +0.096 `[-0.070, +0.746]` | 416.2 | 0.0 |
|  | `pvs_shipped` (previous PVS fill, audit-selected bridge) | 39.440 | 39.057 | 40.477 | 0.9700 | baseline (`0.000`) | baseline (`0.000`) | 37.1 | 0.0 |
|  | `pvs_rows__biharmonic` (PVS rows + starter biharmonic) | 39.615 | 38.906 | 40.653 | 0.9695 | +0.176 `[-0.187, +0.453]` (3/4) | -0.151 `[-0.333, +0.486]` | 264.6 | 0.0 |
|  | `pvs_rows__ayar_paper` (PVS rows + scratch-trained Ayar et al. 2025 row a, no flips, unrouted) | 22.953 | 21.268 | 23.991 | 0.6432 | -16.487 `[-19.860, -12.736]` (0/4) | -17.789 `[-19.745, -12.360]` | 5.3 | 0.0 |
|  | `pvs_rows__ayar_10recipe` (PVS rows + scratch-trained Ayar et al. 2025 row b, no flips) | 39.484 | 38.440 | 40.522 | 0.9693 | +0.045 `[-0.995, +1.084]` (2/4) | -0.617 `[-0.954, +1.109]` | 5.2 | 0.0 |
|  | `pvs_closedloop__ayar_paper` (closed-loop PVS prior + scratch-trained Ayar et al. 2025 row a) | 24.472 | 22.655 | 25.490 | 0.6743 | -14.968 `[-18.204, -11.731]` (0/4) | -16.402 `[-17.935, -11.188]` | 5.7 | 0.0 |
|  | `uniform__ayar_paper` (equal-time uniform + scratch-trained Ayar et al. 2025 row a) | 29.261 | 27.336 | 30.312 | 0.8503 | -10.179 `[-12.881, -7.477]` (0/4) | -11.721 `[-12.766, -6.955]` | 5.3 | 0.0 |
|  | `uniform__ayar_10recipe` (equal-time uniform + scratch-trained Ayar et al. 2025 row b) | 39.410 | 38.264 | 40.461 | 0.9745 | -0.029 `[-1.416, +1.357]` (2/4) | -0.793 `[-1.347, +1.370]` | 5.3 | 0.0 |
|  | `uniform__biharmonic` (equal-time uniform + starter biharmonic) | 38.715 | 37.699 | 39.767 | 0.9754 | -0.724 `[-1.816, +0.368]` (2/4) | -1.358 `[-1.739, +0.308]` | 521.9 | 0.0 |
|  | `uniform__bridge` (equal-time uniform + PVS spatial bridge) | 38.057 | 37.246 | 39.109 | 0.9739 | -1.382 `[-2.532, -0.232]` (0/4) | -1.811 `[-2.639, -0.309]` | 12.9 | 0.0 |

### 0.2 Key Paired Comparisons for the Routed Headline (`pvs_rows__ayar_paper_a1a0w_flip4_obsres_routed_bih`, 4-Seq & Frame-Pooled CIs)

| Budget | Comparison (`development`) | Δ Missing PSNR mean4 [95% 4-seq CI] | Verdict | Seqs>0 | Frames>0 | Frame-Pooled Δ [95% CI] | Δ Whole-img PSNR [95% 4-seq CI] |
|---|---|---:|---|---:|---:|---:|---:|
| `B50` | vs `pvs_rows__ayar_paper_routed_bih` | +0.191 `[+0.129, +0.249]` | **win** | 4/4 | 353/391 | +0.234 `[+0.116, +0.266]` | +0.191 `[+0.129, +0.249]` |
| `B50` | vs `pvs_shipped` | +1.401 `[+1.172, +1.657]` | **win** | 4/4 | 390/391 | +1.402 `[+1.156, +1.624]` | +1.401 `[+1.172, +1.657]` |
| `B50` | vs `uniform__ayar_paper` | +2.053 `[+1.714, +2.530]` | **win** | 4/4 | 365/391 | +1.836 `[+1.663, +2.543]` | +1.953 `[+1.616, +2.447]` |
| `B50` | vs `uniform__ayar_10recipe` | +2.619 `[+2.172, +3.051]` | **win** | 4/4 | 376/391 | +2.766 `[+2.314, +3.006]` | +2.518 `[+2.103, +2.947]` |
| `B50` | vs `pvs_rows__biharmonic` | +1.336 `[+1.132, +1.504]` | **win** | 4/4 | 388/391 | +1.387 `[+1.104, +1.483]` | +1.336 `[+1.132, +1.504]` |
| `B50` | vs `uniform__biharmonic` | +3.749 `[+3.208, +4.129]` | **win** | 4/4 | 385/391 | +3.841 `[+3.466, +4.104]` | +3.648 `[+3.135, +4.029]` |
| `B50` | vs `uniform__bridge` | +3.954 `[+3.402, +4.411]` | **win** | 4/4 | 386/391 | +3.986 `[+3.684, +4.401]` | +3.853 `[+3.330, +4.296]` |
| `B50` | vs `pvs_rows__ayar_paper` | +0.191 `[+0.129, +0.249]` | **win** | 4/4 | 353/391 | +0.234 `[+0.116, +0.266]` | +0.191 `[+0.129, +0.249]` |
| `B50` | vs `pvs_rows__ayar_10recipe` | +0.760 `[+0.475, +1.045]` | **win** | 4/4 | 388/391 | +0.925 `[+0.509, +1.026]` | +0.760 `[+0.475, +1.045]` |
| `B50` | vs `org_default__ayar_paper` (over-budget +5.9%) | +5.143 `[+3.790, +6.569]` | **win** | 4/4 | 386/391 | +5.615 `[+3.943, +6.722]` | +4.748 `[+3.424, +6.150]` |
| `B25` | vs `pvs_rows__ayar_paper_routed_bih` | +0.021 `[+0.010, +0.027]` | **win** | 4/4 | 298/391 | +0.026 `[+0.016, +0.027]` | +0.021 `[+0.010, +0.027]` |
| `B25` | vs `pvs_shipped` | +0.415 `[+0.095, +0.718]` | **win** | 3/4 | 311/391 | +0.121 `[-0.043, +0.764]` | +0.415 `[+0.095, +0.718]` |
| `B25` | vs `uniform__ayar_10recipe` (strongest equal-time uniform) | +0.444 `[-0.639, +1.528]` | **tie** | 2/4 | 246/391 | +0.915 `[-0.606, +1.499]` | +0.431 `[-0.644, +1.506]` |
| `B25` | vs `pvs_rows__biharmonic` | +0.239 `[+0.169, +0.302]` | **win** | 4/4 | 372/391 | +0.272 `[+0.153, +0.302]` | +0.239 `[+0.169, +0.302]` |
| `B25` | vs `uniform__biharmonic` | +1.139 `[+0.349, +1.929]` | **win** | 4/4 | 288/391 | +1.479 `[+0.456, +1.979]` | +1.126 `[+0.345, +1.907]` |
| `B25` | vs `uniform__bridge` | +1.797 `[+0.896, +2.937]` | **win** | 4/4 | 319/391 | +1.932 `[+1.073, +3.043]` | +1.784 `[+0.892, +2.917]` |
| `B25` | vs `pvs_rows__ayar_paper` (unrouted ablation) | +16.901 `[+13.359, +20.224]` | **win** | 4/4 | 391/391 | +17.910 `[+13.124, +20.115]` | +16.901 `[+13.359, +20.224]` |
| `B25` | vs `pvs_rows__ayar_10recipe` | +0.370 `[-0.366, +1.107]` | **tie** | 2/4 | 282/391 | +0.738 `[-0.345, +1.053]` | +0.370 `[-0.366, +1.107]` |
| `B25` | vs `org_default__ayar_paper` (over-budget +12.7%) | -1.586 `[-1.893, -1.027]` | **loss** | 0/4 | 52/391 | -1.672 `[-1.902, -0.981]` | -1.798 `[-2.103, -1.241]` |

### 0.3 Per-Method Configuration Table (Budget, Row Choice, Filler, Training Data, Wall-Clock)

| Arm | Budget | Row Choice | Filler | Initialisation | Training Augmentation | Median Fill Wall-Clock (B50 / B25) | Source (`file:line`) |
|---|---|---|---|---|---|---|---|
| **`pvs_rows__ayar_paper_a1a0w_flip4_obsres_routed_bih`** | 50% / 25% HW time (`T=100 / 50`) | Exact `pvs_shipped` masks (`RasterPVS`, open-loop at B25) | Routed (`MAX_RUN=3`, SI Table S2): 4-flip-averaged 2/3 flip-trained `ayar2025_pcnn_paper_flips` + 1/3 no-flip `ayar2025_pcnn_paper` with damped observed-row bias correction (`sigma_x=8.0` px, `gamma=0.50`) (`L<=3`) + Stage-1 `biharmonic_2d` (`L>=4`) | From scratch (Glorot-uniform, seed 102) (A1 and A0 = row a init) + untrained biharmonic | A1: Random h/v flips (`p=0.5`, same as `pconv_k3` and `drunet_ft`); random `192x288` crop on `200x300` (full if ÷8); fresh 30–35% row mask (`<=3` consec) redrawn/step (`10449/12199/11937` steps); A0: No flips; random `192x288` crop on `200x300` (full if ÷8); fresh 30–35% row mask (`<=3` consec) redrawn/step (1,500 s/fold); no plateau 0/3 folds; ensemble weights and bias correction chosen on these 4 dev seqs (K=3 folds) | 57.0 / 324.4 ms (shared GPU; B25 = 278.8 CPU biharmonic + 46.1 GPU, stage medians) | `routed_next6/run_routed_next6.py:57-63,144-165`; `side_102_aug/aug_flips/logs/train_paper_fold_{0,1,2}.jsonl` (`cc7c5ac`); `model_ayar_faithful.py:56-60` |
| `pvs_rows__ayar_paper_routed_bih` | 50% / 25% HW time (`T=100 / 50`) | Exact `pvs_shipped` masks (`RasterPVS`, open-loop at B25) | Routed (`MAX_RUN=3`, SI Table S2): no-flip `ayar2025_pcnn_paper` (`L<=3`) + Stage-1 `biharmonic_2d` (`L>=4`) | From scratch (Glorot-uniform, seed 102) (row a) + untrained biharmonic | No flips; random `192x288` crop on `200x300` (full if ÷8); fresh 30–35% row mask (`<=3` consec) redrawn/step (1,500 s/fold, no plateau 0/3 folds); 0 tuning on these 4 seqs | 22.1 / 416.2 ms (shared GPU; B25 = 391.4 CPU + 25.8 GPU; rerun 5.3 / 241.8 ms) | `run_routed_pvs_ayar.py:57,95-166`; `model_ayar_faithful.py:56-60`; `train_ayar_faithful.py:21,57,70-92,172-178,475` |
| `pvs_shipped` | 50% / 25% HW time (`T=100 / 50`) | Adaptive `RasterPVS` (LOSO `kappa/tau`, ~5% audit lines) | Audit-selected spatial/temporal-fused bridge (audit withheld) | n/a (untrained) | n/a (untrained; LOSO `kappa, tau` on 3 other timestamped seqs) | 42.6 / 37.1 ms (1 CPU core; plan 5.6 ms) | `pvs_hw/pvs.py:274` |
| `pvs_rows__biharmonic` | 50% / 25% HW time (`T=100 / 50`) | Exact `pvs_shipped` masks (`rec.mask`) | `biharmonic_2d` (`skimage`, physical `[0,65535]` clip) | n/a (untrained) | n/a (untrained starter-kit baseline) | 98.4 / 264.6 ms (1 CPU core) | `side_102b/models_102b.py:107-116` |
| `pvs_rows__ayar_paper` | 50% / 25% HW time (`T=100 / 50`) | Exact `pvs_shipped` masks (`rec.mask`) | `ayar2025_pcnn_paper` (unrouted row a, fp32) | From scratch (Glorot-uniform, seed 102) | No flips; random `192x288` crop on `200x300` (full if ÷8); fresh 30–35% row mask (`<=3` consec) redrawn/step (1,500 s/fold) | 5.4 / 5.3 ms (GPU) | `model_ayar_faithful.py:56-60`; `train_ayar_faithful.py:21,57,70-92,172-178,475` |
| `pvs_rows__ayar_10recipe` | 50% / 25% HW time (`T=100 / 50`) | Exact `pvs_shipped` masks (`rec.mask`) | `ayar2025_pcnn_10recipe` (row b, fp32) | From scratch (Glorot-uniform, seed 102) | No flips; random `192x288` crop on `200x300` (full if ÷8); 10 fixed official-recipe masks/img (no redraw) (hard 300 s/fold stop) | 5.4 / 5.2 ms (GPU) | `model_ayar_faithful.py:56-60`; `train_ayar_faithful.py:21,57,123-132,186,194-200,475` |
| `pvs_closedloop__ayar_paper` | 50% / 25% HW time (`T=100 / 50`) | Closed-loop `RasterPVS` (`prior` = Ayar row a recon of `t-1`) | `ayar2025_pcnn_paper` (unrouted row a, fp32) | From scratch (Glorot-uniform, seed 102) | No flips; random `192x288` crop on `200x300` (full if ÷8); fresh 30–35% row mask (`<=3` consec) redrawn/step (+ LOSO `kappa, tau`) | 5.7 / 5.7 ms (GPU; plan 6.2 ms) | `model_ayar_faithful.py:56-60`; `train_ayar_faithful.py:21,57,70-92,172-178,475` |
| `uniform__ayar_paper` | 50% / 25% HW time (`T=100 / 50`) | Equal-time `RasterUniform` (93 / 43 lines; B25 has 31/42 gaps `L=4 > 3`) | `ayar2025_pcnn_paper` (row a, fp32, **unrouted** — no biharmonic wrapper at B25) | From scratch (Glorot-uniform, seed 102) | No flips; random `192x288` crop on `200x300` (full if ÷8); fresh 30–35% row mask (`<=3` consec) redrawn/step (1,500 s/fold) | 5.4 / 5.3 ms (GPU) | `model_ayar_faithful.py:56-60`; `train_ayar_faithful.py:21,57,70-92,172-178,475` |
| `uniform__ayar_10recipe` | 50% / 25% HW time (`T=100 / 50`) | Equal-time `RasterUniform` (93 / 43 lines) | `ayar2025_pcnn_10recipe` (row b, fp32) | From scratch (Glorot-uniform, seed 102) | No flips; random `192x288` crop on `200x300` (full if ÷8); 10 fixed official-recipe masks/img (no redraw) (hard 300 s/fold stop) | 5.4 / 5.3 ms (GPU) | `model_ayar_faithful.py:56-60`; `train_ayar_faithful.py:21,57,123-132,186,194-200,475` |
| `uniform__biharmonic` | 50% / 25% HW time (`T=100 / 50`) | Equal-time `RasterUniform` (93 / 43 lines) | `biharmonic_2d` (physical `[0,65535]` clip) | n/a (untrained) | n/a (untrained starter-kit baseline) | 226.6 / 521.9 ms (1 CPU core) | `side_102b/models_102b.py:107-116` |
| `uniform__bridge` | 50% / 25% HW time (`T=100 / 50`) | Equal-time `RasterUniform` (93 / 43 lines) | PVS spatial bridge | n/a (untrained) | n/a (untrained) | 15.1 / 12.9 ms (1 CPU core) | `pvs_hw/pvs.py:274` |

> **Routed-arm disclosures:** (1) **Headline selection:** for `pvs_rows__ayar_paper_a1a0w_flip4_obsres_routed_bih`, the Ayar et al. (2025) Partial-CNN component uses flip-trained weights (the same flips as `pconv_k3` and `drunet_ft`), which I chose after comparing both versions on these same 4 development sequences under a pre-registered bar; the no-flip version is shown beside it. Both subsequent additions — 4-flip test-time averaging (`PREREG_NEXT.md`) and the 2/3 A1 + 1/3 A0 weighted ensemble with damped observed-row bias correction (`PREREG_NEXT6.md`) — were also chosen on development data (sequence-grouped K=3 folds across these same 4 sequences; keep-bar margins at 25% are small: `+0.003 dB` whole-image over the 4-flip control, CI `[+0.002, +0.006]`). (2) **25% frame-pooled sensitivity:** at `B25`, `pvs_rows__ayar_paper_a1a0w_flip4_obsres_routed_bih` beats `pvs_shipped` on the equal-sequence mean (`+0.415 dB`, 95% 4-seq CI `[+0.095, +0.718]`, `3/4` seqs, `311/391` frames), **while the frame-pooled cluster-bootstrap CI spans 0 (`+0.121 dB`, `[-0.043, +0.764]`)** because 270-frame `seq_2020_06_09_11` (69% of frames) is `-0.067 dB` (previous no-flip routed: `+0.394 [+0.074, +0.703]`, pooled `+0.096 [-0.070, +0.746]`). (3) **Why unrouted row a collapses at B25:** row a was trained on `<= 3` consecutive masked rows (Ayar et al. 2025 SI Table S2); at equal-time B25, `RasterUniform` has 4-row gaps (`29.261 dB`) and `RasterPVS` (`dy_max=8`) has 4–7-row gaps (`22.953 dB`), which routing eliminates (`39.854 dB` current headline / `39.833 dB` no-flip A0). (4) **Author-network weights:** `ayar2025_pcnn_paper`, `ayar2025_pcnn_paper_flips`, and `ayar2025_pcnn_10recipe` were trained from scratch by our team (OOF K=3, 3.87M params; not the paper's own weights or numbers; row a and A1 reached no ±1% plateau on 0/3 folds). (5) **Closed-loop & X-scanner note:** at `B50`, closed-loop `pvs_closedloop__ayar_paper` ties open-loop `pvs_rows__ayar_paper` (`44.444` vs `44.452 dB`, `-0.008 [-0.041, +0.024]`); at `B25`, the routed arms were evaluated open-loop on `pvs_shipped` masks (closed-loop B25 routed not run); no scan was executed closed-loop on a real X/Y piezo scanner. (6) **Conformal UQ & shared-GPU timing:** 3-group conformal UQ bars in §2 remain from `pvs_shipped` (conformal intervals were not computed for the routed filler); current routed headline wall-clock readings (`57.0 ms` B50 GPU across 4 flips × 2 networks; `324.4 ms` B25 CPU biharmonic + GPU; earlier no-flip control rerun `5.3 / 241.8 ms`, original `22.1 / 416.2 ms`) were measured on a shared remote GPU host. Full reports: [`../side_102_pvs_vs_ayar/routed_next6/RESULTS_ROUTED_NEXT6.md`](../side_102_pvs_vs_ayar/routed_next6/RESULTS_ROUTED_NEXT6.md), [`../side_102_pvs_vs_ayar/routed_next/RESULTS_ROUTED_NEXT.md`](../side_102_pvs_vs_ayar/routed_next/RESULTS_ROUTED_NEXT.md), [`../side_102_pvs_vs_ayar/RESULTS_ROUTED_A1.md`](../side_102_pvs_vs_ayar/RESULTS_ROUTED_A1.md), and [`../side_102_pvs_vs_ayar/RESULTS.md`](../side_102_pvs_vs_ayar/RESULTS.md).

## 1. Organizer Compliance Proof (C1–C6 & K10)

- `starter_kit/scar.py` (commit `1f534a2`) SHA-256: `039e7e5ac118aa8a37987539084a7bed9f4aef6ba1fa830d7fec3ea0c0e9cf59`
- `starter_kit/evaluate.py` (commit `1f534a2`) SHA-256: `817eb4631c6b6164a1544a43c4affbf852c2cb39a4c2c53296a83178093c6f09`
- **C1:** PASS — `1220` files SHA-256 matched across 10 recipes × 2 sizes × 20 seeds (`scar.main` vs `python scar.py` subprocess).
- **C2 / C3 / C4:** PASS — `8` Tier A round-trip cases, `0` skipped rows in unmodified `evaluate.py`, `metrics_utils` max diff `0.00e+00`.
- **C5:** PASS — `7/7` illegal hardware moves (including raster AND hopping budget overflow) raised `ScanViolation`.
- **C6 / K10:** PASS — deterministic `ScanRecord` digests; `0/10` future-scramble causality violations.

## 2. Tier A Equal-Hardware-Time LOSO (4 Timestamped Sequences, 391 Frames)

Source trace: `results/loso_per_frame.csv.gz`. All hyperparameters (`kappa`, `tau`, independent `tau_rot_fused` for `uniform_rotating_fused`, `uniform2d` family) and **3-group reconstruction-gradient split-conformal calibration scales** (`_grad_tercile_groups`, `0–50% / 50–85% / 85–100%` strictly without ground truth) were fitted strictly on the 3 non-scored LOSO sequences (zero cross-fold leakage, zero tuning on test sequences). Every method shares the identical `fo[mode]['s']` uncertainty scale (except `gp_kriging`, which uses its analytical GP posterior std) and identical 3-stratum split-conformal calibration. `Max%` is the **global worst-case single-pixel error across all 391 frames** (`max_norm * 100%`). `slads_erd` is a **SLADS-style heuristic ERD proxy** (gradient + local-variance heuristic, no trained ERD regression).

### 2.1 Mean of 4 Sequence Means (Missing-Pixel Headline & Host-Advised Whole-Image PSNR; Measured Pixels Unchanged `max |Δ| = 0.0`)

| Profile & Budget | Method | PSNR all | PSNR nr0 | Whole-img PSNR | Pooled 391 PSNR | SSIM | Steep MAE% | Steep P95% | P99% / Global Max% | cov90 | Steep cov90 | u_r | Meas. max |Δ| | Over / Crash |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Line-skipping cost model 50%** | `uniform` | 40.690 | 40.690 | 43.406 | 40.05 | 0.9889 | 1.72% | 5.96% | 4.01% / 98.4% | 0.887 | 0.895 | 0.754 | 0.0 | 0 / 0 |
|  | `uniform_rotating_fused` | 40.998 | 40.998 | 43.755 | 40.59 | 0.9857 | 1.70% | 5.92% | 4.17% / 98.2% | 0.887 | 0.857 | 0.620 | 0.0 | 0 / 0 |
|  | `gp_kriging` | 40.737 | 40.737 | 43.453 | 40.31 | 0.9885 | 1.72% | 5.84% | 4.02% / 113.3% | 0.905 | 0.839 | 0.458 | 0.0 | 0 / 0 |
|  | `slads_erd` (SLADS-style heuristic) | 42.275 | 42.275 | 44.911 | 41.86 | 0.9912 | 1.41% | 4.76% | 3.32% / 98.3% | 0.887 | 0.892 | 0.712 | 0.0 | 0 / 0 |
|  | **`pvs`** | 43.242 | 43.242 | 45.858 | 42.63 | 0.9884 | 1.35% | 4.33% | 3.23% / 98.1% | 0.902 | 0.892 | 0.605 | 0.0 | 0 / 0 |
|  | `pvs_noaudit` | 43.690 | 43.690 | 46.401 | 42.99 | 0.9889 | 1.29% | 4.12% | 3.08% / 98.1% | 0.885 | 0.862 | 0.596 | 0.0 | 0 / 0 |
|  | `pvs_spatial` | 43.244 | 43.244 | 45.860 | 42.64 | 0.9884 | 1.35% | 4.32% | 3.22% / 98.1% | 0.899 | 0.889 | 0.629 | 0.0 | 0 / 0 |
| **Line-skipping cost model 25%** | `uniform` | 38.057 | 38.057 | 39.109 | 37.25 | 0.9739 | 2.02% | 6.93% | 5.39% / 98.5% | 0.891 | 0.861 | 0.698 | 0.0 | 0 / 0 |
|  | `uniform_rotating_fused` | 39.323 | 39.323 | 40.374 | 38.89 | 0.9752 | 1.95% | 6.73% | 5.17% / 98.2% | 0.891 | 0.846 | 0.626 | 0.0 | 0 / 0 |
|  | `gp_kriging` | 37.931 | 37.931 | 38.982 | 37.22 | 0.9722 | 2.04% | 6.96% | 5.29% / 98.7% | 0.897 | 0.805 | 0.439 | 0.0 | 0 / 0 |
|  | `slads_erd` (SLADS-style heuristic) | 39.036 | 39.036 | 40.062 | 38.45 | 0.9745 | 1.90% | 6.40% | 4.96% / 98.3% | 0.894 | 0.864 | 0.686 | 0.0 | 0 / 0 |
|  | **`pvs`** | 39.440 | 39.440 | 40.477 | 39.06 | 0.9700 | 1.99% | 6.67% | 5.39% / 98.2% | 0.899 | 0.863 | 0.618 | 0.0 | 0 / 0 |
|  | `pvs_noaudit` | 39.615 | 39.615 | 40.675 | 39.27 | 0.9709 | 1.96% | 6.60% | 5.31% / 98.2% | 0.892 | 0.843 | 0.628 | 0.0 | 0 / 0 |
|  | `pvs_spatial` | 39.377 | 39.377 | 40.414 | 38.98 | 0.9697 | 2.00% | 6.69% | 5.41% / 98.2% | 0.899 | 0.863 | 0.626 | 0.0 | 0 / 0 |
| **Hopping SICM 50%** | `uniform` | 43.648 | 44.877 | 46.461 | 43.29 | 0.9945 | 1.16% | 3.95% | 2.74% / 89.1% | 0.890 | 0.900 | 0.848 | 0.0 | 0 / 0 |
|  | `uniform_rotating_fused` | 44.533 | 44.944 | 47.345 | 44.10 | 0.9946 | 1.13% | 3.89% | 2.68% / 89.1% | 0.882 | 0.868 | 0.611 | 0.0 | 0 / 0 |
|  | `gp_kriging` | 43.686 | 44.682 | 46.499 | 43.23 | 0.9942 | 1.18% | 3.90% | 2.77% / 87.7% | 0.913 | 0.870 | 0.453 | 0.0 | 0 / 0 |
|  | `slads_erd` (SLADS-style heuristic) | 53.303 | 53.305 | 56.066 | 52.16 | 0.9975 | 0.32% | 1.16% | 0.83% / 97.7% | 0.894 | 0.855 | 0.710 | 0.0 | 0 / 0 |
|  | **`pvs`** | 48.929 | 49.405 | 51.752 | 47.89 | 0.9969 | 0.50% | 1.95% | 1.38% / 75.8% | 0.899 | 0.877 | 0.679 | 0.0 | 0 / 0 |
|  | `pvs_noaudit` | 46.821 | 49.497 | 49.574 | 46.14 | 0.9967 | 0.52% | 1.94% | 1.41% / 80.7% | 0.886 | 0.865 | 0.684 | 0.0 | 0 / 0 |
|  | `pvs_spatial` | 49.139 | 49.344 | 51.961 | 47.97 | 0.9969 | 0.51% | 1.96% | 1.40% / 84.0% | 0.899 | 0.869 | 0.791 | 0.0 | 0 / 0 |
|  | `mode2_upper` *(hopping UB)* | 49.459 | 50.377 | 52.303 | 47.92 | 0.9919 | 0.50% | 2.12% | 1.63% / 98.5% | 0.877 | 0.873 | 0.647 | 0.0 | 0 / 0 |
| **Hopping SICM 25%** | `uniform` | 41.252 | 41.668 | 42.444 | 40.72 | 0.9867 | 1.51% | 5.10% | 3.51% / 98.2% | 0.893 | 0.892 | 0.812 | 0.0 | 0 / 0 |
|  | `uniform_rotating_fused` | 42.347 | 42.486 | 43.536 | 41.96 | 0.9872 | 1.44% | 4.96% | 3.42% / 98.3% | 0.884 | 0.863 | 0.626 | 0.0 | 0 / 0 |
|  | `gp_kriging` | 41.314 | 41.643 | 42.506 | 40.86 | 0.9858 | 1.54% | 5.14% | 3.60% / 118.1% | 0.908 | 0.842 | 0.453 | 0.0 | 0 / 0 |
|  | `slads_erd` (SLADS-style heuristic) | 45.211 | 45.211 | 46.351 | 44.48 | 0.9921 | 0.96% | 3.25% | 2.28% / 98.3% | 0.909 | 0.863 | 0.695 | 0.0 | 0 / 0 |
|  | **`pvs`** | 43.894 | 44.080 | 45.043 | 43.34 | 0.9879 | 1.17% | 3.87% | 2.91% / 97.7% | 0.886 | 0.862 | 0.679 | 0.0 | 0 / 0 |
|  | `pvs_noaudit` | 42.888 | 44.374 | 43.988 | 42.37 | 0.9888 | 1.16% | 3.81% | 2.86% / 97.3% | 0.880 | 0.859 | 0.664 | 0.0 | 0 / 0 |
|  | `pvs_spatial` | 43.912 | 44.048 | 45.060 | 43.29 | 0.9877 | 1.18% | 3.89% | 2.93% / 97.7% | 0.888 | 0.865 | 0.716 | 0.0 | 0 / 0 |
|  | `mode2_upper` *(hopping UB)* | 40.871 | 41.790 | 42.023 | 39.41 | 0.9522 | 0.73% | 2.68% | 4.62% / 98.6% | 0.897 | 0.934 | 0.486 | 0.0 | 0 / 0 |

### 2.1b Pre-Registered Two-Part Coverage Bar (`PREREG_V2.md:82-83`: Overall `0.90 ± 0.01` AND Steep-10% `>= 0.85`)

Both halves of the pre-registered bar are reported verbatim for PVS (online 3-group audit) and for every equal-footing baseline (offline LOSO 3-group stratification on the 3 non-scored sequences):

| Profile | Method | Overall cov90 (bar `0.89–0.91`) | Steep-10% cov90 (bar `>= 0.85`) | Both Halves |
|---|---|---:|---:|---|
| **Line-skipping cost model 50%** | `uniform` | 0.887 (FAIL) | 0.895 (PASS) | **FAIL** |
|  | `uniform_rotating_fused` | 0.887 (FAIL) | 0.857 (PASS) | **FAIL** |
|  | `gp_kriging` | 0.905 (PASS) | 0.839 (FAIL) | **FAIL** |
|  | `slads_erd` | 0.887 (FAIL) | 0.892 (PASS) | **FAIL** |
|  | `pvs` | 0.902 (PASS) | 0.892 (PASS) | **PASS** |
| **Line-skipping cost model 25%** | `uniform` | 0.891 (PASS) | 0.861 (PASS) | **PASS** |
|  | `uniform_rotating_fused` | 0.891 (PASS) | 0.846 (FAIL) | **FAIL** |
|  | `gp_kriging` | 0.897 (PASS) | 0.805 (FAIL) | **FAIL** |
|  | `slads_erd` | 0.894 (PASS) | 0.864 (PASS) | **PASS** |
|  | `pvs` | 0.899 (PASS) | 0.863 (PASS) | **PASS** |
| **Hopping SICM 50%** | `uniform` | 0.890 (PASS) | 0.900 (PASS) | **PASS** |
|  | `uniform_rotating_fused` | 0.882 (FAIL) | 0.868 (PASS) | **FAIL** |
|  | `gp_kriging` | 0.913 (FAIL) | 0.870 (PASS) | **FAIL** |
|  | `slads_erd` | 0.894 (PASS) | 0.855 (PASS) | **PASS** |
|  | `pvs` | 0.899 (PASS) | 0.877 (PASS) | **PASS** |
|  | `mode2_upper` | 0.877 (FAIL) | 0.873 (PASS) | **FAIL** |
| **Hopping SICM 25%** | `uniform` | 0.893 (PASS) | 0.892 (PASS) | **PASS** |
|  | `uniform_rotating_fused` | 0.884 (FAIL) | 0.863 (PASS) | **FAIL** |
|  | `gp_kriging` | 0.908 (PASS) | 0.842 (FAIL) | **FAIL** |
|  | `slads_erd` | 0.909 (PASS) | 0.863 (PASS) | **PASS** |
|  | `pvs` | 0.886 (FAIL) | 0.862 (PASS) | **FAIL** |
|  | `mode2_upper` | 0.897 (PASS) | 0.934 (PASS) | **PASS** |

### 2.2 Per-Sequence Breakdown & Paired Deltas (`pvs` vs Baselines)

| Profile | Sequence (N) | PVS all / nr0 | Δ vs Unif | Δ vs Rot-Fused | Δ vs SLADS-style | Δ vs GP-Kriging | Wins vs Unif | cov90 / Steep |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Line-skipping cost model 50%** | `seq_2020_06_04` (43) | 42.40 / 42.40 | +2.715 | +3.140 | +0.924 | +2.920 | 42/43 | 0.887 / 0.892 |
|  | `seq_2020_06_05` (21) | 39.42 / 39.42 | +1.758 | +1.897 | +0.228 | +1.987 | 19/21 | 0.915 / 0.885 |
|  | `seq_2020_06_09_11` (270) | 41.42 / 41.42 | +2.487 | +1.862 | +0.482 | +2.111 | 253/270 | 0.901 / 0.870 |
|  | `seq_2020_06_16_17` (57) | 49.74 / 49.74 | +3.251 | +2.078 | +2.234 | +3.005 | 56/57 | 0.907 / 0.920 |
| **Line-skipping cost model 25%** | `seq_2020_06_04` (43) | 37.48 / 37.48 | +0.455 | +0.330 | -0.463 | +0.571 | 29/43 | 0.895 / 0.867 |
|  | `seq_2020_06_05` (21) | 35.73 / 35.73 | +0.009 | -0.463 | -0.683 | +0.274 | 11/21 | 0.916 / 0.834 |
|  | `seq_2020_06_09_11` (270) | 37.98 / 37.98 | +1.876 | +0.121 | +0.543 | +1.834 | 215/270 | 0.894 / 0.842 |
|  | `seq_2020_06_16_17` (57) | 46.56 / 46.56 | +3.188 | +0.480 | +2.217 | +3.355 | 56/57 | 0.891 / 0.909 |
| **Hopping SICM 50%** | `seq_2020_06_04` (43) | 50.01 / 50.19 | +6.614 | +6.254 | -6.760 | +6.554 | 42/43 | 0.894 / 0.868 |
|  | `seq_2020_06_05` (21) | 46.03 / 46.21 | +5.567 | +5.370 | -3.759 | +5.552 | 19/21 | 0.901 / 0.866 |
|  | `seq_2020_06_09_11` (270) | 46.60 / 46.62 | +4.161 | +3.561 | -4.231 | +4.305 | 251/270 | 0.897 / 0.868 |
|  | `seq_2020_06_16_17` (57) | 53.08 / 54.60 | +4.781 | +2.399 | -2.746 | +4.559 | 51/57 | 0.906 / 0.908 |
| **Hopping SICM 25%** | `seq_2020_06_04` (43) | 43.81 / 43.86 | +3.350 | +2.972 | -1.360 | +3.517 | 42/43 | 0.888 / 0.866 |
|  | `seq_2020_06_05` (21) | 39.84 / 40.28 | +1.347 | +1.042 | -1.811 | +1.550 | 18/21 | 0.876 / 0.847 |
|  | `seq_2020_06_09_11` (270) | 42.18 / 42.20 | +2.429 | +1.242 | -1.079 | +2.279 | 246/270 | 0.886 / 0.851 |
|  | `seq_2020_06_16_17` (57) | 49.74 / 49.98 | +3.442 | +0.933 | -1.018 | +2.976 | 51/57 | 0.892 / 0.883 |

### 2.3 V1 (`31e6d22`) to V2 (`8e70781` / Round-2) Redesign Disclosure (Same 4 LOSO Sequences)

After V1 (`31e6d22`) showed PVS Line-skip 25% trailing `uniform_rotating_fused` (`38.751` vs `39.323 dB`, `Δ = -0.571 dB`) due to fixed 10-line audit starvation at 25% budget, commit `fa4904e` redesigned `pvs.py` (budget-proportional 5% audit lines, scale-invariant local-roughness surprise, severe-loss-only scar wake-up) and re-scored the **same 4 timestamped sequences**. Because Line-skip 25% flipped sign after redesign on the same test sequences (and its sequence-level bootstrap CI spans 0), it is disclosed as a post-redesign result; see §3.2 for a development 3-sequence stale-prior check (not used for tuning; scored 8 times).

| Profile | V1 (`31e6d22`) PVS | V1 Δ vs Rot+Fused | Current PVS | Current Δ vs Rot+Fused | Change |
|---|---:|---:|---:|---:|---|
| Line-skipping cost model 50% | 42.984 | +2.040 | 43.242 | +2.244 | +0.258 dB PVS |
| Line-skipping cost model 25% | 38.751 | -0.571 | 39.440 | +0.117 | **sign flip** (post-redesign on same 4 seqs; CI spans 0) |
| Hopping SICM 50% | 48.973 | +4.532 | 48.929 | +4.396 | -0.044 dB PVS |
| Hopping SICM 25% | 43.886 | +1.539 | 43.894 | +1.547 | +0.008 dB PVS |

## 3. Time-Model Sensitivity Sweeps & Stale-Prior Stress

### 3.1 Time-Model Sweep (Source: `results/sweep_per_frame.csv.gz`)

| Profile | Budget | `k_y` | `k_s` | `phi_xy` | Mean ΔPSNR all | Mean ΔPSNR nr0 | Min-Seq ΔPSNR all |
|---|---:|---:|---:|---:|---:|---:|---:|
| hopping | 25% | 0.01 | 0.05 | 0.02 | +2.642 | +2.413 | +1.347 |
| hopping | 25% | 0.01 | 0.05 | 0.10 | +1.743 | +1.482 | +0.823 |
| hopping | 50% | 0.01 | 0.05 | 0.02 | +5.281 | +4.528 | +4.161 |
| hopping | 50% | 0.01 | 0.05 | 0.10 | +5.524 | +3.911 | +4.128 |
| raster | 25% | 0.00 | 0.00 | 0.02 | +1.267 | +1.267 | -0.012 |
| raster | 25% | 0.00 | 0.05 | 0.02 | +1.461 | +1.461 | -0.012 |
| raster | 25% | 0.00 | 0.25 | 0.02 | +0.591 | +0.591 | -0.257 |
| raster | 25% | 0.01 | 0.00 | 0.02 | +1.158 | +1.158 | -0.197 |
| raster | 25% | 0.01 | 0.05 | 0.02 | +1.382 | +1.382 | +0.009 |
| raster | 25% | 0.01 | 0.25 | 0.02 | +0.670 | +0.670 | -0.167 |
| raster | 25% | 0.05 | 0.00 | 0.02 | +1.122 | +1.122 | -0.360 |
| raster | 25% | 0.05 | 0.05 | 0.02 | +1.331 | +1.331 | +0.033 |
| raster | 50% | 0.00 | 0.00 | 0.02 | +2.993 | +2.993 | +2.185 |
| raster | 50% | 0.00 | 0.05 | 0.02 | +2.652 | +2.652 | +1.807 |
| raster | 50% | 0.00 | 0.25 | 0.02 | +2.076 | +2.076 | +0.766 |
| raster | 50% | 0.01 | 0.00 | 0.02 | +2.819 | +2.819 | +2.022 |
| raster | 50% | 0.01 | 0.05 | 0.02 | +2.553 | +2.553 | +1.758 |
| raster | 50% | 0.01 | 0.25 | 0.02 | +1.977 | +1.977 | +0.735 |
| raster | 50% | 0.05 | 0.00 | 0.02 | +2.520 | +2.520 | +1.692 |
| raster | 50% | 0.05 | 0.05 | 0.02 | +2.204 | +2.204 | +1.411 |
| raster | 50% | 0.05 | 0.25 | 0.02 | +1.373 | +1.373 | +0.298 |
| raster | 25% | 0.05 | 0.25 | 0.02 | *(infeasible)* | *(min_t=53.40 > 50.0)* | — |

### 3.2 Stale-Prior Stress Sets (153 Development Untimestamped Frames, Scored 6 Times; Source: `results/stale_per_frame.csv.gz`)

Evaluated on the 3 untimestamped development sequences (`seq_gwy_0xx_1`, `seq_gwy_0xx_2`, `seq_gwy_xx_256`; 153 frames never used in V1→V2 redesign, not pre-registered — see `BLIND_LOOKS.md` §1):

| Profile | `uniform` | `uniform_rotating_fused` | `slads_erd` (heuristic) | `pvs_spatial` | `pvs` | `pvs - rot_fused` | `pvs - pvs_spatial` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Line-skip 50% | 36.245 | 36.162 | 37.544 | 37.704 | 37.706 | +1.543 | +0.001 |
| Line-skip 25% | 33.289 | 34.036 | 33.965 | 33.734 | 33.745 | -0.291 | +0.012 |
| Hopping 50% | 39.488 | 39.834 | 44.465 | 41.452 | 41.434 | +1.600 | -0.018 |

## 4. Tier B Hardware Stress Tests (All Auto-Computed From Per-Frame `.csv.gz` Traces)

### 4.1 K5 — Non-Rigid Warp Between & Within Frames (`results/tierb_k5_warp_per_frame.csv.gz`)

| Warp RMS (px) | Line-skip PVS | Line-skip PVS-sp | Line-skip Unif | Hopping PVS | Hopping PVS-sp | Hopping Unif | Hopping Mode 2 UB |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 43.242 | 43.244 | 40.690 | 48.929 | 49.139 | 43.648 | 49.459 |
| 1.0 | 42.729 | 42.739 | 41.350 | 48.302 | 48.098 | 44.639 | 47.619 |
| 2.0 | 42.945 | 43.317 | 40.744 | 46.075 | 45.857 | 42.979 | 46.626 |
| 4.0 | 41.255 | 41.655 | 38.981 | 42.766 | 42.767 | 40.001 | 43.905 |

### 4.2 K8 — Raster Creep, Per-Line Offsets, and Edge-Triggered Tip Scars (`results/tierb_k8_pert_per_frame.csv.gz`)

| Perturbation (Line-skip 50%) | Mean ΔPSNR vs Unif | Min-Seq ΔPSNR | Mean Scarred Frac | Exceptions |
|---|---:|---:|---:|---:|
| `creep002_noise03` | +2.650 | +1.843 | 0.0000 | 0 |
| `creep005_noise10` | +2.731 | +1.893 | 0.0000 | 0 |
| `edge_scars_drops` | +1.089 | +0.387 | 0.0455 | 0 |

### 4.3 K4 — Injected Flat-Area Emerging Biological Events (`results/tierb_k4_events_per_frame.csv.gz`)

- Uninjected false alarms/frame by sequence: `seq_2020_06_04`=2.31, `seq_2020_06_05`=5.40, `seq_2020_06_09_11`=4.81, `seq_2020_06_16_17`=2.68 (mean `3.80`).
- Persistent small bumps (FWHM=2 px < `dy_max=4`) crossed within `age_max=4` frames (K4d): **20/20 (100.0%)**.

| Height | FWHM (px) | Crossed | Surprise Flagged | Bump cov90 | Mean Frame Bump P99 (PVS / Unif) |
|---:|---:|---:|---:|---:|---:|
| 2% | 3 | 237/237 (100.0%) | 8/237 (3.4%) | 0.693 | 0.0107 / 0.0060 |
| 2% | 6 | 237/237 (100.0%) | 11/237 (4.6%) | 0.879 | 0.0047 / 0.0027 |
| 2% | 12 | 237/237 (100.0%) | 33/237 (13.9%) | 0.939 | 0.0032 / 0.0035 |
| 5% | 3 | 237/237 (100.0%) | 24/237 (10.1%) | 0.651 | 0.0266 / 0.0156 |
| 5% | 6 | 237/237 (100.0%) | 126/237 (53.2%) | 0.874 | 0.0109 / 0.0056 |
| 5% | 12 | 237/237 (100.0%) | 161/237 (67.9%) | 0.957 | 0.0047 / 0.0041 |
| 10% | 3 | 237/237 (100.0%) | 126/237 (53.2%) | 0.680 | 0.0466 / 0.0278 |
| 10% | 6 | 237/237 (100.0%) | 194/237 (81.9%) | 0.906 | 0.0182 / 0.0108 |
| 10% | 12 | 237/237 (100.0%) | 195/237 (82.3%) | 0.954 | 0.0081 / 0.0047 |

### 4.4 K2 & F-4 — Retract-Height-Dependent Hop Time (`phi_z > 0`) Equal-Time PSNR & Bresenham Crash Check (`results/tierb_k2_adaphop_per_frame.csv.gz`)

Evaluated at `B = 0.50` across all 4 sequences (first 12 frames each = 48 frames per row) with causal retract-height cost `phi_z > 0` (`base_h = -1` denotes fixed safe retract `h = 1.0 + 2*hop_margin` with **0 crashes**; `base_h >= 0` denotes causal `AdaptiveHopPolicy`). **Hardware safety disclosure:** in SICM a pipette crash typically breaks the nanopipette, so only fixed safe retract (`0.0` crashes/frame) represents a crash-free operating mode; adaptive-retract crash counts and crashes/frame are printed explicitly below.

| Retract Mode (`base_h`) | `phi_z = 0.3` (PVS / Unif PSNR, ΔPSNR, PVS/Unif/Dense crashes & PVS crashes/frame) | `phi_z = 0.6` (PVS / Unif PSNR, ΔPSNR, PVS/Unif/Dense crashes & PVS crashes/frame) |
|---|---|---|
| **Fixed safe retract (0 crashes)** | 46.93 / 42.78 (**+4.15 dB**), crashes `0/0/0` (`0.0/frame`) | 46.85 / 42.78 (**+4.07 dB**), crashes `0/0/0` (`0.0/frame`) |
| Adaptive `base_h=0.15` | 46.58 / 42.78 (**+3.80 dB**), crashes `1378/6768/1479` (`28.7/frame`) | 46.69 / 42.78 (**+3.91 dB**), crashes `1372/6768/1479` (`28.6/frame`) |
| Adaptive `base_h=0.30` | 46.99 / 42.78 (**+4.21 dB**), crashes `293/3369/320` (`6.1/frame`) | 46.11 / 42.78 (**+3.33 dB**), crashes `295/3369/320` (`6.1/frame`) |
| Adaptive `base_h=0.50` | 46.22 / 42.78 (**+3.44 dB**), crashes `112/1535/136` (`2.3/frame`) | 47.21 / 42.78 (**+4.43 dB**), crashes `112/1535/136` (`2.3/frame`) |

### 4.4b Physical Seconds-Per-Frame Model (Anchored to Measured 500 s `200×300` Frame Interval)

Every constant is explicitly cited or marked assumed: dense `200×300` (`60,000` hops) interval = **500 s** (measured median timestamp delta on `seq_2020_06_04`, `8.33 ms/hop` ≈ `120 Hz`); XY lateral move = `0.17 ms/px` (assumed, `phi_xy = 0.02`); retract heights from host paper Ayar et al. 2025 (`1–2 µm` flat cells -> `1.5 µm`, `5–8 µm` neurons -> `6.5 µm`; glass adaptive retract `0.5 µm` / `1.5 µm` assumed); `settle = 0 ms` and `2.0 ms` (assumed); `cell_share` (`0.45 / 0.75 / 0.85`) and `d_extra` (`1.0 / 1.4 / 2.0 px`) assumed.

> **Host-lab timing & crash caveats:** (1) Host-lab hardware work **Leitao et al. (2021)** (*ACS Nano* 15(11):17613–17622, DOI `10.1021/acsnano.1c05202`) reports `1–2.5 kHz` hopping (`0.5–10 s/image` on smaller zoomed scans). Our `8.33 ms/hop` (`~120 Hz`) anchor derived from `500 s` Zenodo frame timestamps is an upper bound that may include inter-frame idle time; fractional time savings do not depend on idle time, whereas absolute seconds saved do. (2) Adaptive-retract rows below (`210.0–226.3 s` at 50%) assume ideal glass/cell retract separation; in §4.4 simulated adaptive retract incurs `112–1,378` crashes per 48 frames (`2.3–28.7` crashes/frame), so only fixed safe retract (`255.1–260.2 s` at 50%, `239.8–244.9 s` saved) is 0-crash.

| Scenario | Settle (ms) | Derived `v_z` (µm/s) | Budget | Strategy | Frame Time (s) | Saved vs 500 s (s) |
|---|---:|---:|---:|---|---:|---:|
| Flat cells (1-2 um retract, host) | 0.0 | 367.5 | 50% | Uniform 2D (fixed retract) | 255.1 | +244.9 |
| Flat cells (1-2 um retract, host) | 0.0 | 367.5 | 50% | PVS Hopping (fixed retract) | 257.1 | +242.9 |
| Flat cells (1-2 um retract, host) | 0.0 | 367.5 | 50% | PVS Hopping (adaptive retract) | 216.3 | +283.7 |
| Flat cells (1-2 um retract, host) | 0.0 | 367.5 | 50% | Mode 2 Scout+Zoom (fixed retract) | 260.2 | +239.8 |
| Flat cells (1-2 um retract, host) | 0.0 | 367.5 | 25% | Uniform 2D (fixed retract) | 127.6 | +372.4 |
| Flat cells (1-2 um retract, host) | 0.0 | 367.5 | 25% | PVS Hopping (fixed retract) | 128.6 | +371.4 |
| Flat cells (1-2 um retract, host) | 0.0 | 367.5 | 25% | PVS Hopping (adaptive retract) | 108.2 | +391.8 |
| Flat cells (1-2 um retract, host) | 0.0 | 367.5 | 25% | Mode 2 Scout+Zoom (fixed retract) | 130.1 | +369.9 |
| Flat cells (1-2 um retract, host) | 2.0 | 486.7 | 50% | Uniform 2D (fixed retract) | 255.1 | +244.9 |
| Flat cells (1-2 um retract, host) | 2.0 | 486.7 | 50% | PVS Hopping (fixed retract) | 257.1 | +242.9 |
| Flat cells (1-2 um retract, host) | 2.0 | 486.7 | 50% | PVS Hopping (adaptive retract) | 226.3 | +273.7 |
| Flat cells (1-2 um retract, host) | 2.0 | 486.7 | 50% | Mode 2 Scout+Zoom (fixed retract) | 260.2 | +239.8 |
| Flat cells (1-2 um retract, host) | 2.0 | 486.7 | 25% | Uniform 2D (fixed retract) | 127.6 | +372.4 |
| Flat cells (1-2 um retract, host) | 2.0 | 486.7 | 25% | PVS Hopping (fixed retract) | 128.6 | +371.4 |
| Flat cells (1-2 um retract, host) | 2.0 | 486.7 | 25% | PVS Hopping (adaptive retract) | 113.2 | +386.8 |
| Flat cells (1-2 um retract, host) | 2.0 | 486.7 | 25% | Mode 2 Scout+Zoom (fixed retract) | 130.1 | +369.9 |
| Neurons (5-8 um retract, host) | 0.0 | 1592.5 | 50% | Uniform 2D (fixed retract) | 255.1 | +244.9 |
| Neurons (5-8 um retract, host) | 0.0 | 1592.5 | 50% | PVS Hopping (fixed retract) | 257.1 | +242.9 |
| Neurons (5-8 um retract, host) | 0.0 | 1592.5 | 50% | PVS Hopping (adaptive retract) | 210.0 | +290.0 |
| Neurons (5-8 um retract, host) | 0.0 | 1592.5 | 50% | Mode 2 Scout+Zoom (fixed retract) | 260.2 | +239.8 |
| Neurons (5-8 um retract, host) | 0.0 | 1592.5 | 25% | Uniform 2D (fixed retract) | 127.6 | +372.4 |
| Neurons (5-8 um retract, host) | 0.0 | 1592.5 | 25% | PVS Hopping (fixed retract) | 128.6 | +371.4 |
| Neurons (5-8 um retract, host) | 0.0 | 1592.5 | 25% | PVS Hopping (adaptive retract) | 105.0 | +395.0 |
| Neurons (5-8 um retract, host) | 0.0 | 1592.5 | 25% | Mode 2 Scout+Zoom (fixed retract) | 130.1 | +369.9 |
| Neurons (5-8 um retract, host) | 2.0 | 2109.2 | 50% | Uniform 2D (fixed retract) | 255.1 | +244.9 |
| Neurons (5-8 um retract, host) | 2.0 | 2109.2 | 50% | PVS Hopping (fixed retract) | 257.1 | +242.9 |
| Neurons (5-8 um retract, host) | 2.0 | 2109.2 | 50% | PVS Hopping (adaptive retract) | 221.6 | +278.4 |
| Neurons (5-8 um retract, host) | 2.0 | 2109.2 | 50% | Mode 2 Scout+Zoom (fixed retract) | 260.2 | +239.8 |
| Neurons (5-8 um retract, host) | 2.0 | 2109.2 | 25% | Uniform 2D (fixed retract) | 127.6 | +372.4 |
| Neurons (5-8 um retract, host) | 2.0 | 2109.2 | 25% | PVS Hopping (fixed retract) | 128.6 | +371.4 |
| Neurons (5-8 um retract, host) | 2.0 | 2109.2 | 25% | PVS Hopping (adaptive retract) | 110.8 | +389.2 |
| Neurons (5-8 um retract, host) | 2.0 | 2109.2 | 25% | Mode 2 Scout+Zoom (fixed retract) | 130.1 | +369.9 |

### 4.5 K7 — Single-Core Online Decision, Planning & Fill Latency (`results/tierb_k7_latency_per_frame.csv.gz`)

| Profile | Decision Med (median of frame medians, raw CSV) | Pooled Decision Med | Decision P99 | Plan (med / max) | Fill (med / max) |
|---|---:|---:|---:|---:|---:|
| raster | 0.074 ms/line | 0.076 ms/line | 0.253 ms/line | 0.012 s / 0.017 s | 0.111 s / 0.131 s |
| hopping | 2.195 us/hop | 2.256 us/hop | 21.514 us/hop | 0.389 s / 0.423 s | 0.383 s / 0.440 s |

## 5. Equal-Footing Static K=3 Across All 10 Official `scar.py` CLI Recipes (5,900 Cases, Development)

Sources: `pvs_hw/results/k3_10recipes_per_case.csv.gz` (commit `a8f8bbb`: `linear`, `biharmonic`, `kalman_rts`, `drunet_ft`, `pconv_k3`), `side_102b/ayar_faithful/results/ayar_faithful_per_case_{paper,10recipe}.csv.gz` (ported byte-identical from commit `fb0f080` / logs `fedb82e`: `ayar2025_pcnn_paper` [row a, no flips] and `ayar2025_pcnn_10recipe` [row b, no flips]), and `side_102_aug/aug_flips/aug_flips_per_case_10recipe.csv.gz` (copied byte-identical from `cc7c5ac`: `ayar2025_pcnn_paper_flips` [A1, author network trained with the same random flips as our filler; primary `ungated` regime]). All rows are scored on the exact same 5,900 cases (590 images × 10 official `scar.py` recipes, `--seed 2026`, frozen sequence-grouped K=3 folds `143/303/144`, unmodified `evaluate.py --manifest`, 0 skipped rows, `missing_fraction == coverage` within `1e-4`), bounded only to physical sensor dtype (`[0, 65535]`/`[0, 255]`, `clip_to_obs=False, tta=False`), with measured pixels pasted back unchanged (`max |recon[~mask] - gt[~mask]| = 0.0`). Both **missing-pixel PSNR** (organizer headline) and **whole-image PSNR** (`full_PSNR`, Eq. 4, host-advised) are reported. Row a, A1 (`ayar2025_pcnn_paper_flips`), and row b are **team re-implementations of Ayar et al. (2025) Partial-CNN** (SI Fig. S2b, Eq. 1–3, Table S2; no official code/weights/dataset released), not the paper's own numbers; all numbers are **development** (0 blind server looks).

> **Gate-fit, organizer-row & training disclosure:** (1) `detect_outlier_rows_2d` (`kalman_rts.py:188`) thresholds were originally tuned on the single-split Val set (`seq_2020_06_05`, `seq_2020_06_16_17`, `seq_2022-02-18`, `seq_2022-04-19`), which overlaps K=3 folds 0 and 2; this affects only the `gated` regime, and the `ungated` regime has zero overlap and yields the identical ranking (`ayar2025_pcnn_paper_flips` was evaluated in primary `ungated` only). (2) All three host-paper re-implementation rows **lose to starter `biharmonic`** on the 10-recipe benchmark (no comparison changes sign or turns into a tie when flips are added): row a (`ayar2025_pcnn_paper`, no flips) scores `24.456 dB` missing / `30.379 dB` whole-image ungated (`-10.927 dB` vs `biharmonic`, 95% 18-seq CI `[-11.484, -9.525]`; trained on row masks only, 8,203,233 no-support hole px in 2D holes, **no validation plateau on 0/3 folds**); equal-flip A1 (`ayar2025_pcnn_paper_flips`, same `p=0.5` h/v flips as our filler, identical init hash and steps `10,449 / 12,199 / 11,937`) scores `24.703 dB` missing / `30.626 dB` whole-image ungated (`-10.680 dB` `[-11.315, -9.235]` loss vs `biharmonic`; `+0.247 dB` `[+0.089, +0.343]` win vs no-flip row a, 3/3 folds; **no validation plateau on 0/3 folds**, 8,203,233 no-support hole px); row b (`ayar2025_pcnn_10recipe`, no flips) scores `34.830 dB` missing / `40.752 dB` whole-image ungated (`-0.554 dB` vs `biharmonic`, 95% CI `[-1.333, -0.079]`; **different stop rule**: hard 300 s wall-clock stop). (3) On the **paper-like whole-image test** (§5.4, 590 images, 30–35% random rows, ≤3 consecutive, development), no-flip row a reaches **`43.919 dB` whole-image PSNR** (`39.036 dB` missing-pixel, `+1.295 dB` `[+1.026, +1.504]` win vs `biharmonic` `42.624 dB`, `+1.318 dB` `[+1.149, +1.461]` vs `linear` `42.601 dB`), and equal-flip A1 (`ayar2025_pcnn_paper_flips`) reaches **`44.022 dB` whole-image PSNR** (`39.139 dB` missing-pixel, `+1.398 dB` `[+1.135, +1.549]` win vs `biharmonic`, `+1.421 dB` `[+1.211, +1.566]` win vs `linear`), **tying no-flip row a (`+0.103 dB`, 95% CI `[-0.030, +0.217]`, 3/3 folds positive)**. (4) Paper-reported reference (Ayar et al. 2025, PMC12716206 Eq. 4–5, whole-image PSNR on their unreleased 815-image `256×256` corpus — not directly comparable to Zenodo 24306933): `43 dB` (MSE `1.5e-4`, SSIM `0.99`) on one real fixed-cell SH-SY5Y 30%-masked partial-scan vs full-scan pair (Results 2.3, Fig. 3c–d), `39.30 dB` (MSE `8e-5`, SSIM `0.9919`) on fixed-cell Partial-Scan vs full-scan (Fig. 3f), and `28.86 dB` (MSE `0.0013`, SSIM `0.8619`) between two consecutive full scans of a fixed sample (Fig. 3f). (5) **Training-footing limit (initialisation & augmentation):** our `drunet_ft` uses pretrained `drunet_gray.pth` weights and `p=0.5` horizontal/vertical flips + `128x128` random crops (`pconv_k3` trains from scratch with `p=0.5` horizontal/vertical flips + `160x192` random crops); `ayar2025_pcnn_paper_flips` (A1, `cc7c5ac`) matches those random h/v flips (`p=0.5`) at equal steps while keeping the no-augmentation author rows (`ayar2025_pcnn_paper`, `ayar2025_pcnn_10recipe`; random `192x288` crop only for `200x300` frames; see §5.3).

### 5.1 Pooled Equal-Footing Summary (5,900 Cases per Filler, Development)

| Regime | Filler | PSNR all (dB) | PSNR nr0 (dB) | Whole-img PSNR (dB) | SSIM | SpecErr | cov90 | u_r | Physical-Bounds Clipped Px | Meas. max |Δ| | Source Commit & Per-Case Log |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `ungated` | `linear` | 32.097 | 32.736 | 38.020 | 0.9052 | 0.1170 | 0.905 | 0.155 | 0 | 0.0 | `a8f8bbb` · `pvs_hw/results/k3_10recipes_per_case.csv.gz` |
| `ungated` | `biharmonic` (starter) | 35.384 | 36.117 | 41.306 | 0.9416 | 0.1004 | 0.901 | 0.513 | 0 | 0.0 | `a8f8bbb` · `pvs_hw/results/k3_10recipes_per_case.csv.gz` |
| `ungated` | `kalman_rts` | 33.715 | 34.336 | 39.637 | 0.9242 | 0.1109 | 0.897 | 0.550 | 186,252 | 0.0 | `a8f8bbb` · `pvs_hw/results/k3_10recipes_per_case.csv.gz` |
| `ungated` | `drunet_ft` | 34.288 | 34.967 | 40.210 | 0.9381 | 0.0830 | 0.900 | 0.436 | 130,973 | 0.0 | `a8f8bbb` · `pvs_hw/results/k3_10recipes_per_case.csv.gz` |
| `ungated` | `pconv_k3` (custom variant, Ayar-style) | 33.046 | 33.655 | 38.968 | 0.8950 | 0.1170 | 0.898 | 0.538 | 1,312,908 | 0.0 | `a8f8bbb` · `pvs_hw/results/k3_10recipes_per_case.csv.gz` |
| `ungated` | `ayar2025_pcnn_paper` (row a: team re-impl. of Ayar 2025, paper row masks, no flips) | 24.456 | 24.978 | 30.379 | 0.6513 | 0.5354 | 0.901 | 0.773 | 762,085 | 0.0 | `fb0f080` (`fedb82e`) · `side_102b/ayar_faithful/results/ayar_faithful_per_case_paper.csv.gz` |
| `ungated` | `ayar2025_pcnn_paper_flips` (Ayar et al. 2025 network, trained with the same random flips as `pconv_k3` and `drunet_ft`; development, K=3) | 24.703 | 25.201 | 30.626 | 0.6596 | 0.5219 | 0.901 | 0.769 | 540,299 | 0.0 | `cc7c5ac` · `side_102_aug/aug_flips/aug_flips_per_case_10recipe.csv.gz` |
| `ungated` | `ayar2025_pcnn_paper_rot8` (A2 author + rot8, row mask drawn after rotation, 2 of 3 folds (6 of 18 sequences), partial, fold 0 running after the freeze; 4,470 cases; same-6-seq A2−A0 `+0.423 dB` `[+0.152, +0.559]`, not comparable to 5,900-case rows) | 25.349 | 25.844 | 31.281 | 0.6618 | 0.5230 | n/a | n/a | 295,249 | 0.0 | `4970ba9` · `side_102_aug/aug_rot8/aug_rot8_per_case_10recipe_fold{1,2}.csv.gz` |
| `ungated` | `ayar2025_pcnn_10recipe` (row b: team re-impl. of Ayar 2025, 10-recipe masks, no flips) | 34.830 | 35.566 | 40.752 | 0.9103 | 0.1010 | 0.901 | 0.519 | 5,386 | 0.0 | `fb0f080` (`fedb82e`) · `side_102b/ayar_faithful/results/ayar_faithful_per_case_10recipe.csv.gz` |
| `gated` | `linear` | 32.323 | 32.969 | 38.245 | 0.9053 | 0.1124 | 0.905 | 0.155 | 0 | 0.0 | `a8f8bbb` · `pvs_hw/results/k3_10recipes_per_case.csv.gz` |
| `gated` | `biharmonic` (starter) | 35.655 | 36.397 | 41.577 | 0.9422 | 0.0940 | 0.901 | 0.497 | 0 | 0.0 | `a8f8bbb` · `pvs_hw/results/k3_10recipes_per_case.csv.gz` |
| `gated` | `kalman_rts` | 33.918 | 34.548 | 39.840 | 0.9243 | 0.1062 | 0.897 | 0.544 | 187,562 | 0.0 | `a8f8bbb` · `pvs_hw/results/k3_10recipes_per_case.csv.gz` |
| `gated` | `drunet_ft` | 34.509 | 35.194 | 40.431 | 0.9383 | 0.0806 | 0.899 | 0.432 | 127,999 | 0.0 | `a8f8bbb` · `pvs_hw/results/k3_10recipes_per_case.csv.gz` |
| `gated` | `pconv_k3` (custom variant, Ayar-style) | 33.254 | 33.868 | 39.177 | 0.8966 | 0.1125 | 0.896 | 0.538 | 1,270,689 | 0.0 | `a8f8bbb` · `pvs_hw/results/k3_10recipes_per_case.csv.gz` |
| `gated` | `ayar2025_pcnn_paper` (row a: team re-impl. of Ayar 2025, paper row masks, no flips) | 24.361 | 24.883 | 30.284 | 0.6510 | 0.5349 | 0.901 | 0.787 | 762,741 | 0.0 | `fb0f080` (`fedb82e`) · `side_102b/ayar_faithful/results/ayar_faithful_per_case_paper.csv.gz` |
| `gated` | `ayar2025_pcnn_10recipe` (row b: team re-impl. of Ayar 2025, 10-recipe masks, no flips) | 34.848 | 35.589 | 40.771 | 0.9101 | 0.0989 | 0.901 | 0.523 | 6,016 | 0.0 | `fb0f080` (`fedb82e`) · `side_102b/ayar_faithful/results/ayar_faithful_per_case_10recipe.csv.gz` |

*(Note: `ayar2025_pcnn_paper_flips` was evaluated in the primary `ungated` regime only. `ayar2025_pcnn_paper_rot8` is partial — folds 1 and 2 only, 6 of 18 sequences / 4,470 cases, fold 0 not run so pre-registered bar not met and 3-fold OOF UQ `n/a`; on the same 4,470 cases A0 scores `24.926 dB` missing / `30.858 dB` whole-image, so paired A2−A0 is `+0.423 dB` `[+0.152, +0.559]` [fold 1 `+0.546`, fold 2 `+0.164`], still `-10.976 dB` behind starter `biharmonic`.)*

### 5.2 Per-Recipe Breakdown (Equal-Footing `ungated`, Missing-Pixel All / Without Row 0, dB)

| Official Recipe | Cov% | `linear` all / nr0 | `biharmonic` all / nr0 | `kalman_rts` all / nr0 | `drunet_ft` all / nr0 | `pconv_k3` all / nr0 | `ayar2025_pcnn_paper` (row a, no flips) all / nr0 | `ayar2025_pcnn_paper_flips` (flips) all / nr0 | `ayar2025_pcnn_10recipe` (row b, no flips) all / nr0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `aborted_scan` | 28.8% | 26.89 / 26.98 | 29.61 / 29.71 | 27.31 / 27.40 | 27.45 / 27.54 | 26.82 / 26.89 | 21.84 / 21.86 | 22.99 / 23.01 | 26.41 / 26.46 |
| `afm_scan` | 16.4% | 38.93 / 39.81 | 38.86 / 39.73 | 39.10 / 39.99 | 39.53 / 40.48 | 39.61 / 40.56 | 39.55 / 40.56 | 39.57 / 40.53 | 39.51 / 40.43 |
| `detector_dust` | 16.5% | 34.12 / 34.63 | 37.72 / 38.15 | 38.44 / 38.83 | 39.15 / 39.54 | 35.31 / 35.54 | 16.29 / 16.29 | 16.25 / 16.25 | 37.58 / 38.18 |
| `everything` | 62.4% | 25.14 / 25.26 | 30.27 / 30.48 | 26.14 / 26.26 | 26.77 / 26.91 | 25.67 / 25.76 | 15.95 / 15.96 | 16.45 / 16.46 | 27.65 / 27.79 |
| `pixel_dropouts` | 8.6% | 38.76 / 39.67 | 39.18 / 39.95 | 40.06 / 40.83 | 40.55 / 41.46 | 40.03 / 40.80 | 26.04 / 26.32 | 26.06 / 26.20 | 39.45 / 40.43 |
| `stem_mixed` | 20.6% | 30.09 / 30.38 | 35.23 / 35.66 | 33.44 / 33.72 | 34.21 / 34.53 | 31.58 / 31.77 | 15.88 / 15.89 | 16.16 / 16.17 | 33.98 / 34.41 |
| `structured_lines` | 25.8% | 29.18 / 29.30 | 38.08 / 38.87 | 30.07 / 30.20 | 32.46 / 32.76 | 29.51 / 29.59 | 18.73 / 18.74 | 18.59 / 18.60 | 39.07 / 39.45 |
| `torn` | 16.0% | 24.68 / 24.84 | 31.40 / 31.74 | 29.03 / 29.24 | 29.22 / 29.46 | 27.25 / 27.38 | 14.05 / 14.08 | 14.90 / 14.94 | 28.93 / 29.18 |
| `undersampled_2x` | 50.0% | 36.74 / 40.06 | 36.83 / 40.22 | 36.82 / 40.17 | 36.83 / 40.28 | 37.12 / 40.71 | 37.14 / 40.99 | 37.25 / 41.06 | 36.98 / 40.57 |
| `undersampled_4x` | 75.0% | 36.42 / 36.42 | 36.66 / 36.66 | 36.72 / 36.72 | 36.70 / 36.70 | 37.55 / 37.55 | 39.08 / 39.08 | 38.81 / 38.81 | 38.75 / 38.75 |

### 5.3 Per-Method Config Table & Disclosed Limits (K=3 10-Recipe Benchmark)

Full architectural and training breakdown is in `side_102b/RESULTS_AYAR_FAITHFUL.md` §6; key parity, data, masks, initialisation, augmentation, steps, budget, stop-rule, and plateau disclosures:

| Filler | Data & Masks | Initialisation | Training Augmentation (Flips, Crops, Mask Redraw) | Steps, Budget & Stop Rule | Plateau Status & Disclosed Limits | Source (`file:line`) | Meas. px max |Δ| |
|---|---|---|---|---|---|---|---:|
| `linear`, `biharmonic`, `kalman_rts` | Zenodo 24306933 (590 SICM imgs); no training masks | n/a (classical / starter, untrained) | n/a (no training) | 0 steps / 0 s | Zero training; starter `biharmonic` wins 10-recipe pooled average | `run_k3_10recipes.py:48,142-156`; `kalman_rts.py:246` | 0.0 |
| `drunet_ft` | Zenodo 24306933 K=3 OOF (`143/303/144`); 6 fixed row-skipping masks/img | Pretrained `drunet_gray.pth` (`deepinv/drunet`, DPIR natural-image weights, 32.6M params + Kalman-RTS) | Random h-flip (`p=0.5`) + v-flip (`p=0.5`) per batch; random `128x128` crop; 6 fixed precomputed row-skipping masks/img (no redraw) | 15 epochs (900 s nominal/fold, 30-step extrapolation; completed in 237.9 / 154.3 / 240.3 s) | Pretrained init + flip augmentation (author network does not get pretrained init); row-mask trained only; no inner-val plateau check | `colab_drunet_fwsp_k3.py:59,136-137,172,174,212,231-235,250-255,411-416,514` | 0.0 |
| `pconv_k3` | Zenodo 24306933 K=3 OOF (`143/303/144`); 5/9/18 fixed row/band/run masks/img | From scratch (PyTorch default random init, seed 102, ~6.8M params `PConvUNetUnc` + Kalman-RTS) | Random h-flip (`p=0.5`) + v-flip (`p=0.5`) per sample; random `160x192` crop (reflect-pad if smaller); 5/9/18 fixed precomputed row/band/run masks/img (no redraw) | Fixed 12+3 epochs/fold (769.9–1,044.5 s in MPS logs; same CFG in `train_pconv_k3_cuda.py`) | Custom variant (not Ayar et al. 2025 arch/loss); gets flip augmentation; row-mask trained only; no inner-val plateau check | `run_k3_pconv.py:50,54,173-190`; `train_pconv_k3_cuda.py:39,43,99-114`; `train_pconv_colab.py:110-120,185-221` | 0.0 |
| `ayar2025_pcnn_paper` (row a, no flips) | Zenodo 24306933 K=3 OOF (`143/303/144`, 80/20 inner val); fresh 30–35% row masks (`<=3` consec)/step | From scratch (`xavier_uniform_` / Glorot-uniform, zero bias, seed 102, 3,872,769 params, Fig. S2b) | **No flips** (paper states no augmentation); full frame if ÷8, random `192x288` crop only on `200x300`; **fresh 30–35% random row mask (`<=3` consec) redrawn/step** | Steps 10449 / 12199 / 11937; hard stop at 1,500 s wall clock/fold incl. inner val (5× row b) | **No plateau (0 of 3 folds within ±1%):** val loss still falling on 2 of 3 folds, rose +3.47% on fold 1; row-mask trained only (8,203,233 no-support hole px); not the paper's own numbers | `model_ayar_faithful.py:56-60`; `train_ayar_faithful.py:21,57,70-92,172-178,475` | 0.0 |
| `ayar2025_pcnn_paper_flips` (Ayar et al. 2025 network, trained with the same random flips as `pconv_k3` and `drunet_ft`; development, K=3) | Zenodo 24306933 K=3 OOF (`143/303/144`, exact same fit/val/test seqs as row a); fresh 30–35% row masks (`<=3` consec)/step | From scratch (`xavier_uniform_` / Glorot-uniform, zero bias, seed 102, 3,872,769 params; identical init hash to row a) | **Random h-flip (`p=0.5`) + v-flip (`p=0.5`) per sample** (same flips as `pconv_k3` and `drunet_ft`); full frame if ÷8, random `192x288` crop only on `200x300`; **fresh 30–35% random row mask (`<=3` consec) redrawn/step** | Steps 10449 / 12199 / 11937 (matched to row a; 1,265 / 1,518 / 1,473 s wall clock) | **No plateau (0 of 3 folds within ±1%):** val loss still falling on 2 of 3 folds, rose +2.70% on fold 2, beats linear on 3/3 folds; row-mask trained only (8,203,233 no-support hole px); `ungated` only | `side_102_aug/aug_flips/logs/train_paper_fold_{0,1,2}.jsonl` (`cc7c5ac`); `model_ayar_faithful.py:56-60` | 0.0 |
| `ayar2025_pcnn_paper_rot8` (A2 author + rot8, row mask drawn after rotation, 2 of 3 folds (6 of 18 sequences), partial, fold 0 running after the freeze) | Zenodo 24306933 K=3 OOF **folds 1 & 2 only** (`303/144`, 6 of 18 seqs; fold 0 not run); fresh 30–35% row masks (`<=3` consec)/step drawn **after** rotation | From scratch (`xavier_uniform_` / Glorot-uniform, zero bias, seed 102, 3,872,769 params; identical init hash to row a) | **8-mode dihedral rotation/flip (`--aug rot8`)** on full image, then crop (`192x288` on `200x300`), then **fresh 30–35% row mask (`<=3` consec) drawn after rotation** | Steps `n/a` / 12199 / 11937 (= A0 folds 1 & 2; Colab L4; fold 0 not run) | **Partial (2 of 3 folds, pre-registered 18-seq bar not met):** val loss +5.55% on fold 1, -4.08% on fold 2; mixes augmentation with GPU platform (Colab L4 vs RTX 3090); `ungated` only, not headline | `side_102_aug/aug_rot8/logs/train_paper_fold_{1,2}.jsonl` (`4970ba9`); `model_ayar_faithful.py:56-60` | 0.0 |
| `ayar2025_pcnn_10recipe` (row b, no flips) | Zenodo 24306933 K=3 OOF (`143/303/144`, full train fold); 10 fixed official `scar.py` masks/img | From scratch (`xavier_uniform_` / Glorot-uniform, zero bias, seed 102, 3,872,769 params, Fig. S2b) | **No flips** (paper states no augmentation); full frame if ÷8, random `192x288` crop only on `200x300`; **10 fixed official-recipe masks/img** (no redraw) | Steps 2714 / 2697 / 2617; hard stop at 300 s wall clock/fold (30-epoch cap) | **Different stop rule:** hard 300 s wall-clock stop (not 30-step extrapolation or fixed epochs); no inner-val plateau check; 8,203,233 no-support hole px; not the paper's own numbers | `model_ayar_faithful.py:56-60`; `train_ayar_faithful.py:21,57,123-132,186,194-200,475` | 0.0 |

### 5.4 Paper-Like Whole-Image Comparison (590 Images, 30–35% Random Rows, ≤3 Consecutive, Development)

Sources: `side_102b/ayar_faithful/results/ayar_faithful_paperlike_per_case_paper.csv.gz` (ported byte-identical from `fb0f080`), `side_102_aug/aug_flips/aug_flips_paperlike_per_case.csv.gz` (copied byte-identical from `cc7c5ac`; 590 images, 1 random row mask per image, seed `50,000,000 + gidx`, unmodified `evaluate.py`, 1,180 classical anchor pairs equal after `.6g`), and partial A2 `side_102_aug/aug_rot8/aug_rot8_paperlike_per_case_fold{1,2}.csv.gz` (copied byte-identical from `4970ba9`; 447 images across folds 1 & 2 / 6 of 18 seqs only, 894 classical anchor pairs equal to A0). Team re-implementation of Ayar et al. (2025) on Zenodo 24306933 (development; not the paper's own 815-image numbers). On all 590 images, `ayar2025_pcnn_paper_flips` beats `biharmonic` (`+1.398 dB`, 95% 18-seq CI `[+1.135, +1.549]`) and `linear` (`+1.421 dB`, `[+1.211, +1.566]`), and **ties** no-flip `ayar2025_pcnn_paper` (`+0.103 dB`, 95% CI `[-0.030, +0.217]`, 3/3 folds positive). On the partial 2-of-3-fold subset (447 images, 6 of 18 seqs), `ayar2025_pcnn_paper_rot8` scores `44.888 dB` whole-image / `40.001 dB` missing vs same-subset A0 `44.788 / 39.901 dB` (`+0.100 dB`, 6-seq CI `[-0.116, +0.454]`, no difference shown; fold 1 `+0.099`, fold 2 `+0.102`; pre-registered bar not met because fold 0 is not run):

| Filler | Whole-img PSNR (`full_PSNR`, dB) | Missing-pixel PSNR (dB) | Missing-pixel SSIM | Masked Share Range | Data & Masks | Initialisation | Augmentation | Steps | Meas. max |Δ| |
|---|---:|---:|---:|---:|---|---|---|---|---:|
| `ayar2025_pcnn_paper` (row a, no flips) | 43.919 | 39.036 | 0.9886 | 0.300-0.350 | Zenodo 24306933 K=3; fresh 30–35% row masks (`<=3`)/step | Scratch (Glorot, seed 102) | No flips; `192x288` crop on `200x300` | 10449 / 12199 / 11937 | 0.0 |
| `ayar2025_pcnn_paper_flips` (Ayar et al. 2025 network, trained with the same random flips as `pconv_k3` and `drunet_ft`; development, K=3) | 44.022 | 39.139 | 0.9886 | 0.300-0.350 | Zenodo 24306933 K=3; fresh 30–35% row masks (`<=3`)/step | Scratch (Glorot, seed 102, =row a init) | Random h/v flips (`p=0.5`); `192x288` crop on `200x300` | 10449 / 12199 / 11937 | 0.0 |
| `ayar2025_pcnn_paper_rot8` (A2 author + rot8, row mask drawn after rotation, 2 of 3 folds (6 of 18 sequences), partial, fold 0 running after the freeze; 447 cases; same-6-seq A2−A0 `+0.100 dB` `[-0.116, +0.454]`, no diff shown) | 44.888 | 40.001 | 0.9906 | 0.300-0.350 | Zenodo 24306933 **folds 1–2 only (447/590)**; fresh 30–35% row masks after rot8 | Scratch (Glorot, seed 102, =row a init) | 8-mode rot8 on full img, crop, then fresh row mask | n/a / 12199 / 11937 | 0.0 |
| `ayar2025_pcnn_10recipe` (row b, no flips) | 43.255 | 38.372 | 0.9865 | 0.300-0.350 | Zenodo 24306933 K=3; 10 fixed `scar.py` masks/img | Scratch (Glorot, seed 102) | No flips; `192x288` crop on `200x300` | 2714 / 2697 / 2617 | 0.0 |
| `biharmonic` | 42.624 | 37.742 | 0.9868 | 0.300-0.350 | Untrained starter | n/a | n/a | 0 | 0.0 |
| `linear` | 42.601 | 37.719 | 0.9866 | 0.300-0.350 | Untrained classical | n/a | n/a | 0 | 0.0 |

## 6. Reproducibility & Replay

```bash
# Pure-stdlib SHA-pinned verification of all 100% traceable CSV.GZ logs + judge-facing README/SUMMARY/SCRIPT assertions (no packages, < 3 s):
env -i PATH=/usr/bin:/bin /usr/bin/python3 spikes/1.2-epfl-inpainting/pvs_hw/replay_pvs_hw.py

# Pure-stdlib SHA-pinned verification of the flip-trained routed-A1 headline study (no packages, < 2 s):
env -i PATH=/usr/bin:/bin /usr/bin/python3 -O spikes/1.2-epfl-inpainting/side_102_pvs_vs_ayar/replay_routed_a1.py

# Pure-stdlib SHA-pinned verification of the routed + factorial PVS vs Ayar study (no packages, < 2 s):
env -i PATH=/usr/bin:/bin /usr/bin/python3 -O spikes/1.2-epfl-inpainting/side_102_pvs_vs_ayar/replay_pvs_vs_ayar.py

# Pure-stdlib SHA-pinned verification of the Ayar 2025 re-implementation rows (no packages, < 2 s):
env -i PATH=/usr/bin:/bin /usr/bin/python3 -O spikes/1.2-epfl-inpainting/side_102b/ayar_faithful/replay_ayar_faithful.py

# Live CPU execution spot-check on seq_2020_06_04 (t=0..15) from artifacts/replay_adaptive_pack.npz:
python3 spikes/1.2-epfl-inpainting/pvs_hw/replay_pvs_hw.py --live
```
