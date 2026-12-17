# Adaptive row scanning and routed fill speed up live-cell SICM (Challenge 1.2, EPFL)

## 1. Problem, prior work, and the adaptive-routed method

Scanning ion conductance microscopy (SICM) maps live cell membranes without contact, yet full mechanical scans take minutes and blur moving features. Across 45 live-cell frames from the EPFL corpus, 63.0% of pixels sit on flat glass, so uniform row skipping wastes half its scan time on background. I built an adaptive row scanner and gap-routed reconstructor that halves modeled scan time while raising accuracy, paired with online error bounds calibrated on a classical spatial filler.

Adaptive hopping (Novak et al., 2009), target-focused scanning (Gu et al., 2024), and sequential sampling (Godaliyadda et al., 2018) skip flat glass, whereas Ayar et al. (2025) fill fixed row masks with one partial-convolution network trained on gaps up to 3 rows without online adaptation or error bounds.

In retrospective simulation (Figure 1), my method adds three components. First, a causal adaptive planner uses the prior frame under an assumed single-pass time model to scan densely on the cell and sparsely on glass in 0.074 ms per line on one processor core, adding about 5% verification lines. Second, a gap-width router enforces the 3-row training cap of Ayar et al. (2025): a flip-averaged ensemble of my scratch-trained re-implementation of their network with bias correction fills narrow gaps, biharmonic fill handles bands of 4 or more rows, and measured pixels stay unchanged. Third, online split-conformal calibration on a lightweight classical interpolation filler (the spatial filler, separate from the routed ensemble) yields per-pixel 90% error bounds without ground truth.

![Figure 1. Adaptive scanning and gap routing reconstruct live-cell topography while a separate spatial filler yields error bounds; Ayar et al. (2025) apply one unrouted network to a fixed mask. Frame 12 (prior: frame 11). (a) Adaptive rows target the cell; 1-to-3-row gaps (deep blue) route to the flip-averaged network ensemble and 4+ row bands (sky blue) to biharmonic fill (25% mask shown in router; 50% scans have 0.00% wide bands); calibration on the classical spatial filler (not routed ensemble) yields 90% bounds. (b) Ayar et al. (2025) baseline.](figures/fig1_system_diagram.png)

At 50% modeled time, adaptive row scanning with the routed ensemble sharply cuts membrane-edge error over equal-time uniform skipping with Ayar et al. (2025) (+1.81 dB, Figure 2). This is the median-gain frame (rank 8 of 15).

![Figure 2. Adaptive row scanning with the routed ensemble cuts error along steep membranes at 50% modeled time (100.0 line-times; median-gain frame 9, rank 8 of 15). (a) Ground truth. (b to d) Uniform skipping with Ayar et al. (2025) (46.5% rows, 99.11 line-times; gray = skipped), output (42.12 / 44.83 dB missing / whole PSNR), and error. (e to g) Adaptive scanner and routed ensemble (47.5% rows, 99.83 line-times), output (43.93 / 46.73 dB, +1.81 dB), and error (0 to 3.5% scale). (h) 15-row scan density (blue: adaptive; orange dashed: uniform) over cell height (gray).](figures/fig2_real_sample_comparison.png)

## 2. Accuracy under equal modeled scan-time budgets

I evaluated every method across 391 development frames from 4 live-cell sequences using the unmodified scorer, with zero overshoots and exact measured pixels. At half time, the adaptive scanner and routed ensemble beat uniform skipping with the scratch-trained Ayar et al. (2025) network on every sequence (+2.053 dB on missing pixels, reaching 44.643 dB peak signal-to-noise ratio, PSNR; Table 1, Figure 3). Whole-image accuracy rises similarly (+1.953 dB), with 57.0 ms median reconstruction per frame on a graphics processor.

**Table 1.** Adaptive row scanning with routed reconstruction beats equal-time uniform scanning with Ayar et al. (2025) at half time and every classical baseline at both budgets. Missing and whole PSNR (higher is better, ↑) are equal means across 4 sequences (391 frames, development). Routed gain is the shaded row minus each baseline, with 95% cluster-bootstrap intervals and sequences won; 10-recipe = 10 corruption masks; pooled scores are in the README.

| Method | Rows (%) | Missing PSNR (dB) ↑ | Whole PSNR (dB) ↑ | Routed gain (dB) ↑ | 95% interval (dB) | Sequences won |
|---|---:|---:|---:|---:|---:|---:|
| **50% scan-time budget (100.0 of 200 line-times)** | | | | | | |
| **Adaptive scanner + routed network ensemble** | **45.0** | **44.643** | **47.259** | Reference | — | — |
| Adaptive scanner + biharmonic fill | 45.0 | 43.307 | 45.923 | +1.336 | [+1.132, +1.504] | 4/4 |
| Adaptive scanner + spatial filler | 45.0 | 43.242 | 45.858 | +1.401 | [+1.172, +1.657] | 4/4 |
| Uniform row skipping + Ayar et al. (2025) network | 46.5 | 42.590 | 45.306 | +2.053 | [+1.714, +2.530] | 4/4 |
| Uniform row skipping + biharmonic fill | 46.5 | 40.895 | 43.611 | +3.749 | [+3.208, +4.129] | 4/4 |
| **25% scan-time budget (50.0 of 200 line-times)** | | | | | | |
| **Adaptive scanner + routed network ensemble** | **21.1** | **39.854** | **40.892** | Reference | — | — |
| Adaptive scanner + biharmonic fill | 21.1 | 39.615 | 40.653 | +0.239 | [+0.169, +0.302] | 4/4 |
| Adaptive scanner + spatial filler | 21.1 | 39.440 | 40.477 | +0.415 | [+0.095, +0.718] | 3/4 |
| Uniform row skipping + Ayar et al. (2025) network (10-recipe) | 21.5 | 39.410 | 40.461 | +0.444 | [-0.639, +1.528] | 2/4 (tie) |
| Uniform row skipping + biharmonic fill | 21.5 | 38.715 | 39.767 | +1.139 | [+0.349, +1.929] | 4/4 |
| Uniform row skipping + spatial filler | 21.5 | 38.057 | 39.109 | +1.797 | [+0.896, +2.937] | 4/4 |

![Figure 3. Adaptive scanning with routed fill leads every baseline at 50% time and every classical baseline at 25% time across 391 frames (4 sequences, development). (a) Missing-pixel PSNR bars (missing / whole dB; deep blue: adaptive-routed; sky blue: adaptive classical; vermilion: uniform Ayar et al., 2025, 10-recipe at 25%; gray: uniform classical). (b) Paired missing-pixel gains of the adaptive-routed method; error bars are 95% four-sequence cluster-bootstrap intervals (solid: above zero; open gray: tie).](figures/fig3_headline_comparison.png)

Most of the 50% gain comes from adaptive row selection itself (+1.862 dB on a single unflipped network pass before ensembling and bias correction). At 25%, it ties the uniform multi-recipe Ayar et al. (2025) network and leads every classical baseline; against the adaptive spatial filler, the frame-pooled interval crosses zero (+0.121 dB, [-0.043, +0.764]; Table 1, Figure 3).

## 3. Why routing works, spatial-filler error bounds, and offline verification

Static 3-fold validation across 590 scans and quarter-time tests show why routing needs both fillers. On narrow gaps within its training cap, the flip-trained network reaches 39.139 dB on missing pixels and beats biharmonic fill (+1.398 dB). On wide quarter-time bands, an unrouted network collapses to 22.953 dB, whereas routing wide bands to biharmonic fill recovers 39.854 dB.

Calibrated error bounds and artifact tests were run on the classical spatial filler (not on the headline routed ensemble). At half time, online split-conformal calibration reaches 0.902 overall coverage and 0.892 on steep edges. Quarter-time coverage stays on target at 0.899 overall and 0.863 on steep edges. Under synthetic artifacts on the spatial filler, adaptive scanning keeps its lead over uniform scanning (+1.09 dB under scars and dropouts; creep gains in README) and flags 82.3% of injected bumps.

For live-cell microscopists, adaptive planning halves modeled scan time while raising accuracy, grounded by 68 offline literature lookups (Ayar et al., 2025; Novak et al., 2009; Wang et al., 2018; Gu et al., 2024; Ye et al., 2025; Zheng et al., 2026). Ten standard-library Python replay scripts verify every hash, raw log, and number offline in under 30 seconds. All 6 out-of-fold checkpoints live in the repository (https://github.com/iamkucuk/mic3-adaptive-sicm-scan, MIT; EPFL SICM data, Zenodo 24306933, CC-BY-SA-4.0).
