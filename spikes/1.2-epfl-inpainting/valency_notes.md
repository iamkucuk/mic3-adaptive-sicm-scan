# Literature & Physics Design Notes — Challenge 1.2 (Fill the Gaps, EPFL)

Methods marked **Mapping to code** below are implemented directly inside `spikes/1.2-epfl-inpainting/` (`kalman_rts.py`, `pconv_model.py`, `train_pconv_colab.py`, `train_wsm_specialists.py`, `wsm_merge.py`, `calibrate_masked.py`, `method.py`, `make_benchmark.py`, `metrics_utils.py`, `eval_suite.py`, `eval_wsm_heldout.py`, `replay.py`); all other entries are cited explicitly as prior art or unbenchmarked SOTA.

## Key Literature Citations

### 1. Core Inpainting & Scanning Probe Microscopy Reconstruction
1. **Ayar et al. (2025)** — *Deep-Learning-Assisted SICM for Enhanced Real-Time Imaging*, *Small Methods*, DOI `10.1002/smtd.202501080` (PMID `41078001`)
   - **Core contribution:** Demonstrates mask-renormalized Partial-CNN inpainting for sparse Scanning Ion Conductance Microscopy (SICM) line-skipped scans (trained on 815 `256×256` SICM images across 6 cell types; reports whole-image PSNR [PMC12716206 Eq. 4–5] of `43 dB` / MSE `1.5e-4` / SSIM `0.99` on one real fixed-cell SH-SY5Y 30%-masked partial-scan vs full-scan pair [Results 2.3, Fig. 3c–d], `39.30 dB` / MSE `8e-5` / SSIM `0.9919` on fixed-cell Partial-Scan vs full-scan [Fig. 3f], and `28.86 dB` / MSE `0.0013` / SSIM `0.8619` between two consecutive full scans of a fixed sample [Fig. 3f]; no code/weights released; identifies dynamic per-frame adaptive skipping as future work).
   - **Mapping to code:** Directly motivates our `PartialConv2d` encoder layers (`pconv_model.py`), which renormalize convolutions strictly over observed pixels so missing scan lines never contaminate boundary features.

2. **Liu et al. (2018)** — *Image Inpainting for Irregular Holes Using Partial Convolutions*, ECCV 2018
   - **Core contribution:** Exact mask-renormalized partial convolution update rule `x' = W^T (x * m) * (|1| / |m|) + b`, propagating binary validity masks across U-Net levels.
   - **Mapping to code:** Implemented verbatim in `PartialConv2d` (`pconv_model.py`).

3. **Li, Shi, Liao, Wu & Cai (2026)** — *Reconstruction of undersampled SICM images through zero-shot learning-based super-resolution*, *Micron* 207:104086, DOI `10.1016/j.micron.2026.104086` (PMID `42520546`)
   - **Core contribution:** Closest recent undersampled SICM reconstruction paper after Ayar et al. (2025); performs per-image zero-shot super-resolution outperforming bicubic interpolation, compressed sensing, and ZSSR.
   - **Positioning vs. our code:** Not benchmarked (per-image zero-shot optimization paradigm; code availability not checked). Our contribution uses a single fast CPU Partial-CNN + Kalman-RTS model (replay within `<= 10 min` contract) with empirical conformal-style uncertainty and causal multi-frame adaptive scanning.

4. **Wu, Liao, Wang, Chen, Zhuang & Zheng (2023)** — *Rapid scanning method for SICM based on autoencoder network*, *Micron*, DOI `10.1016/j.micron.2023.103579` (PMID `38154409`)
   - **Core contribution:** Prior deep autoencoder-based reconstruction for rapid undersampled SICM topography (not benchmarked here).

5. **Pan & Scheuring (2026)** — *Self-supervised image denoising and restoration method for atomic force microscopy* (**SPIDER**), *Nature Communications*, DOI `10.1038/s41467-026-76973-8` (PMID `42754593`)
   - **Core contribution:** High-impact self-supervised AFM denoising and restoration framework.
   - **Positioning vs. our code:** Not benchmarked; listed explicitly in `RESULTS.md` Section 6 ("Where We Lose / Unbenchmarked Closest SOTA").

6. **Gelman, ..., Penedo, Fantner, ..., Azuri (2025)** — *Deep learning for enhancement of low-resolution and noisy SPM images*, *Beilstein J. Nanotechnol.* 16:83, DOI `10.3762/bjnano.16.83` (PMID `40692894`)
   - **Core contribution:** Host-lab (LBNI) co-authored study on deep-learning enhancement of fast-scan / low-resolution and noisy scanning probe microscopy images.

7. **Wei et al. (2026)** — *Efficient Low-Rank Adaptation of BrushNet for SPM Image Restoration*, `arXiv:2603.14850v1`
   - **Core contribution:** Generative diffusion inpainting via BrushNet-LoRA for scanning probe microscopy, reporting `+6.61 dB` PSNR over zero-shot restoration across 739 scans. Contains **no built-in conformal uncertainty calibration and no scan-planning loop**.
   - **Positioning vs. our code:** Not benchmarked; represents the generative-diffusion SOTA for stochastic high-frequency texture synthesis (which our deterministic/spectral-loss CNN does not attempt to sample as a generative posterior).

8. **Zhang et al. (2026)** — *Artifact Removal and Image Restoration in AFM: A Structured Mask-Guided Directional Inpainting Approach*, `arXiv:2602.04051`, *Micron* DOI `10.1016/j.micron.2026.104121` (PMID `42800360`)
   - **Core contribution:** Combines artifact classification and segmentation masks with **directional neighbor-based interpolation and Gaussian smoothing** for AFM restoration (not deep inpainting).

9. **Luo & Andersson (2015)** — *A comparison of reconstruction methods for undersampled atomic force microscopy images*, *Nanotechnology* 26(50), 505703
   - **Core contribution:** Benchmarks classical interpolation, spline, and regularized surface reconstruction on undersampled SPM topography; motivates comparing against 1D linear interpolation (`linear_reconstruct`) and starter-kit `skimage.restoration.inpaint_biharmonic` (`biharmonic_reconstruct`).

### 2. Probabilistic Uncertainty & Conformal-Style Calibration
10. **Reddy & Kalinin (2026)** — `arXiv:2609.10638v1`
    - **Core contribution:** Linear-time state-space Forward Kalman + Backward Rauch–Tung–Striebel (RTS) smoothing along scanning probe lines, yielding fast reconstruction and a relative posterior uncertainty map (plus an artifact-dependent quality likelihood term, which our implementation omits).
    - **Mapping to code:** Implemented in `kalman_rts.py` (`kalman_rts_reconstruct_2d`) with a 2D spatially-coupled `[height, laterally-smoothed vertical slope]` state, observed-data heteroscedastic process noise `Q(y,x)`, and cross-axis precision fusion. Serves both as a standalone probabilistic baseline and as the dense physics-prior input stream to `PConvUNetUnc`.

11. **Angelopoulos, Kohli, Bates, Jordan, Malik, Alshaabi, Upadhyayula & Romano (2022)** — *Image-to-Image Regression with Distribution-Free Uncertainty Quantification and Applications in Imaging* (`im2im-uq`), `arXiv:2202.05265`
    - **Core contribution:** Calibrates pixel-wise uncertainty intervals on separate calibration images carrying the target corruption generator.
    - **Mapping to code:** Adapted in `calibrate_masked.py` and `method.py::apply_conformal_calibration_2d`: computes per-image nonconformity scores `s_i = Q_{0.90}(|x - x_hat| / u_hat)` on the 84 sequence-disjoint Val images under exact test mask recipes and applies per-pattern heuristic sequence-weighted quantiles (Kish $n_{\text{eff}}$ level adjustment). Because early stopping, fusion weights, and quantiles share the 84-image Val split, we report this honestly as **empirical conformal-style calibration** rather than claiming a formal finite-sample distribution-free guarantee.

12. **Giannakopoulos, Gautham Muthukumar, Lui & Lattanzi (2026)** — *Pixelwise Uncertainty Quantification of Accelerated MRI Reconstruction*, `arXiv:2601.13236`
    - **Core contribution:** Pixelwise uncertainty quantification for accelerated line-undersampled imaging reconstruction via conformal quantile regression.
    - **Mapping to code:** Motivates fusing our learned heteroscedastic Laplace scale (`head_scale`) with fast local physics/linear disagreement and gradient-distance features (`method.py::fuse_uncertainty_2d`, fitted strictly on Val).

13. **Kent et al. (2026)** — `arXiv:2611.16118`
    - **Core contribution:** Reconstructs AFM-IR hyperspectral cubes from sparse spectra with predicted uncertainty.

14. **Ye, Li, King & Monakhova (2025 / updated 2026)** — *QUTCC: Quantile Uncertainty Training and Conformal Calibration for Imaging Inverse Problems*, `arXiv:2507.14760v3` (CC-BY-4.0)
    - **Core contribution (Forward Citation of Ye et al. 2025):** Simultaneous quantile-regression U-Net with quantile embedding for non-linear, spatially adaptive conformal calibration and tighter uncertainty intervals on microscopy and MRI inverse problems (prior art; not benchmarked here).

### 3. Adaptive Sampling & Precision-Targeted Stopping Prior Art
15. **Ye, Han, Liu, Angelopoulos, Griffith, Monakhova & You (2025)** — *Learned, uncertainty-driven adaptive acquisition for photon-efficient scanning microscopy*, *Optics Express* 33(6):12269, DOI `10.1364/OE.542640` (PMID `40798069`)
    - **Core contribution (Closest Prior Art):** First demonstration of distribution-free conformal pixel-wise uncertainty quantification on real experimental microscopy data AND first adaptive scanning acquisition driven by reconstruction uncertainty (rescanning only the most uncertain regions in confocal and multiphoton microscopy, achieving up to 16× reduced acquisition time and dose).
    - **Positioning vs. our code:** Ye et al. (2025) is the closest prior art for conformal uncertainty-driven adaptive scanning. Our work narrows its novelty claim explicitly to **row-budgeted, causal across frames, live-cell SICM time-lapse adaptive skipping and precision-targeted stopping paired with a learned Partial-CNN + Kalman-RTS prior**, with explicit disclosure of the frozen-frame multi-pass revisit assumption.

16. **Fischer, Morshuis, Küstner & Baumgartner (2025)** — *CUTE-MRI: Conformalized Uncertainty-based framework for Time-adaptivE MRI*, `arXiv:2508.14952`
    - **Core contribution:** Conformalizes the uncertainty interval of a *downstream quantitative metric* (e.g. cartilage volume, ejection fraction) and stops k-space acquisition once that interval meets a target precision, calibrating the stopping multiplier under the full stopping policy.
    - **Mapping to code:** **Adapted** in `method.py::run_cute_mri_precision_stop` to pixel-wise calibrated half-width stopping for SICM scan rows, and calibrated via **self-consistent fixed-point `lambda` calibration** (`calibrate_masked.py::calibrate_cute_mri_on_val`) where the exact same `lambda_cute` is used in BOTH the stopping rule and the coverage interval (verified `>= 90%` Val frame coverage under the deployed policy).

17. **Puglisi, Jaubert, Levac, ..., Bond-Taylor (2026)** — *Disentangling Policy Design in Task-Driven MRI Acquisition*, `arXiv:2611.37548v1`
    - **Core contribution (Forward Citation of CUTE-MRI):** Shows on fastMRI that patient-dependent adaptive policies often fail to beat a shared non-uniform static readout sequence learned by optimizing a task reward, and greedy policies match long-horizon RL.
    - **Mapping to code:** *Inspired by* Puglisi et al. (2026) — rather than optimizing a task reward as in the published MRI method, `method.py::make_puglisi_static_mask` implements a **Puglisi-inspired Val static heuristic** built from mean row-interpolation error across Val (selecting 1 of 4 non-uniform grid settings strictly on Val in `fit_val_wave4.py`, `artifacts/single_sweep_params.json`, `test_images_seen = 0`). Benchmarked alongside `fixed_uniform` and `staggered_uniform` across all 45 development frames in `eval_single_sweep_heldout.py` and `replay.py` (single-sweep hybrid beats the strongest static baselines by `+2.16` to `+2.30 dB` at 50% skip and `+0.86` to `+1.01 dB` at 75% skip, and beats this heuristic by `+2.55 dB` / `+0.96 dB`).

18. **Wu, Liao, ..., Zhuang (2026)** — *A spatially local triangular progressive scanning method for high-speed SICM imaging*, OpenAlex `W7222798789`
    - **Core contribution (Forward Citation of Ayar et al. 2025 & Wu et al. 2023):** Recent progressive triangular scanning strategy for high-speed SICM acquisition (not benchmarked here; full text not inspected).

19. **Kelley, Ziatdinov et al. (2020)** — `arXiv:2004.11817` (fixed sparse spiral scans with compressed sensing and GP reconstruction for 5.8× faster PFM; not uncertainty-driven scan planning) and **Ziatdinov et al. (2022)** — *Bayesian Active Learning for SPM*, `arXiv:2205.15458` (Bayesian active learning for SPM, primarily spectroscopy and hypothesis learning).

20. **Cheng et al. (2024)** (*Ultramicroscopy*, DOI `10.1016/j.ultramic.2024.113964`, PMID `38579523`) — adaptive AFM under-sampling prior art.

21. **Kuo, Wright et al. (2019)** — *Compressed Sensing Microscopy with Scanning Line Probes*, `arXiv:1909.12342v1`
    - **Core contribution:** Alternative compressed-sensing probe architecture using a continuous line sensor acquiring line integrals (not a row-skipping model). Cited solely as related alternative CS probe hardware.

### 4. Periodic Atomic-Lattice STEM Branch
22. **Nicholls, Kirkland, Browning et al. (2021)** — *Compressive Scanning Transmission Electron Microscopy*, `arXiv:2112.11955`
    - **Core contribution:** Line-hop incoherent sparse STEM acquisition paired with Bayesian dictionary learning to preserve periodic atomic-lattice frequencies.
    - **Mapping to code:** *Inspired by* Nicholls et al. (we do not implement Bayesian dictionary learning); our separated synthetic STEM branch `stem_periodic_reconstruct_2d` (`method.py`) uses Biharmonic-initialized narrowband Bragg-peak Papoulis–Gerchberg POCS, curvature-aware uncertainty (`|d2I/dy2|`), and is wired via an explicit Bragg-peakiness router `routed_reconstruct` (`bragg_threshold = 8.0`).

### 5. Weight-Space Merging (WSM) & Evolutionary Model Merging
23. **Wortsman, Ilharco, Gadre et al. (2022)** — *Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time*, ICML 2022, `arXiv:2203.05482`
    - **Core contribution:** Averaging weights of models fine-tuned from a shared initialization in the same linear mode-connectivity basin improves accuracy and robustness with zero extra inference latency.
    - **Mapping to code:** Implemented in `wsm_merge.py::merge_uniform_soup` over 4 specialist fine-tunes (`ckpt_psnr`, `ckpt_spec`, `ckpt_unc`, `ckpt_heavy`) branched from shared `theta_0`.

24. **Ilharco, Ribeiro, Wortsman, Gururangan, Schmidt, Hajishirzi & Farhadi (2023)** — *Editing Models with Task Arithmetic*, ICLR 2023, `arXiv:2212.04089`
    - **Core contribution:** Defines directional task vectors `tau_k = theta_k - theta_0` in weight space that compose linearly to combine distinct fine-tuned capabilities.
    - **Mapping to code:** Forms the task-vector representation used across `wsm_merge.py` (`merge_uniform_soup`, `merge_dare_ties`, and `merge_layerwise`).

25. **Yadav, Tam, Choshen, Raffel & Bansal (2023)** — *TIES-Merging: Resolving Interference When Merging Models*, NeurIPS 2023, `arXiv:2306.01708`
    - **Core contribution:** Resolves parameter interference when merging task vectors via three steps: Trim low-magnitude deltas, Elect coordinate-wise dominant sign, and Disjoint Merge of sign-aligned entries.
    - **Mapping to code:** Implemented from scratch in `wsm_merge.py::merge_dare_ties`.

26. **Yu, Yu, Yu, Huang & Li (2024)** — *Language Models are Super Mario: Absorbing Abilities from Homologous Models as a Free Lunch* (DARE), ICML 2024, `arXiv:2311.03099`
    - **Core contribution:** Randomly drops delta parameters with probability `p` and rescales retained entries by `1 / (1 - p)` (Drop And REscale) before merging to reduce redundancy and cross-task interference.
    - **Mapping to code:** Seeded DARE drop-and-rescale step composed with TIES in `wsm_merge.py::merge_dare_ties`.

27. **Akiba, Shing, Tang, Sun & Ha (2025)** — *Evolutionary optimization of model merging recipes*, *Nature Machine Intelligence* 7, 195–204 (2025), DOI `10.1038/s42256-024-00975-8`, `arXiv:2403.13187`; with pure-NumPy CMA-ES following **Hansen (2016)**, *The CMA Evolution Strategy: A Tutorial*, `arXiv:1604.00772`
    - **Core contribution:** Gradient-free evolutionary search (CMA-ES) over layer-wise merging recipes to optimize multi-objective downstream validation metrics directly in parameter space.
    - **Mapping to code:** Implemented cleanly from scratch in `wsm_merge.py::PureNumpyCMAES` and `merge_layerwise` over 7 semantic layer groups of `PConvUNetUnc` (`encoder_shallow`, `encoder_deep`, `bottleneck`, `decoder_deep`, `decoder_shallow`, `head_mu`, `head_scale`), strictly optimizing Val-only Pareto fitness (0 Test images touched).

## Exact Code-to-Method Mapping

| Component | Implemented In | Exact Mechanism |
|---|---|---|
| **Measured-pixel fidelity** | `kalman_rts.py`, `pconv_model.py`, `method.py` | `rec[~mask] = observed[~mask]`, physical range clamping to `[min(obs), max(obs)]`, `unc[~mask] = 0`. |
| **Baseline 1: Linear** | `method.py::linear_reconstruct` | 1D vertical linear interpolation (+ horizontal fallback on fully missing columns) + starter-kit `EDT * std(obs)` uncertainty. |
| **Baseline 2: Biharmonic** | `method.py::biharmonic_reconstruct` | Official starter kit `skimage.restoration.inpaint_biharmonic` with naive `EDT * std(obs)` uncertainty (`calibrate=False`) and observed-row holdout uncertainty (`calibrate=True`). |
| **Method 3: Kalman-RTS + Innovation Gate** | `kalman_rts.py::kalman_rts_reconstruct`, `detect_outlier_rows_2d` | Scale-invariant `[0, 1]` vectorized `O(HW)` Forward Kalman + Backward RTS slow-scan smoother with diffuse-prior corner guard (`p00=1e4`), laterally coupled slope state, observed-data heteroscedastic process noise `Q(y,x)`, cross-axis precision fusion, and Val-fitted leave-one-row-out innovation outlier-line gate (`k_bound=3.5, k_int=6.0, iso_ratio=3.0`). |
| **Method 4: `PConvUNetUnc` V2 + WSM** | `pconv_model.py`, `train_pconv_colab.py`, `train_wsm_specialists.py`, `wsm_merge.py` | 4-level mask-renormalized `PartialConv2d` U-Net (6.81M params, `13.66 MB` fp16, `0` BatchNorm / `22` GroupNorm layers) conditioned on gated Kalman-RTS prior `[rts_mu, rts_std, obs_mask, edt]`, with 4 specialist fine-tunes from shared `theta_0` merged via fresh MIT Uniform Soup, DARE-TIES, and Layer-Wise CMA-ES (`wsm_merge.py`) strictly on Val. |
| **Fused Uncertainty + Empirical Conformal-Style Calibration** | `calibrate_masked.py`, `method.py::compute_top_gated_features_2d`, `fuse_uncertainty_2d`, `apply_conformal_calibration_2d` | Exact full-pixel Val-fitted non-negative fusion of learned `PConv` sigma, `rts_std`, neural-vs-RTS/linear disagreement, `grad*sqrt(EDT)`, observed fast-scan roughness, and two strictly mask/observed-scale top-row & gated-anchor indicators (`top_row_target`, `near_gated_anchor`; shared identically with `biharmonic_cal` for fairness); calibrated via per-image nonconformity scores `s_i = Q_0.90(|x - x_hat| / u_hat)` on 84 Val images carrying exact `scar.py` masks with heuristic Kish sequence-weighted per-pattern quantiles (`classify_mask_pattern`). |
| **Bragg-Peakiness Router** | `method.py::routed_reconstruct`, `eval_suite.py`, `replay.py` | Literally executes `routed_reconstruct` on all 160 SICM test cases and synthetic STEM cases: computes `bragg_periodicity_score` strictly from observed rows, routing `> 8.0` to `stem_periodic_reconstruct_2d` and `<= 8.0` to `pconv_reconstruct`. |
| **Single-Sweep Online Variable-Spacing + Exchangeable Audit Lines + Puglisi-Inspired Heuristic** | `method.py::make_puglisi_static_mask`, `run_single_sweep_scan`, `certify_audit_lines_2d`, `fit_val_wave4.py`, `eval_single_sweep_heldout.py` | Strictly monotone top-to-bottom raster sweep (`revisits = 0`, `Δy ∈ {1..4}` at 50% skip / `{1..8}` at 75% skip) with hand-set constants checked on Val reacting causally to in-frame fast-scan horizontal gradient + vertical slope/curvature blended via correlation-gated trust with previous-frame feed-forward risk; optionally reserves `n_audit = 10` strictly withheld exchangeable random audit lines inside the single sweep for a per-frame finite-sample conformal multiplier `λ̂_cert` (no offline calibration set for `λ̂_cert`, `P(cov_90(Y*) >= 0.90) >= 10/11 = 0.909`; raw uncertainty fusion weights remain Val-fitted), benchmarked against `fixed_uniform`, `staggered_uniform`, and a Puglisi-inspired Val static heuristic. |
| **Causal Adaptive Skipping + Fixed-Point `CUTE-MRI` Stopping** | `method.py::select_next_frame_skip_mask`, `make_staggered_uniform_mask`, `make_random_rows_mask`, `run_cute_mri_precision_stop`, `calibrate_masked.py::calibrate_cute_mri_on_val` | Fixed-budget causal next-frame skipping (`t-1, t-2` only) against fair top/bottom-row-anchored baselines (`fixed_uniform`, `staggered_uniform`, `random_rows`) AND pixel-width stopping adapted from `CUTE-MRI`, calibrated via self-consistent fixed-point `lambda_cute` search on 2 Val time-lapse sequences so the exact deployed policy achieves `>= 90%` Val coverage; evaluated on 3 sequence-disjoint development sequences with per-frame CIs and per-sequence breakdown primary. |
