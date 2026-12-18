# Adaptive row scanning and routed fill for live-cell SICM

Partially scanned live-cell SICM frame (plus prior frame and mask) -> reconstructed topography, next-line scan decision, and per-pixel 90% error bounds.

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12 | 3.13](https://img.shields.io/badge/Python-3.12%20%7C%203.13-blue.svg)](spikes/1.2-epfl-inpainting/requirements.txt)
[![Runs on CPU](https://img.shields.io/badge/Hardware-CPU%20only-brightgreen.svg)](#reproduce)
[![2-Page Summary PDF](https://img.shields.io/badge/Summary-2--page%20PDF-red.svg)](SUMMARY.pdf)

Scanning ion conductance microscopy (SICM) maps live cell membranes without physical contact, yet full mechanical scans take minutes and blur moving cells. Across 45 live-cell frames from the EPFL dataset, 63.0% of pixels sit on flat glass, so uniform row skipping spends half of the scan time on empty background. Prior reconstruction work (Ayar et al., 2025) fills fixed row masks with one partial-convolution network trained on gaps up to 3 rows, without online adaptation or error bounds.

At 50% modeled scan time (391 development frames, 4 live-cell sequences), my adaptive row scanner and routed ensemble reach 44.643 dB missing-pixel PSNR (47.259 dB whole-image), beating equal-time uniform skipping with my scratch-trained Ayar et al. (2025) network by +2.053 dB (95% interval [+1.714, +2.530] dB; 4 of 4 sequences). At 25% scan time, it reaches 39.854 dB missing-pixel PSNR (40.892 dB whole-image), beating uniform biharmonic fill by +1.139 dB (4 of 4 sequences) while tying the equal-time uniform 10-recipe Ayar et al. (2025) network (+0.444 dB, [-0.639, +1.528] dB; 2 of 4 sequences).

**Beyond accuracy** (all `development`):

- **No network needed to beat the network baseline:** at 50% scan time, my adaptive scanner with biharmonic fill alone (no neural network) reaches 43.307 dB missing-pixel PSNR, against 42.590 dB for uniform row skipping with my scratch-trained Ayar et al. (2025) network (+0.717 dB; higher on 4 of 4 sequences and on 255 of 391 frames). Both use the same 391 frames, the same scan-time cap and the same scorer, and the adaptive scanner measures fewer rows (45.0% vs 46.5%). Its worst single frame is lower (23.62 vs 26.68 dB).
- **Never over the time cap:** at 50% scan time the adaptive scanner uses on average 95.10 of 100 line-times (maximum 99.87; 0 of 391 frames over the cap), against 99.11 for uniform row skipping; at 25% it uses 47.67 against 49.27 of 50 line-times (maximum 50.00; 0 of 391 frames over). Line-times come from the assumed scan-time model.
- **Fast line decisions:** the row planner chooses each next line in 0.074 ms (median over 39 frames of each frame's median decision time, on one CPU core).

![Overview of adaptive row scanning, gap-width routing, and spatial-filler error bounds compared with Ayar et al. (2025)](spikes/1.2-epfl-inpainting/submission_pack/figures/fig1_system_diagram.png)

*Figure 1. Method overview on live-cell frame 12 (prior: frame 11). (a) Adaptive row planning focuses lines on the cell; gaps of 1 to 3 rows route to the flip-averaged network ensemble and bands of 4 or more rows route to biharmonic fill (25% mask shown; 50% scans have 0.00% wide bands). Calibration on a separate classical spatial filler yields per-pixel 90% error bounds from verification lines. (b) Baseline Ayar et al. (2025) applies one unrouted network to a fixed mask without adaptation or error bounds.*

[Summary PDF](SUMMARY.pdf) · [2-minute video](https://github.com/iamkucuk/mic3-adaptive-sicm-scan/releases/download/v1.0-submission/track-1.2-video.mp4) · [75 s demo clip](spikes/1.2-epfl-inpainting/submission_pack/demo_capture_75s.mp4) · [EPFL SICM data (Zenodo 24306933)](https://zenodo.org/records/24306933) · [Full results](docs/results.md)

---

## Results

All numbers below are `development` (391 frames across 4 timestamped live-cell sequences of 43, 21, 270, and 57 frames, scored 8 times during method selection; 0 blind server looks; see [BLIND_LOOKS.md](BLIND_LOOKS.md)). Every method runs through the unmodified evaluation script with zero budget overshoots and measured pixels copied back unchanged. Missing-pixel PSNR scores only skipped pixels; whole-image PSNR scores all pixels (Eq. 4 of Ayar et al., 2025). Table values are equal means over the 4 sequences, paired with 95% four-sequence cluster-bootstrap intervals (10,000 resamples from 256 ordered draws, seed 20261217). All Ayar et al. (2025) network rows use my scratch-trained re-implementation rather than the authors' released weights.

Command to print this table from committed per-frame logs (CPU only, standard-library Python 3, 0.22 s): `python3 -I spikes/1.2-epfl-inpainting/print_table1.py`

| Method (development, 4 sequences, 391 frames) | Scanned rows (%) | Missing PSNR (dB, higher is better) | Whole PSNR (dB, higher is better) | Routed ensemble gain (dB, 95% interval, sequences won) |
|---|---:|---:|---:|---|
| **50% scan-time budget (100.0 of 200 line-times)** | | | | |
| **Adaptive scanner + routed network ensemble** | **45.0** | **44.643** | **47.259** | Reference |
| Adaptive scanner + biharmonic fill | 45.0 | 43.307 | 45.923 | +1.336 [+1.132, +1.504] (4 of 4) |
| Adaptive scanner + spatial filler | 45.0 | 43.242 | 45.858 | +1.401 [+1.172, +1.657] (4 of 4) |
| Uniform row skipping + Ayar et al. (2025) network | 46.5 | 42.590 | 45.306 | +2.053 [+1.714, +2.530] (4 of 4) |
| Uniform row skipping + biharmonic fill | 46.5 | 40.895 | 43.611 | +3.749 [+3.208, +4.129] (4 of 4) |
| **25% scan-time budget (50.0 of 200 line-times)** | | | | |
| **Adaptive scanner + routed network ensemble** | **21.1** | **39.854** | **40.892** | Reference |
| Adaptive scanner + biharmonic fill | 21.1 | 39.615 | 40.653 | +0.239 [+0.169, +0.302] (4 of 4) |
| Adaptive scanner + spatial filler | 21.1 | 39.440 | 40.477 | +0.415 [+0.095, +0.718] (3 of 4) |
| Uniform row skipping + Ayar et al. (2025) network (10-recipe) | 21.5 | 39.410 | 40.461 | +0.444 [-0.639, +1.528] (2 of 4, tie) |
| Uniform row skipping + biharmonic fill | 21.5 | 38.715 | 39.767 | +1.139 [+0.349, +1.929] (4 of 4) |
| Uniform row skipping + spatial filler | 21.5 | 38.057 | 39.109 | +1.797 [+0.896, +2.937] (4 of 4) |

![Headline missing and whole PSNR comparison and 95% bootstrap gain intervals at 50% and 25% scan time](spikes/1.2-epfl-inpainting/submission_pack/figures/fig3_headline_comparison.png)

*Figure 2. Equal-time accuracy across 391 development frames (4 sequences). (a) Missing-pixel and whole-image PSNR at 50% and 25% scan-time budgets. (b) Paired missing-pixel gains of the adaptive routed ensemble with 95% four-sequence cluster-bootstrap intervals (open circle marks a tie).*

Adaptive row choice supplies most of the 50% gain (+1.862 dB on a single unflipped network pass before ensembling and bias correction). Frame-pooled means across all 391 frames reach 44.032 dB missing / 46.631 dB whole at 50% (57.0 ms median GPU fill per frame) and 39.178 dB missing / 40.210 dB whole at 25% (324.4 ms median). On 3 untimestamped stale-prior sequences (153 frames), the routed ensemble beats uniform skipping with the Ayar et al. (2025) network on 3 of 3 sequences at 50% time (38.941 dB vs 37.605 dB).

Calibrated error bounds and synthetic artifact tests were run on the classical spatial filler rather than the routed ensemble. Online split-conformal calibration reaches 0.902 overall coverage and 0.892 on steep edges at 50% scan time, and 0.899 overall and 0.863 on steep edges at 25%. Under synthetic scars and line dropouts, adaptive scanning leads uniform scanning by +1.09 dB and flags 82.3% (195 of 237) of injected bumps.

Full tables for all 11 line-skipping arms, learned-filler training parity, hopping mode, calibration, stress tests, and static 3-fold benchmarks are in [docs/results.md](docs/results.md).

## How Valency MCP (Bond) shaped this work

I made 68 literature lookups with Valency MCP Bond (a literature-search tool) during development; the submitted method does not call Bond at run time.

- **Ayar et al. (2025)** (partial-convolution SICM inpainting): set the main baseline, uniform row skipping filled by a partial-convolution network trained on gaps of at most 3 rows, compared at matched scan-time budgets. The paper names per-frame adaptive skipping as open work.
- **Wang et al. (2018)** (compressive-sensing SICM): led me to add a non-adaptive uniform 2D grid baseline, which separates the gain from adaptive placement from the gain of 2D sampling geometry alone.
- **Godaliyadda et al. (2018)** (SLADS dynamic sampling): led me to add an equal-time SLADS-style heuristic baseline (gradient plus local variance, no trained regression) and a 2D Matern-3/2 Gaussian-process (Kriging) baseline to the scan-time benchmark.
- **Leitao et al. (2021)** (time-resolved hopping SICM at 1 to 2.5 kHz hopping rates): led me to treat the 8.33 ms per hop (about 120 Hz) inferred from the 500 s Zenodo frame timestamps as an upper bound that may include idle time between frames.

**Worked example** (lookup 12 of 68):

1. **Search:** "deep learning inpainting of line-skipped scanning ion conductance microscopy images for faster live-cell imaging".
2. **Paper returned (first result):** Ayar et al. (2025), *Deep-Learning-Assisted SICM for Enhanced Real-Time Imaging of Nanoscale Biological Dynamics*, Small Methods.
3. **What I changed:** I re-implemented its partial-convolution network from scratch (trained on gaps of at most 3 rows) and made uniform row skipping filled by that network my main baseline at the same scan-time budget. The paper lists per-frame adaptive skipping as open work.
4. **What it produced:** at 50% scan time, my adaptive scanner and routed ensemble reach 44.643 dB missing-pixel PSNR against 42.590 dB for this baseline, a gain of +2.053 dB (95% interval [+1.714, +2.530] dB; 4 of 4 sequences).

Each paper and the decision it changed: [docs/valency-ledger.md](docs/valency-ledger.md). All 68 lookups with time, tool, query and returned papers: [docs/valency/bond-calls.md](docs/valency/bond-calls.md).

## Reproduce

Runs on CPU only using standard-library Python 3 (tested on Python 3.13.11), taking 0.22 s for the headline table after cloning.

```bash
git clone --branch v1.0-submission https://github.com/iamkucuk/mic3-adaptive-sicm-scan
cd mic3-adaptive-sicm-scan
python3 -I spikes/1.2-epfl-inpainting/print_table1.py
```

Expected output:

```text
Table 1 recomputed from per-frame logs (development, 4 sequences, 391 frames)
Method                                                          Rows %  Missing    Whole  Routed gain [95% interval] (sequences won)
50% scan-time budget (100.0 of 200 line-times)
  Adaptive scanner + routed network ensemble                      45.0   44.643   47.259  reference
  Adaptive scanner + biharmonic fill                              45.0   43.307   45.923  +1.336 dB [+1.132, +1.504] (4/4)
  Adaptive scanner + spatial filler                               45.0   43.242   45.858  +1.401 dB [+1.172, +1.657] (4/4)
  Uniform row skipping + Ayar et al. (2025) network               46.5   42.590   45.306  +2.053 dB [+1.714, +2.530] (4/4)
  Uniform row skipping + biharmonic fill                          46.5   40.895   43.611  +3.749 dB [+3.208, +4.129] (4/4)
25% scan-time budget (50.0 of 200 line-times)
  Adaptive scanner + routed network ensemble                      21.1   39.854   40.892  reference
  Adaptive scanner + biharmonic fill                              21.1   39.615   40.653  +0.239 dB [+0.169, +0.302] (4/4)
  Adaptive scanner + spatial filler                               21.1   39.440   40.477  +0.415 dB [+0.095, +0.718] (3/4)
  Uniform row skipping + Ayar et al. (2025) network (10-recipe)   21.5   39.410   40.461  +0.444 dB [-0.639, +1.528] (2/4)
  Uniform row skipping + biharmonic fill                          21.5   38.715   39.767  +1.139 dB [+0.349, +1.929] (4/4)
  Uniform row skipping + spatial filler                           21.5   38.057   39.109  +1.797 dB [+0.896, +2.937] (4/4)
```

### Offline log and hash verification (no packages required)

Ten standard-library replay scripts verify every pinned SHA-256 hash, raw log, and reported metric on CPU in about 19 s total. Every script exits non-zero on a mismatch.

| Command | What it re-checks | Runtime (CPU) |
|---|---|---:|
| `python3 -I -O spikes/1.2-epfl-inpainting/pvs_hw/replay_pvs_hw.py` | 78 SHA-256 pinned files, line-skipping, hopping, calibration, and static K=3 logs | 3.13 s |
| `python3 -I -O spikes/1.2-epfl-inpainting/side_102_pvs_vs_ayar/routed_next6/replay_routed_next6.py` | Headline weighted ensemble and bias-correction logs plus 6 weight hashes | 0.45 s |
| `python3 -I -O spikes/1.2-epfl-inpainting/side_102_pvs_vs_ayar/routed_next/replay_routed_next.py` | 4-flip test-time averaging logs and 3 flip-trained weight hashes | 0.43 s |
| `python3 -I -O spikes/1.2-epfl-inpainting/side_102_pvs_vs_ayar/replay_routed_a1.py` | Flip-trained vs no-flip routed comparison logs and 6 weight hashes | 0.44 s |
| `python3 -I -O spikes/1.2-epfl-inpainting/side_102_pvs_vs_ayar/replay_pvs_vs_ayar.py` | Full 11-arm line-skipping factorial and stale-prior logs | 1.63 s |
| `python3 -I -O spikes/1.2-epfl-inpainting/side_102b/ayar_faithful/replay_ayar_faithful.py` | Scratch-trained Ayar et al. (2025) 10-recipe and paper-like static logs | 1.72 s |
| `python3 -I -O spikes/1.2-epfl-inpainting/drunet_fwsp_k3/replay_k3.py --replay` | 3-fold DRUNet fine-tuning, weight-editing ablation, and uncertainty logs (2,950 cases) | 2.90 s |
| `python3 -I -O spikes/1.2-epfl-inpainting/k3_drunet_uq/replay_k3_drunet_uq.py` | DRUNet calibrated uncertainty and hop-time parity checks | 4.52 s |
| `python3 -I -O spikes/1.2-epfl-inpainting/fairness_k3_pconv/replay_fairness_k3_pconv.py` | 3-fold partial-convolution retraining logs and NaN failure checks | 3.33 s |
| `python3 -I -O spikes/1.2-epfl-inpainting/fairness_drift_control/replay_fairness_drift.py` | Inter-pass drift and registration control for the hopping-only appendix | 0.06 s |

### Live CPU spot-checks (optional)

Install the pinned Python packages once (tested on Python 3.12 and 3.13):

```bash
python3 -m venv .venv && . .venv/bin/activate && pip install -r spikes/1.2-epfl-inpainting/requirements.txt
```

These commands load the committed checkpoints and evaluation subsets directly on CPU without downloading external data:

| Command | What it re-checks | Runtime (CPU) |
|---|---|---:|
| `python3 spikes/1.2-epfl-inpainting/side_102_pvs_vs_ayar/routed_next/replay_routed_next.py --live` | Loads committed flip-trained weights and re-runs 64 frame-runs (4-flip and single-pass) on 16 frames | 62.9 s |
| `python3 spikes/1.2-epfl-inpainting/side_102_pvs_vs_ayar/replay_routed_a1.py --live` | Loads all 6 committed fold checkpoints and re-runs 64 frame-runs comparing flip-trained and no-flip arms | 38.0 s |
| `python3 spikes/1.2-epfl-inpainting/pvs_hw/replay_pvs_hw.py --live` | Runs 160 live adaptive and baseline frame-runs with 3-group calibration parity | 49.0 s |
| `python3 spikes/1.2-epfl-inpainting/pvs_hw/test_round2_fixes.py` | Regression tests for hopping budget overflow, unclipped partial convolution, and offline 3-group calibration | 1.4 s |
| `python3 spikes/1.2-epfl-inpainting/replay.py --replay` | Re-runs 160 equal-footing static cases (1280 reconstructions) plus synthetic hexagonal-lattice check | 124.1 s |
| `python3 spikes/1.2-epfl-inpainting/predict_to_omit/replay_predict_to_omit.py --replay` | Causality scrambles (100 tests) and 3-sequence live spot-checks for the hopping-only appendix | 24.6 s |

Optional full retraining from scratch on a CUDA GPU is documented in [docs/method.md](docs/method.md#6-optional-retraining-from-scratch).

## How it works

In retrospective simulation, the pipeline has three parts:

1. A causal adaptive row planner reads the previous frame under an assumed single-pass line-time model to measure densely on the cell and sparsely on flat glass. It decides in 0.074 ms per line on one CPU core and reserves about 5% verification lines.
2. A gap-width router enforces the 3-row training limit from Ayar et al. (2025). Gaps of 1 to 3 consecutive missing rows go to a 4-flip-averaged weighted ensemble (two-thirds flip-trained, one-third no-flip) of my scratch-trained re-implementation of their partial-convolution network, followed by damped observed-row bias correction. Bands of 4 or more missing rows go to biharmonic fill so the network never runs outside its training gap width (at 25% scan time, unrouted inference falls to 22.953 dB whereas routing recovers 39.854 dB). Measured pixels stay unchanged.
3. Separately from the routed ensemble, an online split-conformal calibrator runs on a lightweight classical spatial filler. Using only the verification lines and 3 gradient strata computed from the filler's reconstruction (no ground truth), it produces per-pixel 90% error bounds.

![Real live-cell frame comparing uniform row skipping with Ayar et al. (2025) against adaptive row scanning with the routed ensemble at 50% modeled scan time](spikes/1.2-epfl-inpainting/submission_pack/figures/fig2_real_sample_comparison.png)

*Figure 3. Real live-cell frame (median-gain frame 9, rank 8 of 15) at 50% modeled scan time (100.0 line-times). (a) Ground truth. (b to d) Uniform row skipping with Ayar et al. (2025) (46.5% rows, 99.11 line-times; 42.12 / 44.83 dB missing / whole PSNR) and error. (e to g) Adaptive scanner and routed ensemble (47.5% rows, 99.83 line-times; 43.93 / 46.73 dB, +1.81 dB) and error (0 to 3.5% of 16-bit range). (h) 15-row scan density over cell height.*

Details on the line-time model, committed weights, negative results (weight editing, 8-way dihedral rotation), and optional retraining are in [docs/method.md](docs/method.md).

## Data

All real-data experiments use the EPFL SICM Images Dataset ([Zenodo 24306933](https://zenodo.org/records/24306933), CC-BY-SA-4.0, 590 live-cell SICM scans, 0 real STEM images). The files are per-frame min-max stretched 16-bit and 8-bit exports without calibrated nm or um Z-scale metadata.

I split the 18 sequences into 3 sequence-disjoint folds (143, 303, and 144 images) for out-of-fold network training and static benchmarks (5,900 cases across 10 corruption recipes; 2,950 cases across 5 row-skipping masks). Four timestamped sequences (391 frames: 43, 21, 270, and 57 frames) are used for the equal-time line-skipping, hopping-mode, and calibration comparisons, and 3 untimestamped sequences (153 frames) are used for stale-prior stress tests. Two compact subsets are committed under `spikes/1.2-epfl-inpainting/artifacts/` (CC-BY-SA-4.0; 2.46 MB / 32 static images and 4.42 MB / 48 adaptive frames) so live CPU spot-checks run offline. Evaluation metrics and corruption recipes follow the MIT-licensed starter kit ([KalininGroup/2026_ML_for_Microscopy](https://github.com/KalininGroup/2026_ML_for_Microscopy), commit `1f534a2`), which is referenced externally rather than vendored.

## Repository layout

| Path | Contents |
|---|---|
| `README.md` | Overview, headline results, and CPU reproduction |
| `SUMMARY.pdf` | 2-page technical summary |
| `docs/results.md` | Full 22-row line-skipping table, training parity, hopping, calibration, stress tests, and static benchmarks |
| `docs/method.md` | Planner, router, ensemble details, committed weights, negative results, and optional retraining |
| `docs/valency-ledger.md` | Literature lookups that changed physics and design choices (query log in `docs/valency/bond-calls.md`) |
| `BLIND_LOOKS.md` | Record of all 8 development scorings on the evaluation sequences |
| `THIRD_PARTY.md`, `LICENSE` | Licences for original code, dataset subsets, libraries, and weights |
| `spikes/1.2-epfl-inpainting/` | Implementation, 6 committed network checkpoints (88.68 MiB total), pinned logs, replay scripts, and sub-reports |

## Limits

- All reported numbers are `development` (4 timestamped sequences scored 8 times; 0 blind server looks), and the four-sequence cluster bootstrap draws from 256 ordered draws (35 distinct multisets). Flip-trained weights, 4-flip test-time averaging, and the two-thirds/one-third ensemble with bias correction were chosen on these same 4 development sequences (sequence-grouped 3-fold splits), with the no-flip control reported alongside in [docs/results.md](docs/results.md).
- At 25% scan time, the routed ensemble ties the equal-time uniform 10-recipe Ayar et al. (2025) network (+0.444 dB, [-0.639, +1.528] dB; 2 of 4 sequences). Against the adaptive spatial filler, the frame-pooled bootstrap interval crosses zero (+0.121 dB, [-0.043, +0.764] dB) because the longest sequence (270 of 391 frames) drops by -0.067 dB. Against the starter-kit 4x fixed mask filled by the Ayar et al. (2025) network (41.441 / 42.690 dB), the routed ensemble loses by -1.586 dB ([-1.893, -1.027] dB; 0 of 4 sequences), though that mask uses 56.37 line-times (+12.7% over the 50.0 line-time cap under the assumed stride-cost model).
- All masks are applied retrospectively to completed scans, with no closed-loop scan run on a real piezo scanner. The line-time model (0.01 line-times per skipped row plus 0.05 × log2 of the jump size for settling) is assumed without hardware measurement. Closed-loop prior feedback tied open-loop at 50% for the unrouted network (44.444 vs 44.452 dB), while 25% routed runs used open-loop adaptive masks.
- All Ayar et al. (2025) network numbers come from my scratch-trained re-implementation (3,872,769 parameters; it reached a validation plateau on 0 of 3 folds within the 1,500 s per-fold limit), not the paper's released weights. On the static 10-recipe corruption benchmark (5,900 cases), starter biharmonic fill beats every learned model overall (35.384 dB missing / 41.306 dB whole).
- On hopping SICM, a SLADS-style heuristic (Godaliyadda et al., 2018) beats my adaptive planner on all 4 sequences (53.30 vs 48.93 dB at 50%; 45.21 vs 43.89 dB at 25%). Conformal error bounds were computed only on the classical spatial filler, not on the routed ensemble, and miss the 0.89 overall target at 25% hopping (0.886 overall, 0.862 steep). In simulated retract-height tests, only fixed safe retract stays at 0 crashes (255.1 to 260.2 s at 50%); adaptive retract incurs 2.3 to 28.6 crashes per frame at retract weight 0.6 (up to 28.7 at 0.3).
- Real STEM is out of scope (0 real STEM scans in Zenodo 24306933; the hexagonal-lattice test is synthetic). Six setup and early-baseline commits were made between 14 Dec 16:11 and 15 Dec 12:31 CET before the hackathon start; the adaptive scanner, routed ensemble, Ayar et al. (2025) re-implementation, and all Table 1 results were committed during the event.

## Citation

Prepared by Furkan Küçük for Machine Learning for Microscopy Hackathon 3, challenge 1.2.

```bibtex
@software{kucuk2026adaptivesicm,
  author  = {K{\"u}{\c{c}}{\"u}k, Furkan},
  title   = {Adaptive row scanning and routed fill for live-cell SICM},
  year    = {2026},
  url     = {https://github.com/iamkucuk/mic3-adaptive-sicm-scan},
  version = {v1.0-submission}
}

@article{ayar2025sicm,
  author  = {Ayar, Zahra and Penedo, Marcos and Drake, Barney and Shi, Jialin and Leitao, Samuel Mendes and Krawczuk, Igor and Miljkovic, Helena and Radenovic, Aleksandra and Ban, Jelena and Cevher, Volkan and Fantner, Georg Ernest},
  title   = {Deep-Learning-Assisted SICM for Enhanced Real-Time Imaging of Nanoscale Biological Dynamics},
  journal = {Small Methods},
  volume  = {9},
  number  = {12},
  year    = {2025},
  doi     = {10.1002/smtd.202501080}
}
```

Other cited prior work:
- Novak et al. (2009), *Nature Methods* 6:279-281, `doi:10.1038/nmeth.1306` (hopping-mode SICM and coarse-to-fine adaptive hopping).
- Godaliyadda et al. (2018), *IEEE Trans. Comput. Imaging* 4(1):1-16, `doi:10.1109/TCI.2017.2777482` (SLADS sequential adaptive sampling).
- Wang et al. (2018), *Rev. Sci. Instrum.* 89(11):113709, `doi:10.1063/1.5048656` (compressive sensing and low-discrepancy SICM).
- Leitao et al. (2021), *ACS Nano* 15(11):17613-17622, `doi:10.1021/acsnano.1c05202` (time-resolved hopping SICM rates).
- Gu et al. (2024), *Ultramicroscopy* 257:113910, `doi:10.1016/j.ultramic.2023.113910` (target-region-focused SICM).
- Ye et al. (2025), *Optics Express* 33(6):12269, `doi:10.1364/OE.542640` (uncertainty-driven adaptive scanning microscopy).
- Zheng et al. (2026), *Anal. Chem.* (PMID 42916373) (adaptive approach SICM).

## Licence

- **Code:** MIT Licence ([LICENSE](LICENSE)).
- **Data and derived artifacts:** EPFL SICM Images Dataset ([Zenodo 24306933](https://zenodo.org/records/24306933)), committed evaluation subsets, and derived tables are distributed under CC-BY-SA-4.0.
- **Third-party libraries, starter kit, and weights:** See [THIRD_PARTY.md](THIRD_PARTY.md).

## Acknowledgements

Thanks to EPFL for publishing the live-cell SICM dataset on Zenodo and to the Kalinin Group for the Challenge 1.2 starter kit and evaluation script. Literature searches during development used Valency MCP Bond (68 offline lookups, not called at run time), which shaped the baselines and hopping-time physics checks; the full record is in [docs/valency-ledger.md](docs/valency-ledger.md) and [docs/valency/bond-calls.md](docs/valency/bond-calls.md).
