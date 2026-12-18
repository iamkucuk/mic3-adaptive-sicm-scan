# Method, checkpoints, negative results, and optional retraining

## 1. Adaptive row planner and modeled scan time

Live-cell SICM scans spend most pixels on flat glass substrate (63.0% of pixels across 45 EPFL frames). My causal adaptive row planner uses the previous frame to concentrate scan lines on steep cell topography while stepping sparsely across flat glass.

- **Assumed single-pass line-time model:** Each scanned line costs 1.0 line-time; a jump of g rows adds an assumed 0.01 line-times per skipped row plus 0.05 × log2(g) line-times of settling (`TimeModel(k_y=0.01, k_s=0.05)` in `spikes/1.2-epfl-inpainting/pvs_hw/hw_generator.py`). A full 200-row scan takes 200 line-times; the 50% budget caps every frame at 100.0 line-times (yielding 45.0% scanned rows for adaptive vs 46.5% for uniform), and the 25% budget caps every frame at 50.0 line-times (yielding 21.1% adaptive vs 21.5% uniform). Budget enforcement raises on overshoot (0 overshoots across all 391 frames).
- **Verification lines and surprise wake-up:** The planner reserves about 5% of its budget as verification lines and wakes up dense scanning when measured rows deviate from the prior frame (for example under motion or scars).
- **Latency:** Median single-core decision time is 0.074 ms per line (2.20 us per hop in hopping mode).

## 2. Gap-width router, weighted ensemble, and bias correction

Ayar et al. (2025) trained their partial-convolution network on random row masks with at most 3 consecutive missing rows (SI Table S2). When fed gaps of 4 or more consecutive missing rows at 25% scan time, the unrouted network drops to 22.953 dB missing-pixel PSNR.

My reconstructor enforces that 3-row boundary with a two-stage router (threshold `MAX_RUN = 3`, taken directly from Ayar et al., 2025 without tuning on the 4 evaluation sequences):

1. **Wide gaps (4 or more consecutive missing rows):** Filled first with 2D biharmonic interpolation (`skimage.restoration.inpaint_biharmonic`). At 50% scan time, 0.00% of rows fall in wide gaps; at 25% scan time, wide bands are routed to biharmonic fill before the network fills narrow gaps.
2. **Narrow gaps (1 to 3 consecutive missing rows):** Filled with a 4-flip test-time-averaged weighted ensemble combining two-thirds flip-trained weights and one-third no-flip weights of my scratch-trained re-implementation of the Ayar et al. (2025) partial-convolution network (3,872,769 parameters, Glorot-uniform initialization, seed 102), followed by damped observed-row bias correction (Gaussian smoothing along the fast axis with standard deviation 8.0 px and damping factor 0.50).
3. **Exact measured pixels:** Measured rows are copied back unchanged (`max |recon[~mask] - gt[~mask]| = 0.0`).

Selection note: I chose the flip-trained weights over the no-flip weights, then 4-flip test-time averaging, then the weighted ensemble with observed-row bias correction on the same 4 development sequences (sequence-grouped 3-fold splits). Because those additions used feedback on the development sequences, all reported scores are labelled `development`, and the no-flip routed control (44.452 dB at 50%; 39.833 dB at 25%) is reported alongside the headline in [results.md](results.md).

## 3. Online 90% error bounds (classical spatial filler)

Separately from the routed network ensemble, I evaluated online split-conformal calibration on the lightweight classical spatial filler. Using only the verification lines and 3 gradient strata computed from the filler's own reconstruction (no ground truth for stratification), the calibrator outputs per-pixel 90% error intervals. Across 391 development frames, it meets the pre-registered bar (0.89 to 0.91 overall, >= 0.85 on the steepest 10% of edges) on 3 of 4 profiles (Line-skip 50%: 0.902 / 0.892; Line-skip 25%: 0.899 / 0.863; Hopping 50%: 0.899 / 0.877) and misses overall coverage on Hopping 25% (0.886 / 0.862). Conformal intervals were not recomputed for the routed network ensemble.

## 4. Things tried and not adopted

- **Per-image readout weight editing on fine-tuned DRUNet (FWSP ablation):** Across 2,950 static out-of-fold cases, 34 of 2,950 edits were accepted and 0 improved accuracy (overall drop of -0.078 dB, from 37.652 dB down to 37.574 dB after 1 step and 37.585 dB after 3 steps). Not adopted.
- **8-way dihedral rotation augmentation on the Ayar et al. (2025) network:** Trained on folds 1 and 2 only (6 of 18 sequences; fold 0 was not run). On paper-like row masks it tied the no-flip model on those 6 sequences (+0.100 dB [-0.116, +0.454]) and did not meet the pre-registered bar. Not adopted.
- **Unrouted neural reconstruction at 25% scan time:** Drops to 22.953 dB on adaptive masks (29.261 dB on uniform masks where 31 of 42 gaps have width 4). Replaced by gap-width routing.
- **Hopping-mode adaptive planner as headline:** Beat uniform and rotating baselines, but lost on all 4 sequences to a SLADS-style heuristic (Godaliyadda et al., 2018) at both 50% (48.93 vs 53.30 dB) and 25% (43.89 vs 45.21 dB), and missed the 25% overall coverage bar. Kept in full results rather than promoted.
- **Rigid phase-correlation registration for two-pass hopping:** Recovers 4 to 8 px inter-pass drift, but causes false 1 px shifts on drift-free frames (22 to 23 of 45 frames, -8.71 dB at 50%). Documented as a trade-off in the hopping-only appendix.

## 5. Committed checkpoints

All 6 float32 fold checkpoints for the scratch-trained Ayar et al. (2025) network (3 no-flip folds and 3 flip-trained folds; 3,872,769 parameters each; 15,498,274 or 15,498,402 bytes each; 92,990,028 bytes / 88.68 MiB total) live under `spikes/1.2-epfl-inpainting/side_102_pvs_vs_ayar/{a0,a1}/` and are SHA-256 pinned in `spikes/1.2-epfl-inpainting/side_102_pvs_vs_ayar/WEIGHTS_SHA256SUMS` and [WEIGHTS_MANIFEST.md](../spikes/1.2-epfl-inpainting/side_102_pvs_vs_ayar/WEIGHTS_MANIFEST.md).

## 6. Optional retraining from scratch

Reproducing the headline table and live CPU spot-checks does not require retraining. To retrain the 6 fold checkpoints from scratch, you need a CUDA GPU, the full EPFL SICM dataset downloaded from [Zenodo 24306933](https://zenodo.org/records/24306933), and the starter kit ([KalininGroup/2026_ML_for_Microscopy](https://github.com/KalininGroup/2026_ML_for_Microscopy), commit `1f534a2`). In the original runs, flip-trained training took 1,265 to 1,518 s per fold on one GPU.

```bash
# Train no-flip control (3 folds, exact step counts matching the original 1,500 s/fold run)
python3 -u spikes/1.2-epfl-inpainting/side_102b/ayar_faithful/train_ayar_faithful.py \
  --mode paper --aug none --data-dir <ZENODO_DIR> --starter-kit <STARTER_KIT_DIR> \
  --split-manifest spikes/1.2-epfl-inpainting/drunet_fwsp_k3/k3_split_manifest.json \
  --weights-dir weights_a0 --log-dir logs_a0 --folds 0,1,2 \
  --steps-per-fold 0:10449,1:12199,2:11937 --val-every 500 --seed 102

# Train flip-augmented model (3 folds, identical step counts and initialization seed)
python3 -u spikes/1.2-epfl-inpainting/side_102b/ayar_faithful/train_ayar_faithful.py \
  --mode paper --aug flips --data-dir <ZENODO_DIR> --starter-kit <STARTER_KIT_DIR> \
  --split-manifest spikes/1.2-epfl-inpainting/drunet_fwsp_k3/k3_split_manifest.json \
  --weights-dir weights_a1 --log-dir logs_a1 --folds 1,2,0 \
  --steps-per-fold 0:10449,1:12199,2:11937 --val-every 500 --seed 102

# Re-run routed flip-trained vs no-flip evaluation from the committed weights
python3 spikes/1.2-epfl-inpainting/side_102_pvs_vs_ayar/run_routed_a1.py \
  --data-dir <ZENODO_DIR> --starter-kit <STARTER_KIT_DIR> \
  --weights-dir-a0 spikes/1.2-epfl-inpainting/side_102_pvs_vs_ayar/a0 \
  --weights-dir-a1 spikes/1.2-epfl-inpainting/side_102_pvs_vs_ayar/a1 \
  --out-dir spikes/1.2-epfl-inpainting/side_102_pvs_vs_ayar/results_routed_a1
```
