# 1.2 DRUNet Stage-2 + per-image FWSP under strict K=3 sequence-grouped K-fold — status

**State (2026-12-15, 22:06 UTC): full K=3 run DONE on a local RTX 3090 workstation. Results: `RESULTS_K3.md`; replay: `python replay_k3.py --replay`.**
Colab history below is kept for the record (all fast GPU tiers returned 503; one T4 smoke ran).
## What blocked the full run
| Attempt | GPU | Outcome |
|---|---|---|
| 1 | A100, L4, G4 | Colab HTTP 503 (no capacity) for all three |
| 2 | H100 | HTTP 503 |
| 2 | T4 (2 CPU, 12 GB RAM) | VM allocated; smoke folds 0 and 1 finished; the VM then disappeared (runtime host stopped resolving) before smoke fold 2 / full run |

After each attempt `colab sessions` showed no active Colab sessions.

## Files
| File | What it is |
|---|---|
| `prepare_k3_pack.py` | Builds the K=3 fold manifest from `make_benchmark.assign_sequence_id` (18 sequences) and a 51 MB image pack; asserts 0 sequence and 0 filename overlap per fold |
| `k3_split_manifest.json` | The fold assignment (every image, sequence, format, fold) |
| `colab_drunet_fwsp_k3.py` | Full GPU pipeline: Stage-1 Kalman-RTS, pretrained DRUNet zero-shot, per-fold fine-tune, per-image FWSP, NaN-poisoning test, weight-reset checks, timing, official-formula metrics |
| `run_colab.sh` | Local Colab driver: GPU fallback list (`GPUS`), upload, smoke, full run, per-fold download, VM stop on exit |
| `smoke_t4/` | Smoke-run summaries, NaN-test and timing JSON for folds 0 and 1 |

## K=3 folds (whole sequences; train = the other two folds)
| Fold | Test images | 2020 / gwy / 2022 | Train images | Test sequences |
|---|---:|---|---:|---|
| 0 | 143 | 64 / 46 / 33 | 447 | seq_2020_06_04, seq_2020_06_05, seq_gwy_0xx_2, 9 × seq_2022-* |
| 1 | 303 | 270 / 27 / 6 | 287 | seq_2020_06_09_11, seq_gwy_xx_256, seq_2022-04-14 |
| 2 | 144 | 57 / 80 / 7 | 446 | seq_2020_06_16_17, seq_gwy_0xx_1, seq_2022-04-20 |

Fold 1 is large because the 270-frame continuous time-lapse `seq_2020_06_09_11` cannot be split without leakage.

## Method as implemented
- **Entry:** `y_in = where(mask, 0, y)` (same as `scar.py fill="black"`); nothing after reads masked pixels.
- **Stage 1:** gated Kalman-RTS (`kalman_rts.py` defaults). Caveat: these defaults and the outlier-line gate were tuned on the earlier train/val split, whose val images are now K=3 test images. This affects all compared rows equally.
- **Stage 2:** deepinv 0.5.0 `DRUNet(in_channels=1)` loaded from `deepinv/drunet` `drunet_gray.pth` (DPIR natural-image weights, no microscopy). Input = normalised Stage-1 base + per-pixel noise map (Kalman std / range, clipped to 0.2; 0 on observed pixels). Residual = DRUNet(x, s) − x; only missing pixels are replaced. Every fold asserts its initial state hash equals the pretrained hash (`ebafe4af…`). Fine-tune: Train_k only, 128² crops, L1(missing) + 0.1·radial-PSD + 1.0·gradient loss, AdamW 1e-4 with cosine decay, no early stopping and no test-based selection. Budget = min(epochs, 900 s per fold), measured after a 30-step warm-up.
- **FWSP (CPU, per image):** hold out every 4th mostly-observed row inside `~mask` as `cal`, rerun Stage 1 + DRUNet with `mask | cal`, fit Δw on the readout conv `m_tail` (64→1, 3×3, 576 weights): `Δw = P u, u = (P HᵀH P + λI)⁻¹ P Hᵀ r`, iterated 1–3 times. λ = 1e-2 · trace/576. `P` projects onto the null space of the fold's TRAIN readout-feature covariance (eigenvalues < 1e-3 · max; AlphaEdit-style retention protection). Do-no-harm gate: 2-way row split of `cal`; Δw is kept only if both withheld halves improve. Δw is applied functionally with `F.conv2d`; the module is never changed. All FWSP constants were fixed before any run.
- **FWSP source caveat:** only the abstract of arXiv:2611.34612v4 was read ("retention-protected analytic weight-space optimization", compared against AlphaEdit). The projector above is my AlphaEdit-style reading, not the paper's exact algorithm.

## Smoke evidence (Colab T4, 10 training steps, 3 test images × 5 masks per fold)
| Check | Fold 0 | Fold 1 |
|---|---|---|
| NaN-poisoning max_diff (Stage 1, DRUNet, FWSP 1/2/3; masked pixels set to NaN) | 0.0 (2 cases) | 0.0 (2 cases, 32,768 and 30,000 NaN pixels) |
| Outputs finite with NaN input | yes | yes |
| Readout reset checks passed | 15 / 15 | 15 / 15 |
| Model state hash after eval == after training | yes | yes |
| GPU forward vs CPU functional readout, max abs diff (normalised units) | 4.8e-7 | 5.4e-7 |
| Null-space dimension (of 576) | 568 | 565 |
| FWSP gate accepts (step 1 / 2 / 3, of 15 cases) | 0 / 0 / 0 | 1 / 0 / 0 |
| Median Stage-1 ms (CPU) | 111.5 | 95.5 |
| Median 2 DRUNet forwards ms (T4, fp32 deterministic) | 128.6 | 138.8 |
| Median FWSP ms, 1 step / 3 steps (2-CPU VM) | 337.6 / 401.3 | 364.9 / 396.6 |

## Known issues found during the attempts
- On T4 the smoke run trained in emulated bf16 (`torch.cuda.is_bf16_supported()` returns True on sm_75), at about 2 s/step. Fixed: bf16 only on compute capability ≥ 8, otherwise fp16 + GradScaler.
- `run_colab.sh` poll: `perl alarm` kills `uvx` but not its Python child, so one hung `colab exec` stalled polling for about 30 min. For a local GPU, run `colab_drunet_fwsp_k3.py` directly.

## Run elsewhere (one local GPU, e.g. RTX 3090)
```
python prepare_k3_pack.py --data-dir <Images/> --out-manifest k3_split_manifest.json --out-pack k3_pack.npz
python colab_drunet_fwsp_k3.py --pack k3_pack.npz --scar <starter_kit/scar.py> --out out_k3 --epochs 15 --fold-train-budget-s 1e9
```
Outputs: `out_k3/fold_k/{metrics,timing,nan_test,summary}_fold_k.json`, FP16 weights per fold, `summary_all.json`.
Needs `deepinv==0.5.0`, torch, scipy, scikit-image, and internet for the one-time `drunet_gray.pth` download.
