# Headline Author-Network Checkpoint Manifest (A0 & A1) — Track 1.2

> Committed checkpoint manifest, live CPU replay command, and exact training rebuild commands for the routed PVS + author-network headline (`pvs_rows__ayar_paper_a1_routed_bih`, flip-trained A1) and no-flip control (`pvs_rows__ayar_paper_routed_bih`, A0). All numbers are `development` (0 blind server looks; see `BLIND_LOOKS.md`).

## 1. Storage Location & Size Disclosure

The 6 fp32 PyTorch fold checkpoints (`3,872,769` parameters each; 3 sequence-disjoint K=3 folds for A0 and 3 folds for A1; `15.5 MB` per file, **`92,990,028` bytes / `88.68 MiB`** total) are committed directly in this repository under `spikes/1.2-epfl-inpainting/side_102_pvs_vs_ayar/{a0,a1}/` and pinned below by exact byte size, file SHA-256, and `state_dict` SHA-256 matching `results_routed_a1/routed_a1_run_meta.json`. The exact file SHA-256 hashes are also committed in [`WEIGHTS_SHA256SUMS`](WEIGHTS_SHA256SUMS) and verified against the committed `.pt` files and `results_routed_a1/routed_a1_run_meta.json` by both `pvs_hw/replay_pvs_hw.py` and `side_102_pvs_vs_ayar/replay_routed_a1.py`.

### Live CPU Weight-Loading Spot-Check (No External Data Required)
```bash
python3 spikes/1.2-epfl-inpainting/side_102_pvs_vs_ayar/replay_routed_a1.py --live
```
Verifies all 6 committed checkpoints' file and `state_dict` SHA-256 hashes, loads `a0/ayar_faithful_paper_fold_0.pt` and `a1/ayar_faithful_paper_fold_0.pt` on CPU, runs the exact two-stage routed filler (`MAX_RUN = 3`) on committed sample sequence `seq_2020_06_04` (`t=0..15`, 16 frames × 2 budgets × 2 arms = 64 frame-runs), and asserts every per-frame logged metric against `results_routed_a1/routed_a1_primary_per_frame.csv.gz`.

## 2. Pinned Checkpoints (6 Files, `92,990,028` Bytes Total)

| Arm | Fold | Filename | Size (bytes) | Steps | Aug | File SHA-256 | `state_dict` SHA-256 | Init Hash |
|---|---:|---|---:|---:|---|---|---|---|
| **A0** (`ayar2025_pcnn_paper`) | 0 | `a0/ayar_faithful_paper_fold_0.pt` | `15,498,274` | `10,449` | `none` | `853cd1b4fe69ab550fe52b03f77f2099ec896fa92969638ec62365770ad071b8` | `2c992572f9f7518a55f105b847b925c39b2dcf5ae3175f3ac8f66c1306719b35` | `f90feaf78d160474c070e0f2f53273dbf1e8181cb27fda52ec0289ff28a15aba` |
| **A0** (`ayar2025_pcnn_paper`) | 1 | `a0/ayar_faithful_paper_fold_1.pt` | `15,498,274` | `12,199` | `none` | `191e16bfea3ed37adb2ddc69f0517123e563e8533c08d9f100fa58f5bc17e1d4` | `ba67fbf7062f9bee8182de5b402486e52195cece7efa37245f39e6a38d5bf1b5` | `f90feaf78d160474c070e0f2f53273dbf1e8181cb27fda52ec0289ff28a15aba` |
| **A0** (`ayar2025_pcnn_paper`) | 2 | `a0/ayar_faithful_paper_fold_2.pt` | `15,498,274` | `11,937` | `none` | `42cb29db6803c3dc066bffe664744cde51847d0159a2671ff79cbc66f4abb424` | `06f76f61b70f3769faefb9a632dad68825452493afa07d8d587348797f286cf4` | `f90feaf78d160474c070e0f2f53273dbf1e8181cb27fda52ec0289ff28a15aba` |
| **A1** (`ayar2025_pcnn_paper_flips`) | 0 | `a1/ayar_faithful_paper_fold_0.pt` | `15,498,402` | `10,449` | `flips` | `42a626aa9584b1bcee90e6e2e62f8ca21da80177fe10af458733e364e0cebf2a` | `69d67e71a2da1d9ff7664701f2100ba21687989c1a3228f95e0edf187806afd9` | `f90feaf78d160474c070e0f2f53273dbf1e8181cb27fda52ec0289ff28a15aba` |
| **A1** (`ayar2025_pcnn_paper_flips`) | 1 | `a1/ayar_faithful_paper_fold_1.pt` | `15,498,402` | `12,199` | `flips` | `8775e7e63735c8a2b6f6f544f395ed8d44904f915b61695ac04480a4234ff4f8` | `c126f5c530d7020f0459140ecd4a0771bd3a59514aae364c382cbbe4ad89548b` | `f90feaf78d160474c070e0f2f53273dbf1e8181cb27fda52ec0289ff28a15aba` |
| **A1** (`ayar2025_pcnn_paper_flips`) | 2 | `a1/ayar_faithful_paper_fold_2.pt` | `15,498,402` | `11,937` | `flips` | `8fd5925e4328bd217355e4718a547e4b2b412cd9c5656de7e0f004d5a8abd212` | `1e477cfd756c3b20a03ef2a33a513812c4ef775a4bb0ec5824cf22bbc32b0941` | `f90feaf78d160474c070e0f2f53273dbf1e8181cb27fda52ec0289ff28a15aba` |

- **Totals:** A0 = `46,494,822` bytes (`44.34 MiB`), A1 = `46,495,206` bytes (`44.34 MiB`), combined 6 files = **`92,990,028` bytes (`88.68 MiB`)**.

## 3. Exact Rebuild Commands (From This Candidate Tree)

Prerequisites: EPFL SICM dataset from Zenodo record `24306933` (`--data-dir`), upstream organizer starter kit `KalininGroup/2026_ML_for_Microscopy` @ `1f534a2` (`--starter-kit`), and CUDA GPU (PyTorch per `spikes/1.2-epfl-inpainting/requirements.txt`). The flip-augmentation code (`--aug flips` and `--steps-per-fold`) was ported from branch `side-102-aug-flips` (`982d161`) directly into `spikes/1.2-epfl-inpainting/side_102b/ayar_faithful/train_ayar_faithful.py` with the default `--aug none` path preserved bit-for-bit.

### 3.1 Train A0 (`ayar2025_pcnn_paper`, no flips — control)
```bash
python3 -u spikes/1.2-epfl-inpainting/side_102b/ayar_faithful/train_ayar_faithful.py \
  --mode paper \
  --aug none \
  --data-dir <ZENODO_24306933_DIR> \
  --starter-kit <STARTER_KIT_1f534a2_DIR> \
  --split-manifest spikes/1.2-epfl-inpainting/drunet_fwsp_k3/k3_split_manifest.json \
  --weights-dir weights_a0 \
  --log-dir logs_a0 \
  --folds 0,1,2 \
  --steps-per-fold 0:10449,1:12199,2:11937 \
  --val-every 500 \
  --seed 102
```
*(Original A0 run used `--budget-s 1500` on an RTX 3090, completing `10,449 / 12,199 / 11,937` optimizer steps; `--steps-per-fold` reproduces the exact step counts.)*

### 3.2 Train A1 (`ayar2025_pcnn_paper_flips`, per-sample h/v flips — headline)
```bash
python3 -u spikes/1.2-epfl-inpainting/side_102b/ayar_faithful/train_ayar_faithful.py \
  --mode paper \
  --aug flips \
  --data-dir <ZENODO_24306933_DIR> \
  --starter-kit <STARTER_KIT_1f534a2_DIR> \
  --split-manifest spikes/1.2-epfl-inpainting/drunet_fwsp_k3/k3_split_manifest.json \
  --weights-dir weights_a1 \
  --log-dir logs_a1 \
  --folds 1,2,0 \
  --steps-per-fold 0:10449,1:12199,2:11937 \
  --val-every 500 \
  --seed 102
```

### 3.3 Re-Run Routed Evaluation (`pvs_rows__ayar_paper_a1_routed_bih` & A0 control)
```bash
python3 spikes/1.2-epfl-inpainting/side_102_pvs_vs_ayar/run_routed_a1.py \
  --data-dir <ZENODO_24306933_DIR> \
  --starter-kit <STARTER_KIT_1f534a2_DIR> \
  --weights-dir-a0 spikes/1.2-epfl-inpainting/side_102_pvs_vs_ayar/a0 \
  --weights-dir-a1 spikes/1.2-epfl-inpainting/side_102_pvs_vs_ayar/a1 \
  --out-dir spikes/1.2-epfl-inpainting/side_102_pvs_vs_ayar/results_routed_a1
```
