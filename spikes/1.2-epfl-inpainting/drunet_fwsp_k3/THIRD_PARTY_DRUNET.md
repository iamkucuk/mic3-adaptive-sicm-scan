# Third-party components used by the DRUNet Stage-2 + FWSP K=3 experiment

Scope: only the components added by `drunet_fwsp_k3/`. Dataset, starter kit, torch, numpy, scipy, scikit-image, tifffile and Pillow are already recorded in the root `THIRD_PARTY.md`. No third-party source code or weights are vendored in this folder: `deepinv` is installed with pip, and the weights are downloaded at run time.

Licenses were checked on 2026-12-15 against the sources listed in each row. The wording quoted is what those sources show.

| Component | Version / file | License (as observed) | Where it was checked | Integration |
|---|---|---|---|---|
| **deepinv** (DeepInverse library; provides the `DRUNet` class) | `deepinv==0.5.0` (PyPI wheel) | **BSD-3-Clause**: wheel `METADATA` says `License: BSD-3-Clause`; bundled `LICENSE` starts "BSD 3-Clause License / Copyright (c) 2023, deepinv". GitHub reports SPDX `BSD-3-Clause` for `deepinv/deepinv` | `deepinv-0.5.0.dist-info/METADATA` and `licenses/LICENSE` in the installed wheel; `https://github.com/deepinv/deepinv/blob/main/LICENSE` | `pip install deepinv==0.5.0`; only `deepinv.models.DRUNet` is used |
| **DRUNet grayscale weights** | `drunet_gray.pth` from Hugging Face repo `deepinv/drunet` (repo revision `7e079a6800958ae777b48e41fc1202a2ee21ecbe`, last modified 2024-04-23), 130,569,961 bytes, SHA-256 `e27fb29456732c604c8ee3ac3e92ecadd2a7a4e36a8be675e92ebbf93a240de4` | **BSD-3-Clause**: the model card front matter is `license: bsd-3-clause`; the Hub API tags the repo `license:bsd-3-clause` | `https://huggingface.co/deepinv/drunet` (README front matter and `https://huggingface.co/api/models/deepinv/drunet`) | Downloaded once at run time from `https://huggingface.co/deepinv/drunet/resolve/main/drunet_gray.pth`; SHA-256 recorded in `k3_results.json` (`header.drunet_sha256`) |
| **DPIR** (upstream origin of the `drunet_gray.pth` weights and the DRUNet architecture) | Kai Zhang et al., *Plug-and-Play Image Restoration with Deep Denoiser Prior* | **MIT License**: "Copyright (c) 2020 Kai Zhang"; GitHub reports SPDX `MIT` | `https://github.com/cszn/DPIR/blob/master/LICENSE` | Not used directly; listed for attribution of the weights' origin |

## Hash verification
The Hugging Face Hub lists the Git LFS object id of `drunet_gray.pth` as `e27fb29456732c604c8ee3ac3e92ecadd2a7a4e36a8be675e92ebbf93a240de4`. That is the same SHA-256 the run computed on the downloaded file. Every fold asserted that its initial model state hash equals the state loaded from this file.

## Notes
- **Origin of `drunet_gray.pth`:** the deepinv documentation (`docs/source/user_guide/reconstruction/pretrained-models.rst`) lists `drunet_gray.pth` as "Alternative weights from DPIR, trained on noise levels in [0, 50]/255". This identifies the file as the DPIR weights re-hosted by deepinv.
- **Two licenses:** the Hugging Face re-host is labelled BSD-3-Clause, and the DPIR code repository is MIT. Both are permissive. Attribution to both deepinv and DPIR (Zhang et al.) is kept here.
- **Training data not verified:** the DPIR README does not state the training datasets. The claim in `RESULTS_K3.md` that the weights were trained on natural images is from memory and was not checked against the DPIR paper.
- **Non-commercial component not used:** the deepinv `NOTICE` file lists one component under a non-commercial license, PromptIR (`deepinv/models/promptir/`). This experiment does not import or use PromptIR.
- **Fold weights not distributed:** the fine-tuned fold weights (derived from `drunet_gray.pth`) are not committed. Their SHA-256 values are listed in `RESULTS_K3.md`.

## Citations
- DPIR / DRUNet: K. Zhang, Y. Li, W. Zuo, L. Zhang, L. Van Gool, R. Timofte, "Plug-and-Play Image Restoration with Deep Denoiser Prior", IEEE TPAMI 44(10):6360–6376, 2021 (citation as given in the DPIR README).
- DeepInverse: the deepinv project, `https://github.com/deepinv/deepinv` (BSD-3-Clause).
