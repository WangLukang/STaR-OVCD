# STaR-OVCD

**Semantic Transition and Directional Reasoning for Open-Vocabulary Remote Sensing Change Detection**

Lukang Wang, Tairan Liu, Xu Gao, Siyu Chen, Lin Sun, and Wenzhong Shi

STaR-OVCD uses frozen SAM 3 and satellite-pretrained DINOv3 without task-specific training. Continuous Semantic Transition Fusion (CSTF) combines object-level visual change with pixel-level semantic transitions. Direction-aware Class Transition Verification (DCTV) jointly decodes multiple queries using endpoint semantics and directed feature displacement.

This repository contains the paper's inference and evaluation implementation. Download the pretrained weights and public datasets; no private feature cache, fitted task checkpoint or training labels are required.

## Paper results

| Dataset | Test pairs | Input size | Inference | F1 (%) | IoU (%) |
|---|---:|---:|---|---:|---:|
| LEVIR-CD | 2,048 | 256 × 256 | CSTF | 85.18 | 74.18 |
| WHU-CD | 690 | 512 × 512 | CSTF | 89.50 | 80.99 |
| S2Looking | 1,000 | 1,024 × 1,024 | CSTF | 57.17 | 40.03 |
| SECOND | 1,694 | 512 × 512 | CSTF + DCTV | 52.40 | 36.46 |

SECOND values are the arithmetic means of the six category-wise metrics. Binary change for each query is the XOR of its two endpoint memberships. The complete test populations and crop coordinates are included in `splits/`.

## 1. Install

The reference environment is Python 3.10, PyTorch 2.5.1 with CUDA 12.4, and an NVIDIA RTX 3090 (24 GB). Use the pinned numerical dependencies for reproduction.

```bash
git clone https://github.com/WangLukang/STaR-OVCD.git
cd STaR-OVCD
conda create -n star-ovcd python=3.10 -y
conda activate star-ovcd
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python tools/setup_sam.py
python -m unittest discover -s tests -v
```

`setup_sam.py` fetches a pinned SAM 3 source snapshot from ReA-OVCD. The wrapper consumes only SAM's image model and processor; it does not run ReA's change-detection pipeline. See [environment and numerical details](docs/REPRODUCIBILITY.md).

## 2. Download the two pretrained weights

| Model | Download | Local filename |
|---|---|---|
| SAM 3 | [Meta's SAM 3 model page](https://huggingface.co/facebook/sam3) | `weights/sam3.pt` |
| DINOv3 ViT-L/16, SAT-493M | [timm satellite model](https://huggingface.co/timm/vit_large_patch16_dinov3.sat493m) | `weights/model.safetensors` |

For SAM 3, request access and accept the model provider's terms on its model page. Download **`sam3.pt`**, not a Transformers-converted checkpoint. For DINOv3, download **`model.safetensors`** from the linked timm model. The ordinary image-pretrained DINOv3 weights are not interchangeable with SAT-493M.

After receiving access, the Hugging Face CLI can download both files:

```bash
hf auth login
hf download facebook/sam3 sam3.pt --revision 3c879f39826c281e95690f02c7821c4de09afae7 --local-dir weights
hf download timm/vit_large_patch16_dinov3.sat493m model.safetensors --revision ce148bd5ed3de1eb75ebdccafcb2c280bb3e8f7c --local-dir weights
```

Inference verifies both SHA-256 hashes against `configs/checkpoints.json`. Weights retain their providers' licenses and are not stored in this repository.

## 3. Download and arrange the data

Follow [DATA.md](docs/DATA.md), which provides official links, exact root-directory layouts, the LEVIR crop convention, WHU boundary crops and SECOND label conversion. `--data-root` points to the dataset-specific directory described there.

Validate the input images without reading labels:

```bash
python -m star_ovcd prepare --dataset levir --data-root /path/to/LEVIR/test
```

Replace `levir` with `whu`, `s2looking`, or `second` and use the corresponding root. On Windows, quote paths containing spaces.

## 4. Run inference

```bash
python -m star_ovcd infer --dataset levir --data-root /path/to/LEVIR/test --sam-source third_party/ReA-OVCD --sam-checkpoint weights/sam3.pt --dino-checkpoint weights/model.safetensors --output runs/levir
```

Use the same command with the other dataset name and data root:

```bash
python -m star_ovcd infer --dataset whu --data-root "/path/to/1. The two-period image data" --sam-source third_party/ReA-OVCD --sam-checkpoint weights/sam3.pt --dino-checkpoint weights/model.safetensors --output runs/whu
python -m star_ovcd infer --dataset s2looking --data-root /path/to/S2Looking/test --sam-source third_party/ReA-OVCD --sam-checkpoint weights/sam3.pt --dino-checkpoint weights/model.safetensors --output runs/s2looking
python -m star_ovcd infer --dataset second --data-root /path/to/SECOND_total_test --sam-source third_party/ReA-OVCD --sam-checkpoint weights/sam3.pt --dino-checkpoint weights/model.safetensors --output runs/second
```

The commands process the full specified test cohort. They extract evidence, estimate query thresholds from unlabeled score histograms, and save 0/255 PNG predictions. SECOND additionally constructs its unlabeled reference bank and applies image-pair exclusion in DCTV. It saves one binary change mask per query; masks for different queries may overlap.

Interrupted extraction resumes from completed per-image cache files when the same command is rerun. Inputs, weights, code and package versions must match the existing run. Use a fresh output directory after changing them.

Main outputs:

```text
runs/<dataset>/
  protocol.json           # input hashes, weights, versions and query configuration
  cache/                  # generated intermediate evidence
  calibration.json       # unlabeled histograms and selected thresholds
  reference_bank.npz      # SECOND only; generated from the input cohort
  predictions/<query>/    # final native-size binary PNG masks
  prediction_freeze.json # hashes of the complete prediction set
  run_summary.json
```

Allow roughly 30 GB of free output storage for SECOND's lossless intermediate evidence. Cache storage avoids another backbone pass. Ground truth is not opened by inference.

## 5. Evaluate

```bash
python -m star_ovcd evaluate --dataset levir --data-root /path/to/LEVIR/test --output runs/levir
```

Change the dataset and root for the remaining benchmarks. Evaluation first verifies the frozen prediction files, then reads labels and writes `results.json` with TP/FP/FN/TN, precision, recall, F1 and IoU for every query. Each metric uses counts accumulated over the complete test cohort; SECOND then averages the six category metrics.

## Implementation and verification

- [`cstf.py`](star_ovcd/cstf.py): shared-mask pooling, semantic support exchange, continuous fusion and cleanup.
- [`dctv.py`](star_ovcd/dctv.py): local anchors, reference selection, regularized class geometry and joint-state decoding.
- [`frontend.py`](star_ovcd/frontend.py): pinned SAM/DINO extraction and arithmetic settings.
- [`threshold.py`](star_ovcd/threshold.py): label-free generalized histogram thresholding.
- [Reproduction protocol and parameters](docs/REPRODUCIBILITY.md).
- [Release validation](docs/VALIDATION.md).

The result table above records the paper experiments. The validation document distinguishes original full-cohort results from the checks performed on this standalone release.

## Acknowledgements and license

We thank the authors of [SAM 3](https://github.com/facebookresearch/sam3), [DINOv3](https://github.com/facebookresearch/dinov3), [timm](https://github.com/huggingface/pytorch-image-models), [ReA-OVCD](https://github.com/Funny0101/ReA-OVCD), [SegEarth-OV3](https://github.com/earth-insights/SegEarth-OV-3) and [GHT](https://github.com/jonbarron/hist_thresh), and the dataset providers.

The code in this repository is provided under Apache-2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE). Third-party models, source packages and datasets retain their own terms. See [CITATION.cff](CITATION.cff) for the manuscript title and authors.

