# Reproduction protocol

## Frozen models and numerical execution

SAM 3 uses the original `sam3.pt` checkpoint and a 1008-pixel processor. The source snapshot is `Funny0101/ReA-OVCD@b94d52cb10a2a0acf9c4a9ee015cceee8fed25d7`; only its unmodified `sam3/` package is imported. Source fetching is separate from this repository and the checkpoint remains subject to Meta's terms.

DINOv3 is the timm **ViT-L/16 SAT-493M** model. It receives native-resolution RGB pixels normalized with mean `(0.430, 0.411, 0.296)` and standard deviation `(0.213, 0.156, 0.143)`. We extract block 24 features before the final layer normalization, with 1024 channels and stride 16. DINO forward computation uses FP16 and output arithmetic uses FP32.

The released implementation explicitly preserves the numerical settings recovered from the original experiment execution:

- SAM forwards use BF16. Candidate text embeddings use FP32; semantic text embeddings are computed inside BF16 autocast.
- The pinned SAM source enables TF32 on Ampere GPUs at import. The release sets this effective SAM setting explicitly. DINO and the DCTV backend use TF32 disabled.
- LEVIR DINO forwards use batches of 16 images: eight first-date images followed by the corresponding eight second-date images. The other datasets use sequential native-image forwards.
- LEVIR/WHU semantic responses reproduce the original native-logit replay outside autocast. S2Looking/SECOND use the original response arithmetic inside autocast. This preserves the recorded frontend values rather than replacing them with superficially equivalent interpolation operations.
- Shared-mask feature pooling runs on CPU in FP32, in chunks of 32 masks. Chunking does not limit the number of candidates.
- Scores are quantized with `round(255*S)` and stored as uint8 before thresholding. The threshold comparison is inclusive (`>=`).

The tested reference platform is Windows with Python 3.10.20, PyTorch 2.5.1+cu124, torchvision 0.20.1+cu124 and RTX 3090. The source is portable Python, but complete fresh-environment Linux validation is not claimed. Numerical changes in PyTorch, timm, GPU kernels or precision can alter boundary pixels; keep the pinned environment for the closest reproduction.

## CSTF

| Setting | Value |
|---|---|
| Candidate instance confidence | Strictly greater than 0.30 |
| Candidate minimum area | 20 pixels |
| Candidate duplicate suppression | Mask IoU ≥ 0.85 |
| Semantic instance confidence | Strictly greater than 0.20, in native SAM score dtype |
| Reference-response floor | 0.30 |
| Visual cosine-distance scale | 0.20 |
| Fusion | Square root of visual evidence × semantic transition |
| GHT prior strength | 10 |
| Final cleanup | One 3 × 3 cross opening; retain 4-connected components of area ≥ 192 |

Candidates from both dates share the same spatial support for feature pooling. They are sorted by area and duplicate-suppressed. The geometric mean combines the projected visual distance with the maximum of appearance and disappearance support. Both the query vocabulary and its ordered synonyms are fixed in `configs/queries.json`.

The threshold is estimated separately for each query from the nonzero uint8 score histogram of the complete input cohort. No validation/test labels are read to compute it. `docs/expected_cutoffs.json` contains thresholds from the paper runs for diagnostics; inference recomputes them and does not substitute those constants.

## DCTV on SECOND

The six foreground queries plus background produce 49 ordered candidate states. These dimensions belong to the provided SECOND reproduction configuration.

| Setting | Value |
|---|---|
| Endpoint semantic instance confidence | 0.40 |
| Background response floor / numerical floor | 0.30 / 1e-6 |
| Anchor purity | ≥ 0.75 |
| Top-two probability ratio | ≥ 1.50 |
| Anchor strength, foreground / background | ≥ 0.40 / ≥ 0.30 |
| Local anchors | Up to 32 per class and date |
| Local query exclusion | Chebyshev radius 1, both dates |
| Local neighbors per class | 3 |
| Local evidence temperature / clipping | 0.07 / [−2, 2] |
| Cohort reservoir | Up to 1,024 candidates per class |
| Reservoir entries per image, date, class | Up to 8 |
| Final cohort references | Up to 128 per class; 896 in the paper run |
| Isotropic covariance shrinkage | 0.10 |
| Change-coupling weight | 0.50 |
| Direction weight | 1.00 |
| Change prior penalty | ln(2) |
| Exact best-state tie | Select the highest-scoring unchanged state |

Local calibration selects confident anchors from the paired input and retrieves class support with spatial exclusion. The cohort reference bank is built deterministically from the unlabeled inputs using SHA-256 ordering and feature-diversity selection. For each pair, **all reference vectors originating from that pair, at either date, are excluded** before class means and regularized within-class covariance are fitted.

The direction term is `0.5*delta.T*P*d - 0.25*d.T*P*d`, where `P` is the inverse regularized within-class covariance in class-contrast space. It is added to calibrated endpoint potentials, the bounded threshold-relative change term, and the change prior. Per-query masks are derived from the selected endpoints by XOR and then receive the same cleanup as the single-query branch.

These operations are transductive batch inference, not task-specific gradient training. All source images are available before calibration and reference construction. A small arbitrary subset can lack sufficient class references; the paper command deliberately uses the complete SECOND cohort.

## Evaluation

1. Finish all predictions and record their hashes.
2. Open ground truth only in `evaluate`.
3. Sum TP/FP/FN/TN over all test images for each query.
4. Compute precision, recall, F1 and IoU from those sums.
5. For SECOND, report the unweighted average of the six category metrics.

No per-image averaging, tiling of S2Looking/SECOND, resizing, alternative SECOND split, or OR-based SECOND mask conversion is used.
