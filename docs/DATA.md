# Data preparation

Download the datasets from their providers. This repository distributes only split identifiers and crop metadata, not imagery or annotations.

## LEVIR-CD

Download the original LEVIR-CD test split from the [official dataset page](https://justchenhao.github.io/LEVIR/), not LEVIR-CD+. Set `--data-root` to the directory containing:

```text
A/test_1.png ...
B/test_1.png ...
label/test_1.png ...
```

The 128 original 1024 × 1024 test pairs are read as 16 non-overlapping 256 × 256 crops per pair. No resampling is performed. Crop numbers 1–16 are row-major; all 2,048 crop IDs and coordinates are in `splits/levir.json`. The inference order follows that manifest, including the original lexicographic ordering.

## WHU-CD

On the [WHU dataset page](https://gpcv.whu.edu.cn/data/building_dataset.html), download **Building change detection dataset add.zip**. Use the change-detection archive, not the single-date building-extraction dataset. Set `--data-root` to its `1. The two-period image data` directory:

```text
2012/splited_images/test/image/0_0.tif ... 0_689.tif
2016/splited_images/test/image/0_0.tif ... 0_689.tif
change_label/test/change_label.tif
```

We use the 690 supplied test tiles at 512 × 512. The test label raster has height 15,354 and width 11,265. For tile `0_n`, `row=n//23`, `col=n%23`; its label crop starts at `x=min(col*512,11265-512)` and `y=min(row*512,15354-512)`. Edge windows shift inward. The exact coordinates are included in `splits/whu.json`; no padding or proportional remapping is used.

## S2Looking

Download the official test split from [S2Looking](https://github.com/S2Looking/Dataset). Set `--data-root` to its `test` directory:

```text
Image1/1008.png ...
Image2/1008.png ...
label1/1008.png ...
label2/1008.png ...
```

Use all 1,000 pairs at their original 1024 × 1024 size. The binary ground truth is the union of new-building and demolished-building labels. A precombined `label/<id>.png` directory is also supported. No 256-pixel subdivision is used on this benchmark.

## SECOND

Download the dataset from the [official SECOND page](https://captain-whu.github.io/SCD/). Extract the **SECOND_total_test.zip** test package. Set `--data-root` to the directory containing:

```text
im1/00004.png ...
im2/00004.png ...
label1/00004.png ...
label2/00004.png ...
```

The paper uses **1,694 test pairs**, not the alternative 593-pair split. `splits/second.json` fixes membership and order. Images remain at native 512 × 512.

Evaluation accepts either original RGB labels or gray index labels using this mapping:

| Index | Query/category | RGB |
|---:|---|---|
| 0 | Background / unchanged annotation | 255, 255, 255 |
| 1 | Water | 0, 0, 255 |
| 2 | Non-vegetated surface | 128, 128, 128 |
| 3 | Low vegetation | 0, 128, 0 |
| 4 | Tree | 0, 255, 0 |
| 5 | Building | 128, 0, 0 |
| 6 | Sports field (`playground` in filenames) | 255, 0, 0 |

For each query `q`, ground truth is `(label1 == q) XOR (label2 == q)`. Do not replace XOR with OR. A conversion from category `i` to `j` belongs to both involved query masks; the six binary masks are not an exclusive semantic map. Labels are used only by the separate evaluation command.

## Checking your download

Run `python -m star_ovcd prepare --dataset <name> --data-root <root>`. It checks all manifest image files and their crop/native dimensions without opening annotations. Inference records SHA-256 hashes of the actual image files in `protocol.json` for reproducible resumes.

The supplied manifests intentionally define complete benchmark cohorts. Subsetting them changes the unlabeled threshold statistics and, for SECOND, the reference bank; such runs do not reproduce the paper protocol.
