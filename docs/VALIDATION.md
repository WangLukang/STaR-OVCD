# Release validation

## Scope

The README result table and [`paper_results.json`](paper_results.json) record the original complete experiments: 2,048 LEVIR-CD crops, 690 WHU-CD pairs, 1,000 S2Looking pairs and 1,694 SECOND pairs. This standalone package was extracted from the corresponding final implementation and checked against saved experimental evidence.

A fresh full-cohort run of every benchmark with the standalone package has **not** been completed as part of release preparation. The checks below establish sampled numerical parity and executable workflow coverage; they do not substitute for that full rerun.

## Numerical parity

On the reference Windows / RTX 3090 environment, the following samples were checked against the frozen paper artifacts:

| Dataset | Sample IDs | Checks |
|---|---|---|
| LEVIR-CD | `test_100_10`, `test_9_9` | Candidate masks and scores, semantic responses, DINO features and CSTF uint8 scores |
| WHU-CD | `0_0`, `0_689` | Candidate masks and scores, semantic responses, DINO features and CSTF uint8 scores |
| S2Looking | `1008`, `992` | Candidate masks and scores, semantic responses, DINO features and CSTF uint8 scores |
| SECOND | `00004`, `13874` | Six query score maps, endpoint semantic responses and final DCTV prediction bits |

All listed comparisons were exact: zero differing score/prediction pixels and zero maximum feature/response error where those arrays were compared. SECOND's sampled decoder check used the original frozen 896-reference bank; it did not rebuild that bank from the entire cohort. The release inference command builds its own bank from the downloaded images.

All four complete input manifests were also checked against their original images and native/crop dimensions without opening labels.

## Workflow checks

An eight-pair LEVIR-CD smoke run exercised the public implementation's extraction, histogram calibration, decoding, PNG writing, prediction freeze verification and separate evaluation. Resuming the completed extraction produced identical predictions and evaluation results. Its small-cohort metrics are intentionally not reported as benchmark results.

The fixed upstream SAM revision was downloaded using `tools/setup_sam.py`, and the eight-pair workflow and resume check also passed with this fresh source checkout. No locally modified SAM modules are included in this release. Both checkpoint SHA-256 hashes were checked against the official Hugging Face file metadata; the download commands pin the matching repository revisions.

## Tests readers can run

```bash
python -m unittest discover -s tests -v
```

The tests cover support exchange and temporal reversal, inclusive thresholding and connected-component cleanup, query XOR and state ties, current-pair reference exclusion, direction-score transpose under temporal reversal, reference-bank order invariance, split membership, SECOND color conversion, and rejection of incomplete predictions before reading labels.

`tests/histogram_fixtures.json` contains the original nine full-cohort histograms (three building datasets and six SECOND queries). The released threshold implementation reproduces all nine selected cutoffs. These fixtures are for diagnostics; inference estimates histograms from its own generated scores.

Keep the checkpoint hashes, source revision, dependency versions, input split and numerical settings in [REPRODUCIBILITY.md](REPRODUCIBILITY.md) when comparing with the paper.
