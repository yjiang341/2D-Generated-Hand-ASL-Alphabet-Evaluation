# Four-stage original-versus-generated evaluation

The classifier checkpoint was chosen using validation and then frozen. The following stages reuse that checkpoint and saved image identities. `scripts/main.py` dispatches all stages; `scripts/config.py` contains their default paths. No generated-image result is used to retrain the classifier.

```text
1. Train on the A-Z train split; choose the checkpoint on validation.
2. Evaluate that frozen classifier on original test JPGs.
3. Select one fixed test reference per letter; generate the remaining test poses.
4. Evaluate successful raw generated PNGs with the same frozen classifier.
5. Pair original and generated predictions by sample_id and compare metrics.
```

The numbering above includes training as preparation; the project's four named evaluation phases start with frozen original-test evaluation and end with paired comparison.

## Fixed data and denominators

The classifier split used 2,000 images per letter and 70/15/15 train/validation/test fractions. This gave 7,800 original test images, including 26 images reserved for generation references. A later brighter-reference run reallocated the 26 reference roles inside the same saved test identities, leaving 7,774 targets. MediaPipe failed to prepare 2,063 targets, and FoundHand generated 5,711 raw RGB images. Those 5,711 successful identities are the denominator for original-versus-generated paired accuracy. Failures are reported separately rather than counted as wrong classifier predictions.

| Saved result | Original images | Generated images |
| --- | ---: | ---: |
| Paired cases | 5,711 | 5,711 |
| Correct classifier predictions | 5,711 | 5,309 |
| Incorrect classifier predictions | 0 | 402 |
| Accuracy | 100.00% | 92.96% |

The paired accuracy difference is 7.04 percentage points. The generated labels are inherited from their original source images; the new visible hand signs were not independently relabeled by an ASL expert. The original test split and generated images also come from a similar source domain, so these metrics do not establish performance across new people or cameras.

## Commands

```powershell
.\.venv\Scripts\python.exe -m scripts.main --task classifier --stage evaluate
.\.venv\Scripts\python.exe -m scripts.main --task generated-test
.\.venv\Scripts\python.exe -m scripts.main --task classifier --stage evaluate-generated
.\.venv\Scripts\python.exe -m scripts.main --task classifier --stage compare-paired
```

The generation stage records references, targets, successes, failures, and asset hashes. Generated-image evaluation resolves the current raw PNG location and checks saved identities and checkpoint provenance. Pairing reads saved original and generated predictions without running either model again. `sample_id` is the join key; missing, duplicate, or inconsistent records are errors, not silently dropped rows.

Detailed local output under `output/` and datasets under `dataset/` are excluded from GitHub. The [classifier guide](../classifier/CLASSIFIER.md), [generation guide](../generation/GENERATED_TEST.md), [generated evaluation](GENERATED_EVALUATION.md), and [paired evaluation](PAIRED_EVALUATION.md) describe each part. Compact English student reports in `output/pdf/` summarize later error investigations.
