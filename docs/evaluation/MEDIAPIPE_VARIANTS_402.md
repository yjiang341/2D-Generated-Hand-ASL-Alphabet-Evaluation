# MediaPipe alternatives on the 402 generated-image errors

Date: 2026-11-21. This experiment reran the **same 402 frozen-test original JPG identities** whose previous FoundHand outputs were misclassified. The original images, per-letter reference assets, FoundHand checkpoint, 25 sampling steps, CFG, diffusion seed, and frozen ResNet18 checkpoint stayed fixed. Only the pixels or confidence thresholds supplied to MediaPipe IMAGE detection changed. The original JPGs were not replaced by enhanced images in the classifier truth set.

The [plain-English nine-slide PDF](../../output/pdf/mediapipe_variants_402_student_report.pdf) presents the three results and twelve examples. Each example shows original truth, truth with the new keypoints, the old generated image, and the new generated image.

MediaPipe IMAGE mode has no diffusion-style seed. Its configured detector and hand-presence thresholds default to 0.50. The earlier repeat with unchanged MediaPipe settings produced 402/402 identical keypoints and generated images, with 0 recovered classifications. Here each alternative was specified in advance and evaluated separately; the classifier result was not used to pick a different detector per image.

| Detector input / setting | Valid keypoints | Changed keypoints | Detection failures | Classified new images | Old errors corrected | Corrected / 402 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Thresholds 0.30 / 0.30, original pixels | 385 | 371 | 17 | 385 | 42 | 10.4% |
| Gamma 0.55 brightness, thresholds 0.50 / 0.50 | 371 | 371 | 31 | 371 | 139 | 34.6% |
| LAB-L CLAHE clip limit 3.0, thresholds 0.50 / 0.50 | 261 | 261 | 141 | 261 | 86 | 21.4% |

For threshold lowering, 14 keypoint sets remained exactly equal and their regenerated images were pixel-identical. In the gamma arm, 17 failures were below the existing handedness score gate, 12 had no usable hand detection, and 2 crossed the existing image-boundary gate. In the CLAHE arm, 125 of 141 failures had no usable hand detection. Detection failures count against the 402 selected cases; they are never counted as recovered. No generated image was masked or edited after FoundHand.

The gamma arm recovered the most selected errors, especially D (23/28 valid), but this is **not a new full-test accuracy**. The 402 were selected because the old generated image was wrong. Previously correct generated examples were not rerun, so any new losses on those examples are unknown. Better classifier predictions do not independently prove that the landmarks are anatomically more accurate or that FoundHand is blameless. Reviewing landmarks and hand shapes in a small blinded sample, then testing a fixed gamma policy on the full paired test set, would be needed before a general detector change.

The combined summary, source manifest, per-case results (`case_results.json`), pose assets, generated images, and comparison triplets remain in the local run at `output/keypoint_investigations/20261121_154648_626927_mediapipe_variants_402/`. The prior unchanged-setting repeat is local at `output/keypoint_investigations/20261121_132235_669054_mediapipe_rerun_402/`. Detailed runs are excluded from GitHub.

Reproduce through `python -m scripts.main --task classifier --stage rerun-variants`. To resume an interrupted run, pass `--variant-run-dir` with that run directory. Detector alternatives live in `scripts/config.py` under `KEYPOINT_VARIANTS`; the code is in `scripts/keypoint_rerun/`.
