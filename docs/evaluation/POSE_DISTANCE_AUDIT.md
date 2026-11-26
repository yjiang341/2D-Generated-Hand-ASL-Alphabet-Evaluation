# Saved-keypoint cosine-distance and 5-NN audit

The audit read previously saved MediaPipe 2D landmarks and frozen-classifier results. It did not run MediaPipe, FoundHand, MobileSAM, or ResNet18 again. The goal was to ask whether the keypoints that **led to a wrong generated-image classification** differ from keypoints that led to a correct classification for the same intended letter. These are input-photo landmarks; no new landmarks were extracted from generated PNGs.

## Method in brief

For one hand, points 0 (wrist), 2 (thumb base), and 17 (pinky base) align translation, rotation, reflection, and palm scale. The distance feature still uses all 21 hand landmarks, so other fingers remain part of the comparison. Each image is compared only with the same intended A-Z letter and MediaPipe hand side. The image itself and numbered files within +/-50 are excluded from its neighbor pool as a rough guard against nearly repeated captures.

The cosine-distance score is the mean distance to the five nearest **correctly classified generated cases**. Separately, 5-NN error risk is the fraction of incorrect generated classifications among the five closest eligible cases. The 5-NN analysis predicts an error outcome, not the A-Z gesture letter. Euclidean distance was also checked as a sensitivity measure. No independent hand-keypoint truth labels were available.

## Saved results

| Item | Count or value |
| --- | ---: |
| Original/generated pairs | 5,711 |
| Generated classifier errors | 402 |
| Single-hand poses that could be aligned | 5,700 |
| Poses with enough independent and correct neighbors | 5,612 |
| Right-hand per-letter mean AUC: cosine distance | 0.747 |
| Right-hand per-letter mean AUC: 5-NN error risk | 0.606 |

An AUC of 0.5 is chance ranking and 1.0 is perfect ranking; these values are **not classifier accuracy** or percentages of errors caused by MediaPipe. The averages cover 24 right-hand letters with both correct and wrong outcomes. Restricting to the 14 letters with at least five errors gave distance AUC 0.727 and 5-NN AUC 0.657.

For four common confusion directions, the median wrong-case distance divided by the same-letter correct-case median was: D->O **3.70x**, X->S **1.40x**, T->A **1.03x**, and V->W **0.99x**. That supports a stronger pose association for D->O, a moderate one for X->S, and little whole-pose distance separation for T->A or V->W. The full selected error counts and scored counts differ when a case lacked enough eligible neighbors.

The [10-page plain-English PDF](../../output/pdf/pose_distance_20261121_104457_583452_student_report.pdf) explains the method and shows four wrong-versus-correct visual comparisons. A local gallery selected up to 20 error/correct neighbor pairs per letter (235 total) for closer review; that number is a display limit, whereas `k=5` is the neighbor count in the distance method. The gallery (PNG sheets, `--stage review-pairs`) and the full per-image evidence remain local and are excluded from GitHub. That evidence is in `sample_scores.json`, `nearest_correct_pairs.json` and `excluded_cases.json`; per-letter/transition metrics live in `analysis_summary.json`. Rerunning `--stage analyze-keypoints` writes a full 14-page technical PDF from the current data.

## What this can and cannot show

The distance scores find an association between saved input pose geometry and the classifier's generated-image outcome. They cannot say whether MediaPipe placed a finger incorrectly, whether FoundHand distorted a correct pose, or whether the classifier reacted to a generated-image domain shift. The anchor points themselves can be wrong, some left-hand pools are small, and numeric filename distance is only an approximate near-duplicate guard. The generated images inherit target labels from original photos and have not all been manually relabeled.
