# Investigation of the generated-image accuracy drop

The frozen classifier scored 100% on the 5,711 paired original test photos but 92.96% on their successfully generated counterparts. Exactly 402 identities changed from original-correct to generated-wrong, a 7.04 percentage-point drop. This plan separates what can be observed in the saved pipeline from what would require an independent intervention.

## Evidence to keep fixed

- The original JPG and raw FoundHand PNG for every paired `sample_id`.
- The MediaPipe keypoints and heatmaps saved from the original JPG, not landmarks detected on the generated PNG.
- The fixed per-letter reference, generation settings, seed, model checkpoints, classifier predictions, and image hashes.
- The 2,063 planned targets that failed detection, reported outside the 5,711-image classifier accuracy denominator.

## Investigation order

1. **Find the error pattern.** Group the 402 by intended letter, predicted letter, confidence, and confusion direction. Common groups include D->O, T->A, X->S, and V->W.
2. **Inspect the input pose.** Place the original JPG beside its saved MediaPipe point overlay. Check missing, crossed, or displaced fingers and whether the hand was dark or near an image edge. A detector's handedness or detection-confidence score does not certify fingertip accuracy.
3. **Inspect the generated hand.** Compare original, point overlay, and raw generated RGB. A visibly changed hand shape could reflect an inaccurate input pose or a FoundHand generation defect. Do not interpret the classifier label as an independent human label.
4. **Compare against correct examples.** Match incorrect outputs with correctly classified generated outputs of the same intended letter and hand side. The [cosine-distance and 5-NN audit](POSE_DISTANCE_AUDIT.md) describes this association, while its English PDF gives visual examples.
5. **Use controlled reruns only for narrower claims.** An unchanged MediaPipe rerun of the same 402 photos produced identical keypoints and images and recovered 0 cases. Fixed alternative MediaPipe inputs changed some outcomes; see [the variant experiment](MEDIAPIPE_VARIANTS_402.md). These results do not automatically assign every error to MediaPipe because detection failures and previously correct examples also matter.

## Interpretation boundary

Distance, confidence, and classifier accuracy measure different things. Large keypoint distance can identify an unusual input pose, but cannot prove that MediaPipe was wrong; similar points do not guarantee FoundHand will draw the same visible sign. The frozen test split is a within-dataset comparison, not a new-person study. Keep causal statements limited to the condition actually changed in each saved experiment.

The full per-image records are local and excluded from GitHub. The compact English presentation PDFs under `output/pdf/` contain the results that are suitable to share.
