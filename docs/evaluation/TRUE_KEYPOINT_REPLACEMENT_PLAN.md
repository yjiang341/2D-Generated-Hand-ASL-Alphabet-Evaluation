# Rerunning the 402 wrong generated cases with saved test-photo keypoints

This experiment selected exactly the 402 cases whose original test JPG was classified correctly but whose previous generated image was classified incorrectly. It repeated MediaPipe IMAGE detection on the **same original JPG**, generated the same identity again with FoundHand, and classified the new raw generated PNG with the same frozen ResNet18. The reference, weights, steps, CFG, seed, and classifier were fixed.

## Completed result: 2026-11-21

All 402 photos were detected again. Their new keypoint arrays were exactly equal to the old arrays, and all 402 newly generated PNGs were pixel-identical to the old PNGs. The frozen classifier recovered **0/402** old errors. This result shows the unchanged local MediaPipe IMAGE + FoundHand rerun was deterministic under these saved settings. It does not show that MediaPipe was accurate or that FoundHand alone caused the error.

The images have no independent human-annotated hand keypoints. Running MediaPipe a second time on the same photo does **not** create ground-truth landmarks; it reproduces the detector's output. The phrase “true keypoints” in the earlier plan meant points from the original test photo, not externally verified landmark truth.

## Exact chain and accounting

```text
Saved paired_predictions -> same 402 sample IDs
  -> original test JPG -> MediaPipe IMAGE -> new 42-point array + heatmaps
  -> same fixed per-letter FoundHand reference and generation settings
  -> raw new PNG -> same frozen classifier
  -> compare old/new keypoints, raw pixels, and predictions
```

Failures would stay under the original 402-case denominator and be recorded, never replaced by another image. The local run saved per-case detection, generation, predictions, and original/old/new triplets under `output/keypoint_investigations/20261121_132235_669054_mediapipe_rerun_402/`; this detailed output is excluded from GitHub.

The separate [MediaPipe variants experiment](MEDIAPIPE_VARIANTS_402.md) changed thresholds or detection input pixels and did obtain different landmarks and classifier outcomes. It is a different intervention from simply repeating identical settings.
