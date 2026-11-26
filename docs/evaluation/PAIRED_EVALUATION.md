# Phase 4: pair original and generated predictions

This stage compares the frozen classifier's saved predictions for the same `sample_id` in the original-test and raw-generated sets. It does not load the classifier, rerun MediaPipe, or regenerate images. The corresponding source JPG and PNG paths, labels, hashes, and checkpoint provenance must agree.

## Completed comparison

There were 5,711 successful generated identities with matching original predictions. The classifier got all 5,711 original photos right and 5,309 generated images right; 402 original-correct cases became generated-wrong. Neither of the other possible correctness transitions occurred in this saved comparison. Accuracy was 100% for the paired originals and 92.960953% for the generated images, a 7.039047 percentage-point difference.

This is a paired result on successful generation cases. The 2,063 detection failures are listed separately, and the original set's full 7,800-image result has a different denominator. The generated labels come from the source photos rather than independent human review of each generated hand.

## Run and output

```powershell
.\.venv\Scripts\python.exe -m scripts.main --task classifier --stage compare-paired
```

`scripts/classifier/generated_sources.py` validates identity and provenance, `metrics.py` computes two-set metrics and correctness transitions, `reports.py` writes comparison PNGs and the PDF, and `evaluation.py` coordinates the stage. Outputs are JSON (`paired_predictions.json`, `per_class_comparison.json`, `generation_failures.json`, `comparison_summary.json`), PNG and PDF. Its local result includes per-class precision, recall, F1, support, confusion matrices, per-image old/new predictions and scores, and an English PDF. Large run data and images remain local and are excluded from GitHub. For a compact presentation, see the PDFs under `output/pdf/`.

The 7.04-point gap is a real difference for this paired sample. It does not by itself identify the responsible pipeline stage; the relevant investigations are in [pose-distance audit](POSE_DISTANCE_AUDIT.md), [MediaPipe variants](MEDIAPIPE_VARIANTS_402.md), and [402-image rerun](TRUE_KEYPOINT_REPLACEMENT_PLAN.md).
