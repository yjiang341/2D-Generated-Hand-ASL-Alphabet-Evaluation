# Function call guide

This guide names the active call chain.

## Entry point and single-letter generation

```text
scripts.main.main
  -> scripts.pipeline.image_pipeline.run_image_mode
     -> scripts.data.io_utils: discover/read class images
     -> scripts.selection.selector: fixed in-class reference, other in-class targets
     -> scripts.hand_utils.hand_pose: MediaPipe IMAGE detection, full-image geometry, pose assets
     -> scripts.hand_utils.reference_segmentation: MobileSAM on reference once
     -> scripts.foundhand_generator.foundhand_adapter: 42 points and heatmaps
     -> scripts.foundhand_generator.foundhand_runner: raw RGB generation
     -> scripts.report.image_report: comparison.png and JSON run records
```

`REFERENCE_PATH=None` uses the first image in natural filename order for the single-letter task. An explicit reference must be in the selected letter folder; a failure is reported, not silently replaced. The default target count is 25, sampled without replacement and excluding the reference. Target selection and diffusion use separate seeds. Keep the complete 200 x 200 source and resize to 256 x 256 with zero crop and padding. The original photo supplies detection and truth pixels; target RGB pixels are not a generation condition.

## Classifier and fixed A-Z test generation

```text
scripts.main.main --task classifier
  -> scripts.classifier.experiment.run_classifier_mode
     -> scripts.classifier.splits: immutable A-Z identities
     -> scripts.classifier.training: ResNet18 training and validation selection
     -> scripts.classifier.evaluation: frozen original-test / generated-image evaluation, paired comparison
        -> scripts.classifier.generated_sources: generation-run and saved-evaluation provenance
        -> scripts.classifier.metrics: inference, metrics, confusion matrices
        -> scripts.classifier.reports: PDF and PNG reports

scripts.main.main --task generated-test
  -> scripts.generated_test.pipeline.run_generated_test_mode
     -> scripts.generated_test.manifest: saved test identities + fixed reference per letter, run state
     -> scripts.generated_test.generation: MediaPipe sources, white references, FoundHand PNGs
     -> scripts.generated_test.report: comparison PNG pages and generation_summary.json
```

`--fixed-references <json>` replaces `GENERATED_TEST_FIXED_REFERENCES` for a new `fixed_test` run, and `--new-run-dir <dir>` creates that run at an exact path. A resumed run (`--generation-run`) always keeps its saved references.

The classifier uses 2,000 source photos per letter and a 70/15/15 train/validation/test split. Validation selects the checkpoint; test does not. The completed generated-test run uses one saved, brighter reference from each letter's test identities. It attempts the other 7,774 target identities without substituting a different image after failure. The original and generated evaluations are paired by `sample_id`, not by filename order.

## Reference-robustness sweep

```text
scripts.main.main --task reference-sweep
  -> scripts.reference_sweep.pipeline.run_reference_sweep_mode
     --stage select    -> scripts.reference_sweep.selection: seeded random test references, screened with
                          generated_test.generation.prepare_one + hand_utils.reference_segmentation
     --stage run       -> per set: generated_test.pipeline.run_generated_test_mode (--fixed-references, --new-run-dir)
                          -> classifier.evaluation.run_generated_evaluation (frozen ResNet18)
     --stage summarize -> scripts.reference_sweep.analysis: paired accuracy, Cochran's Q, McNemar, bootstrap
                          -> scripts.reference_sweep.report: PNG figures and report.pdf
```

`set_0` is the completed run and its saved evaluation; it is read, never regenerated. See the [reference sweep guide](../evaluation/REFERENCE_SWEEP.md).

## Error investigations

All are classifier stages that read saved results:

- `--stage analyze-keypoints` -> `scripts.pose_audit.pipeline`: saved 2D input landmarks vs frozen predictions; cosine distance and 5-NN error risk.
- `--stage review-pairs` -> `scripts.pose_audit.report.build_pair_gallery`: error / nearest-correct PNG sheets.
- `--stage rerun-errors` -> `scripts.keypoint_rerun.pipeline.run_keypoint_rerun`: repeat detection and generation for the 402 previously wrong cases.
- `--stage rerun-variants` -> `scripts.keypoint_rerun.pipeline.run_keypoint_variants`: same identities with fixed alternative MediaPipe settings; FoundHand and the classifier unchanged.
- `--stage report-summary` -> `scripts.classifier.reports.run_summary_report`: compact summary slides.

These investigations do not change the original training split or checkpoint.

## Important contracts

- OpenCV reads BGR; model and report images use RGB. Missing right/left hand slots are zero-filled in the 42 x 2 layout. Heatmaps are `(42, 32, 32)`.
- MobileSAM is loaded for the fixed reference, then released before FoundHand. Target images and generated images are not segmented.
- The raw generated image is saved directly. Truth keeps its source background; full-image comparisons include any background difference.
- A failed reference stops its run. A failed target is recorded. A saved test identity is never silently replaced, and an evaluation never drops missing cases without accounting for them.
- `scripts/config.py` is the parameter center. A run retains its saved configuration and references when resumed.
