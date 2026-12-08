# hand_test working agreement

Updated 2026-11-26. This file applies to the project and its subdirectories. The user’s latest instructions take precedence over historical notes. Read [the call guide](docs/architecture/CALL_PATHS.md) and [module boundaries](docs/architecture/RESPONSIBILITY_BOUNDARIES.md) before changing the pipeline.

## Current project

- `scripts/main.py` is the single recommended dispatcher. `scripts/config.py` owns defaults and hyperparameters. Keep selection, pose detection, generation, classification, and reporting in separate modules.
- Inputs are 200 x 200 static RGB hand photos. The current path to the A-Z training folders is `dataset/asl_alphabet_train/asl_alphabet_train`. Data is local and excluded from GitHub.
- The single-letter image task chooses one fixed reference and, by default, 25 other targets from the same letter. An explicit reference must belong to that letter. A missing explicit reference does not trigger a silent replacement.
- MediaPipe IMAGE mode detects hands and landmarks. The adapter places points into FoundHand's 42-slot right/left layout and creates 42 heatmaps. Keep the complete image; resize 200 x 200 to 256 x 256 without hand cropping or padding.
- In white-reference mode, MobileSAM segments only the fixed reference. Release MobileSAM before loading FoundHand. FoundHand receives that reference condition and target pose, then saves the direct raw RGB output. Do not mask or repaint each generated image. The truth image keeps its original background.
- The A-Z classifier is a separate ResNet18 task. It starts from ImageNet weights, replaces the final layer with 26 outputs, trains on the fixed train split, selects a checkpoint with validation, and keeps test out of checkpoint selection.
- The completed generated-test run uses one fixed reference per letter and the saved test identities. The original plan had 7,774 targets; 5,711 were generated and 2,063 failed detection. The frozen classifier got 5,309 generated images right and 402 wrong (92.96% on successful outputs). These labels come from the original images; generated hands were not independently relabeled by a person.

## Contracts and ownership

1. `scripts/data` reads images and files; `scripts/selection` chooses reference and targets; `scripts/hand_utils` runs detection and prepares the shared image geometry; `scripts/foundhand_generator` handles FoundHand; `scripts/classifier` trains or evaluates the classifier; `scripts/generated_test` runs the fixed test generation; `scripts/pose_audit` and `scripts/keypoint_rerun` hold the error investigations; `scripts/reference_sweep` holds the reference-robustness experiment; `scripts/report` holds shared report helpers. Reuse `scripts/data/io_utils.py` and `scripts/report/pdf_utils.py` instead of re-implementing JSON, hashing, or PDF helpers.
2. The reference remains fixed during one run. A target detection failure is recorded and does not change the target identity in saved test runs. Do not mix train and test identities or silently join away missing predictions.
3. Right-hand points occupy the first 21 entries and left-hand points the second 21. Missing slots contain zeros. Keypoints use 256 x 256 pixel coordinates, and heatmaps have shape `(42, 32, 32)`. OpenCV images are BGR; model and report images are RGB.
4. FoundHand's checkpoint expects the existing reference latent, pose, and mask channels. Keep the saved beta schedule, VAE scale, sampler behavior, and checkpoint layout. DPM-Solver is a package implementation and has no separate weight file.
5. Save each run in a new timestamped directory. Preserve source images, checkpoints, previous runs, and backups. Before changing an existing `.py` file, copy its original version into `backups/` so a change can be reversed.
6. Match original and generated cases by saved `sample_id` and provenance. Separate generation success rate from classifier accuracy. A landmark distance or classifier label alone does not prove which model caused a visual error.
7. Outputs are `.json`, `.pdf`, `.png`, and `.npy` only; do not add CSV or HTML outputs.

## Local assets and GitHub

`dataset/`, `weights/`, `third_party/`, local environments, backups, and detailed `output/` runs remain on this machine. They are excluded from GitHub by `.gitignore`. The active source code, English documentation, and compact student reports are the intended upload. MobileSAM source, model checkpoints, and the dataset require separate acquisition.

Use the project Python 3.12 environment at `.venv/Scripts/python.exe`. Before a substantial code change, verify imports and the directly affected workflow with the available local data. Do not claim a model run completed from a simulated check alone.
