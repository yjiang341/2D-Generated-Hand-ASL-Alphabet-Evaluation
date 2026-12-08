# Project structure

The project centers on 200 x 200 static hand photos. `scripts/main.py` dispatches image generation, A-Z classification, and fixed generated-test generation. Each package owns one responsibility and keeps its code in a small number of files.

```text
hand_test/
|-- AGENTS.md, README.md, LICENSE, setup.py, requirements.txt
|-- scripts/
|   |-- main.py                      task dispatcher
|   |-- config.py                    paths and hyperparameters
|   |-- data/io_utils.py             class-image discovery, image read/write, JSON, hashes, timestamps
|   |-- selection/selector.py        fixed reference + same-letter target sampling
|   |-- hand_utils/
|   |   |-- hand_pose.py             MediaPipe IMAGE detection, 200->256 geometry, pose assets
|   |   `-- reference_segmentation.py  reference-only MobileSAM white condition
|   |-- foundhand_generator/
|   |   |-- foundhand_adapter.py     42-slot keypoints and (42, 32, 32) heatmaps
|   |   `-- foundhand_runner.py      FoundHand + VAE loading and DPM-Solver sampling
|   |-- pipeline/image_pipeline.py   single-letter task (+ optional PSNR/SSIM/LPIPS)
|   |-- generated_test/
|   |   |-- pipeline.py              CLI, run lock, resume/retry
|   |   |-- manifest.py              reference roles, run state, journals, asset paths, relocation
|   |   |-- generation.py            source prep, white references, reference search, FoundHand PNGs
|   |   `-- report.py                comparison PNG pages + summary JSON
|   |-- classifier/
|   |   |-- experiment.py            CLI stages
|   |   |-- splits.py                immutable A-Z split manifest
|   |   |-- data.py                  datasets, loaders, preprocessing
|   |   |-- training.py              ResNet18 model, warmup/fine-tune, validation selection
|   |   |-- metrics.py               inference loop, metrics, confusion PNGs, paired statistics
|   |   |-- evaluation.py            frozen original/generated evaluation, paired comparison
|   |   |-- generated_sources.py     provenance checks for generated runs and saved evaluations
|   |   `-- reports.py               evaluation/paired PDFs and summary slides
|   |-- pose_audit/                  pipeline.py, analysis.py (poses + KNN), report.py (PDF + pair gallery)
|   |-- keypoint_rerun/              detection.py (402 cases, redetect/variants, regenerate), pipeline.py
|   |-- reference_sweep/             selection.py (screened reference sets), pipeline.py (select/run/summarize),
|   |                                analysis.py (paired statistics), report.py (PNG figures + PDF)
|   `-- report/                      image_report.py (run JSON + comparison grid), pdf_utils.py (shared PDF helpers)
|-- models/, diffusion/              FoundHand model and diffusion code (unchanged upstream)
|-- docs/                            English workflow and result explanations
|-- output/pdf/                      compact English presentation PDFs (only these are in GitHub)
`-- dataset/, weights/, third_party/, backups/, output/<runs>/   local assets; ignored by Git
```

`scripts/main.py --task reference-sweep` runs the reference-robustness experiment described in the [reference sweep guide](../evaluation/REFERENCE_SWEEP.md).

The current `dataset/` has nested `asl_alphabet_train/asl_alphabet_train/` folders; `DATASET_DIR` points to the inner directory that directly contains A through Z. The separate `asl_alphabet_test` images are not mixed into the classifier's saved random split. The generated raw PNGs are local under `dataset/asl_generated_alphabets_hand_image/{letter}/generated_{letter}/`.

## Output formats

All stages write `.json`, `.pdf`, `.png` and `.npy` only. The CSV tables of earlier saved runs were converted to same-name JSON files, and their HTML pages were removed.

## What is excluded and why

The dataset, trained checkpoints, downloaded source archives, detailed generated runs, Python environment, caches, and backups are large or machine-specific. They remain locally available but are excluded from GitHub by `.gitignore`. A fresh checkout needs MobileSAM source separately.

## Reproducibility

A fresh clone must install Python 3.12 dependencies, acquire the model assets listed in the [environment guide](../environment/ENVIRONMENT.md), and supply the A-Z dataset and trained classifier checkpoint before reproducing model inference or historical metrics. Existing numerical results describe the saved local runs, not results from a fresh empty clone.
