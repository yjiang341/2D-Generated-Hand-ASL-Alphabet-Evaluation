# 2D-Generated-Hand-ASL-Alphabet-Evaluation

This project takes static 200 x 200 hand photos, detects hand landmarks with MediaPipe, and generates 256 x 256 hand images with FoundHand. A separate ResNet18-based A-Z classifier measures how well of those generated hand images and evaluate classifier with
accuracy, F1 score and confusion matrix.

## Requirements

- Windows with PowerShell (the tested platform).
- Python 3.12 (the package refuses other versions).
- An NVIDIA GPU with a driver that supports CUDA 12.1. The PyTorch pins are CUDA 12.1 wheels, so this recipe does not cover macOS or CPU-only machines.
- About 11.5 GB of disk for model files (the FoundHand checkpoint alone is 11 GB), plus the local ASL alphabet dataset.

## Installation

From the project root:

```powershell
# 1. Create the project environment
py -3.12 -m venv .venv

# 2. Third-party dependencies (CUDA 12.1 PyTorch wheels come from the extra index)
.\.venv\Scripts\python.exe -m pip install --extra-index-url https://download.pytorch.org/whl/cu121 -r requirements.txt

# 3. MobileSAM source (not on PyPI). Either install a local copy ...
.\.venv\Scripts\python.exe -m pip install --no-deps .\third_party\MobileSAM
#    ... or the same pinned commit directly from GitHub:
.\.venv\Scripts\python.exe -m pip install --no-deps https://github.com/ChaoningZhang/MobileSAM/archive/f706ad9c4eb7f219c00d9050e46328518ffb65d2.zip

# 4. This project, in editable mode, without re-resolving dependencies
.\.venv\Scripts\python.exe -m pip install --no-deps -e .

# 5. Check the environment
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m scripts.main --help
```

`requirements.txt` pins every third-party package, including a few indirect ones (protobuf, JAX, huggingface-hub) that MediaPipe and diffusers need at older versions. `setup.py` installs only the project's own packages (`scripts`, `models`, `diffusion`) and a `hand-test` command, which is equivalent to `python -m scripts.main`. If `pip` is not found as a command, keep using `.\.venv\Scripts\python.exe -m pip` so packages go into the project environment.

### Model files

Model files are not in the repository. Place them at these paths (sources and SHA256 hashes are in the [environment guide](docs/environment/ENVIRONMENT.md)):

| Path | Used by |
| --- | --- |
| `models/hand_landmarker.task` | MediaPipe hand detection |
| `weights/mobile_sam.pt` | MobileSAM reference segmentation |
| `weights/vae-ft-mse-840000-ema-pruned.ckpt` | FoundHand VAE |
| `weights/DINO_EMA_11M_b50_lr1e-5_epoch6_step320k.ckpt` | FoundHand EMA checkpoint |
| `weights/pretrained/resnet18-f37072fd.pth` | ImageNet start for the classifier (downloaded automatically) |
| `weights/classifiers/` | Trained A-Z classifier (created by the `train` stage) |

DPM-Solver comes from the `diffusers` package and has no weight file. Hugging Face, Torch and Matplotlib caches are redirected into `weights/.cache/` and `.cache/` inside the project.

### Dataset

The A-Z training photos are expected at `dataset/asl_alphabet_train/asl_alphabet_train/A` through `Z` (`DATASET_DIR` in `scripts/config.py` points to the inner folder). Generated test images are stored under `dataset/asl_generated_alphabets_hand_image/{letter}/generated_{letter}/`. The separate `asl_alphabet_test` folder is not mixed into the classifier's saved train/validation/test split. The dataset is local only and is not uploaded to GitHub.

## Usage

All tasks go through one dispatcher. `--task` chooses the workflow; settings that are not given on the command line come from `scripts/config.py`.

### Single-letter image generation

Set `IMAGE_CLASS`, `REFERENCE_PATH`, `NUM_TARGETS`, and generation settings in `scripts/config.py`, then run:

```powershell
.\.venv\Scripts\python.exe -m scripts.main --task image
```

The default is one fixed reference and 25 other targets of the same letter. A missing explicit reference stops the run. Target failures are recorded. Output is written under `output/image_runs/<timestamp>/`: a `comparison.png` grid, raw generated PNGs, pose assets, and JSON run records (`batch_summary.json`, `batch_manifest.json`). The complete image is resized from 200 x 200 to 256 x 256 without cropping or padding.

### A-Z classifier and fixed generated test

The classifier is an ImageNet-initialized ResNet18 with a 26-class final layer. It trains on 2,000 images per letter with a 70/15/15 train/validation/test split; validation chooses the checkpoint and the test split is never used for selection.

```powershell
.\.venv\Scripts\python.exe -m scripts.main --task classifier --stage prepare
.\.venv\Scripts\python.exe -m scripts.main --task classifier --stage train --run-dir <prepared-run-directory>
.\.venv\Scripts\python.exe -m scripts.main --task classifier --stage evaluate
.\.venv\Scripts\python.exe -m scripts.main --task generated-test
.\.venv\Scripts\python.exe -m scripts.main --task classifier --stage evaluate-generated
.\.venv\Scripts\python.exe -m scripts.main --task classifier --stage compare-paired
```

Further classifier stages investigate the generated-image errors: `report-summary`, `analyze-keypoints`, `review-pairs`, `rerun-errors`, and `rerun-variants`. Run `.\.venv\Scripts\python.exe -m scripts.main --task classifier --help` for their options, and see the [evaluation guide](docs/evaluation/TEST_EVALUATION_PIPELINE.md) for the order and meaning of each stage.

### Reference-robustness sweep

To test whether generated-image accuracy depends on the chosen reference image, the same frozen test targets are regenerated with several other fixed references per letter while every other setting stays identical:

```powershell
.\.venv\Scripts\python.exe -m scripts.main --task reference-sweep --stage select
.\.venv\Scripts\python.exe -m scripts.main --task reference-sweep --stage run --sweep-dir output\reference_sweeps\<sweep>
```

`select` screens seeded random test references with MediaPipe and MobileSAM. `run` generates and evaluates each set (about two hours per set), is resumable, and writes a paired summary PDF when all sets finish. See the [reference sweep guide](docs/evaluation/REFERENCE_SWEEP.md).

### Saved results

The completed local run selected one brighter, fixed test reference per letter and attempted 7,774 targets. It generated 5,711 images; 2,063 targets failed detection. The frozen classifier scored 100% on the paired original test images and 92.96% on successful generated images: 5,309 correct and 402 wrong, a 7.04 percentage-point drop on the paired set. This test uses images from the same source dataset and does not establish performance on new people. Generated labels were inherited from the original test photos and were not independently checked by a human.

## Reports and outputs

Every run writes into a new timestamped folder and produces only `.json` (records, metrics, predictions), `.pdf` (English reports), `.png` (images, comparison grids, confusion matrices) and `.npy` (keypoints, heatmaps, probabilities). The compact English presentation PDFs in `output/pdf/` summarize the MediaPipe settings experiment and the cosine-distance/5-NN audit; they are finished deliverables of those saved runs. Detailed predictions and generated outputs remain local under `output/` and are excluded from GitHub.

## Documentation

Start with the [pipeline overview](docs/architecture/PIPELINE.md), [project structure](docs/architecture/PROJECT_STRUCTURE.md), [call paths](docs/architecture/CALL_PATHS.md), [environment guide](docs/environment/ENVIRONMENT.md), [evaluation guide](docs/evaluation/TEST_EVALUATION_PIPELINE.md), and [project boundaries](AGENTS.md).

## License

GPL-3.0; see [LICENSE](LICENSE). FoundHand, MobileSAM, MediaPipe and the model checkpoints keep their own licenses.
