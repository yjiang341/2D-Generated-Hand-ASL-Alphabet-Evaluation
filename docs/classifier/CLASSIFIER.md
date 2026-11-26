# A-Z ResNet18 hand-sign classifier

This is a 26-class model trained for this project. It uses the ResNet18 network and ImageNet pretrained weights as its starting point, replaces the final layer with 26 outputs, and then updates model parameters using our A-Z hand photos. It is not simply an unchanged, off-the-shelf ResNet18 classifier.

## Data and split

`CLASSIFIER_DATASET_DIR` points to the directory containing A through Z. The saved run used 2,000 JPGs per letter, for 52,000 total images. A fixed 70/15/15 split produced 36,400 train, 7,800 validation, and 7,800 test images. The split manifest and file hashes are saved with the local classifier run. One test image per letter was reserved as a generation reference; it was not used for training or checkpoint selection. The images mostly come from the same source and person, so a perfect score on this random split does not establish generalization to new people.

The train set updates model weights. Validation selects the best checkpoint by macro F1. Test is only for frozen evaluation. The first epoch warms up the new classification head; later epochs fine-tune the complete network. ImageNet normalization and the saved preprocessing are reused in every frozen evaluation.

## Commands

Run with the local Python 3.12 environment and dataset:

```powershell
.\.venv\Scripts\python.exe -m scripts.main --task classifier --stage prepare
.\.venv\Scripts\python.exe -m scripts.main --task classifier --stage train --run-dir <prepared-run-directory>
.\.venv\Scripts\python.exe -m scripts.main --task classifier --stage evaluate
```

Settings are in `scripts/config.py` under `CLASSIFIER_*`. Training records are written under `output/classifier_runs/`; trained checkpoints are under `weights/classifiers/`. The dataset, run outputs, and checkpoints remain local and are not included in GitHub. An existing run can resume only with its saved identity split and settings; a new split must create a new run.

## Completed baseline and interpretation

The saved training run selected its best checkpoint at epoch 6. Validation accuracy and macro F1 were 100% and 1.0. The later frozen evaluation of all 7,800 original test photos also reached 100% accuracy and macro F1 1.0. Those numbers describe this particular within-dataset split, where many hands and backgrounds are similar. The later generated-image test dropped to 92.96% on 5,711 successfully generated images. See the [evaluation pipeline](../evaluation/TEST_EVALUATION_PIPELINE.md) and [paired comparison](../evaluation/PAIRED_EVALUATION.md) for the matching identities and denominators.

`scripts/classifier/splits.py` owns identities, `training.py` owns the model and training, `evaluation.py` loads the saved checkpoint without updating it (original-test, generated-image and paired stages), `generated_sources.py` validates saved generation identities, `metrics.py` computes statistics and `reports.py` writes the PDF/PNG reports. `scripts/main.py` remains the dispatcher.
