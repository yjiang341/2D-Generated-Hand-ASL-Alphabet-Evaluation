# Phase 3: evaluate raw generated images

The completed phase loaded the frozen A-Z ResNet18 classifier and evaluated all 5,711 successfully generated hand PNGs. It did not retrain the model, change BatchNorm statistics, segment the generated images, or regenerate them. The input images are FoundHand's direct RGB outputs, stored locally in `dataset/asl_generated_alphabets_hand_image/{letter}/generated_{letter}/`.

## Result

| Measure | Saved value |
| --- | ---: |
| Generated images evaluated | 5,711 |
| Correct / incorrect | 5,309 / 402 |
| Accuracy | 92.960953% |
| Macro F1 | 0.926972351 |
| Weighted F1 | 0.929999998 |

The 2,063 target detection failures from the planned generation set had no raw generated image and are outside the 5,711-image classifier denominator. Each generated image inherits its intended A-Z label from the original target JPG; these are not independent human labels for the visible output.

## Run and verification boundaries

```powershell
.\.venv\Scripts\python.exe -m scripts.main --task classifier --stage evaluate-generated
```

`CLASSIFIER_EVALUATION_RUN_DIR`, `GENERATED_TEST_EVALUATION_RUN_DIR`, and `GENERATED_TEST_DATASET_DIR` in `scripts/config.py` point to the saved checkpoint, generation manifest, and current raw PNG storage. The evaluator checks class identities, image hashes, the saved preprocessing and model provenance, and that every successful target has one generated image. It writes accuracy, precision, recall, F1, a confusion matrix, per-image predictions, and an English PDF under the local generated-evaluation run. That detailed output is excluded from GitHub; only compact English reports are uploaded.

This result measures the classifier on the successful generated subset. It does not itself explain whether a wrong label arose from MediaPipe keypoints, FoundHand image quality, or a classifier/domain mismatch. See [paired evaluation](PAIRED_EVALUATION.md) and [accuracy-drop investigation](ACCURACY_DROP_INVESTIGATION_PLAN.md).
