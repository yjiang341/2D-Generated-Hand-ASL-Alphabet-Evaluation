# Current static-image pipeline

`scripts/main.py` is the dispatcher. `scripts/config.py` defines paths, model settings, and defaults. The three active tasks share image and hand-pose utilities but have different outputs.

```text
Single-letter image task
dataset/asl_alphabet_train/.../{letter}/ (200 x 200 JPG)
    |-- fixed reference -> MediaPipe -> MobileSAM once -> white reference condition
    `-- selected targets -> MediaPipe -> 42 keypoints + 42 heatmaps
                                   |
                              FoundHand (fixed reference, seed, steps)
                                   |
                      raw generated RGB + truth + pose comparison

A-Z classifier task
saved A-Z images -> fixed train/validation/test split
                 -> ImageNet-initialized ResNet18 with 26-class head
                 -> train, choose checkpoint on validation, freeze
                 -> evaluate original test images

Fixed generated-test task
saved test identities + one fixed reference per letter
    -> MediaPipe target poses -> FoundHand -> raw generated images
    -> frozen ResNet18 predictions -> pair with original-test predictions
    -> accuracy, F1, confusion matrix, and error investigations
```

Truth retains its original background. MobileSAM segments the reference only; generated outputs are saved without a per-image mask or white-background repaint. Source photos stay at 200 x 200, while model inputs and displayed comparisons use the full image resized to 256 x 256. The saved generated-test run produced 5,711 images from 7,774 planned targets; 2,063 failed detection. See [the evaluation guide](../evaluation/TEST_EVALUATION_PIPELINE.md) for denominators and limits.
