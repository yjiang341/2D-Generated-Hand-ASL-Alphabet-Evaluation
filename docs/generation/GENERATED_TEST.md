# Fixed A-Z test-set generation

The generated-test task uses the classifier's saved test identities rather than scanning A-Z folders again. For each letter it fixes one reference from that same test set and treats the remaining 299 images as target identities. The complete plan is 26 references and 7,774 targets. It does not replace a failed target with another JPG or change the reference during a run.

## Current fixed references and source data

The completed run used the brighter reference choices recorded in `GENERATED_TEST_FIXED_REFERENCES` in `scripts/config.py`. They were selected from test photos numbered roughly 1000-1100 after checking MediaPipe and MobileSAM. The reference image is segmented once with MobileSAM to prepare a white condition; MobileSAM is released before FoundHand loads. For each target, MediaPipe reads the original 200 x 200 photo, and FoundHand receives its pose and heatmaps. Source RGB is used for detection and truth, not as a target generation image.

The raw generated RGB image is saved without a per-image mask or background repaint. Truth keeps its original background. Full-image geometry is 200 x 200 to 256 x 256 with no crop or padding. The completed local run generated 5,711 targets; 2,063 target detections failed. Every planned identity remains accounted for in the saved manifest. Successful PNGs were later moved to `dataset/asl_generated_alphabets_hand_image/{letter}/generated_{letter}/`; the run manifest records that move.

## Commands and run states

```powershell
# Prepare a small amount of work while retaining the full saved identity list.
.\.venv\Scripts\python.exe -m scripts.main --task generated-test --limit-per-class 2

# Rebuild a report from the saved full run without generating new images.
.\.venv\Scripts\python.exe -m scripts.main --task generated-test --stage report --generation-run .\output\generated_test_runs\20261109_210125_695815_25steps
```

The stage supports a saved run directory for continuation, explicit retry of failed saved identities, and report rebuilding. Resume uses the saved references, target identities, model settings, and seed even if `scripts/config.py` later changes. A failed reference or missing weight is reported rather than silently changing strategy. See the active CLI help for the exact resume and retry flags.

`scripts/generated_test/pipeline.py` is the CLI; `manifest.py` owns identities, reference roles and persistent state; `generation.py` prepares sources and white references and runs FoundHand; `report.py` writes per-letter comparison PNG pages and `generation_summary.json`. The hand and model math is shared with the single-letter image task. The large local run, its generated images, and detailed logs are excluded from GitHub; the repository keeps the code and compact English reports.
