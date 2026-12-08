"""Central settings for image generation and our A-Z ResNet18 classifier."""
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

# Point to the directory that directly contains A, B, ... folders.
DATASET_DIR = PROJECT_DIR / "dataset" / "asl_alphabet_train" / "asl_alphabet_train"
TEST_DATASET_DIR = PROJECT_DIR / "dataset" / "asl_alphabet_test" / "asl_alphabet_test"
DATASET_SPLIT = "train"  # train/test are independent; never mix their samples.
IMAGE_CLASS = "A"
REFERENCE_PATH = DATASET_DIR / "A" / "A1001.jpg"  # Absolute in-class path, or filename relative to the class folder.
NUM_TARGETS = 25       # Other valid images; reference is excluded.
TARGET_SELECTION_MODE = "random"
TARGET_SAMPLING_SEED = 2026

MODEL_PATH = PROJECT_DIR / "models" / "hand_landmarker.task"
NUM_HANDS = 2
IMAGE_OPTIONS = {
    "min_handedness_score": 0.70,
    "edge_gap": 0.0,
    "source_size": (200, 200),
}

FOUNDHAND_DIR = PROJECT_DIR
FOUNDHAND_WEIGHTS_DIR = PROJECT_DIR / "weights"
FOUNDHAND_IMAGE_SIZE = (256, 256)
DEVICE = "cuda"
RANDOM_SEED = 9060
SAMPLING_STEPS = 25
CFG_SCALE = 2.5

# Segment only the fixed reference, then release MobileSAM before diffusion.
# Generated images are direct diffusion output; truth is always unmasked.
REFERENCE_BACKGROUND = "white"  # white / original
MOBILE_SAM_PATH = PROJECT_DIR / "weights" / "mobile_sam.pt"
REFERENCE_MASK_OPTIONS = {
    "box_padding": 0.15,
    "pose_padding": 9,
    "min_area_ratio": 0.02,
    "max_area_ratio": 0.95,
    "min_landmark_coverage": 0.65,
}

OUTPUT_DIR = PROJECT_DIR / "output" / "image_runs"
RUN_TIMEZONE = "America/New_York"
SELECT_ONLY = False
PREPARE_ONLY = False
METRICS_ENABLED = False  # Optional whole-image PSNR / SSIM / LPIPS.
METRICS_DEVICE = "cpu"
INPUT_MODE = "image"

# main.py dispatch: use --task classifier to train; image keeps the existing workflow.
TASK = "image"  # image / classifier / generated-test
CLASSIFIER_DATASET_DIR = DATASET_DIR
CLASSIFIER_CLASSES = tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
CLASSIFIER_SAMPLES_PER_CLASS = 2000
CLASSIFIER_SPLIT_RATIOS = (0.70, 0.15, 0.15)  # train / validation / test
CLASSIFIER_SPLIT_SEED = 2026
CLASSIFIER_REFERENCE_SEED = 9060  # one reserved test reference per letter
CLASSIFIER_TRAIN_SEED = 2026
CLASSIFIER_OUTPUT_DIR = PROJECT_DIR / "output" / "classifier_runs"
CLASSIFIER_WEIGHTS_DIR = PROJECT_DIR / "weights" / "classifiers"
CLASSIFIER_PRETRAINED_PATH = PROJECT_DIR / "weights" / "pretrained" / "resnet18-f37072fd.pth"
CLASSIFIER_DEVICE = "cuda"
CLASSIFIER_IMAGE_SIZE = 224  # full-frame resize; never center-crop the hand
CLASSIFIER_NORMALIZE_MEAN = (0.485, 0.456, 0.406)
CLASSIFIER_NORMALIZE_STD = (0.229, 0.224, 0.225)
CLASSIFIER_BATCH_SIZE = 128
CLASSIFIER_NUM_WORKERS = 4
CLASSIFIER_CPU_THREADS = 4
CLASSIFIER_CACHE_IMAGES = True  # uint8 disk cache for train/validation, about 5.3 GB
CLASSIFIER_CACHE_DIR = PROJECT_DIR / ".cache" / "classifier"
CLASSIFIER_EPOCHS = 15
CLASSIFIER_WARMUP_EPOCHS = 1  # train only the new fc; keep backbone/BatchNorm frozen
CLASSIFIER_HEAD_LR = 1e-3
CLASSIFIER_FINETUNE_LR = 1e-4
CLASSIFIER_MIN_LR_FACTOR = 0.1  # cosine schedule ends at 10% of the fine-tuning LR
CLASSIFIER_WEIGHT_DECAY = 1e-4
CLASSIFIER_EARLY_STOPPING_PATIENCE = 4
CLASSIFIER_MIN_DELTA = 1e-4
CLASSIFIER_SELECTION_METRIC = "macro_f1"  # validation only; never select on test
CLASSIFIER_BRIGHTNESS = 0.08  # training only, mild per-image photometric augmentation
CLASSIFIER_CONTRAST = 0.08
CLASSIFIER_AMP = True  # CUDA mixed precision; CPU stays float32
CLASSIFIER_LOG_EVERY = 50

# Frozen evaluation: preprocessing/classes come from the saved checkpoint, not new training defaults.
CLASSIFIER_EVALUATION_RUN_DIR = CLASSIFIER_OUTPUT_DIR / "20261108_125910_900786_resnet18_A-Z"
CLASSIFIER_EVALUATION_SPLIT = "test"
CLASSIFIER_EVALUATION_CACHE_IMAGES = False  # Decode original JPGs for the test baseline.
CLASSIFIER_EVALUATION_DEVICE = None  # None follows the checkpoint; may override execution device only.
CLASSIFIER_EVALUATION_PREVIEW_PER_CLASS = 1
CLASSIFIER_EVALUATION_LOW_CONFIDENCE_COUNT = 12
CLASSIFIER_EVALUATION_MAX_ERROR_PREVIEWS = 24

# Phase 2: generate exactly the saved test identities, never resample from class folders.
GENERATED_TEST_SOURCE_RUN_DIR = CLASSIFIER_EVALUATION_RUN_DIR
GENERATED_TEST_OUTPUT_DIR = PROJECT_DIR / "output" / "generated_test_runs"
# Completed full run and current raw-image storage for generated-image evaluation.
GENERATED_TEST_EVALUATION_RUN_DIR = GENERATED_TEST_OUTPUT_DIR / "20261109_210125_695815_25steps"
GENERATED_TEST_DATASET_DIR = PROJECT_DIR / "dataset" / "asl_generated_alphabets_hand_image"
GENERATED_TEST_CLASSES = tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
# First image passing MediaPipe AND MobileSAM in natural order WITHIN the frozen test split.
# Existing generation runs retain their saved roles when resumed.
GENERATED_TEST_REFERENCE_POLICY = "fixed_test"
# User-approved brighter test references from output/reference_reviews/20261109_test_1000_1100_ca355b.
# All passed MediaPipe + MobileSAM in the review; targets remain all other frozen test images.
GENERATED_TEST_FIXED_REFERENCES = {
    "A": "A/A1011.jpg", "B": "B/B1004.jpg", "C": "C/C1004.jpg", "D": "D/D1022.jpg",
    "E": "E/E1022.jpg", "F": "F/F1006.jpg", "G": "G/G1006.jpg", "H": "H/H1016.jpg",
    "I": "I/I1010.jpg", "J": "J/J1023.jpg", "K": "K/K1009.jpg", "L": "L/L1000.jpg",
    "M": "M/M1091.jpg", "N": "N/N1001.jpg", "O": "O/O1010.jpg", "P": "P/P1022.jpg",
    "Q": "Q/Q1011.jpg", "R": "R/R1006.jpg", "S": "S/S1027.jpg", "T": "T/T1031.jpg",
    "U": "U/U1009.jpg", "V": "V/V1018.jpg", "W": "W/W1002.jpg", "X": "X/X1002.jpg",
    "Y": "Y/Y1005.jpg", "Z": "Z/Z1001.jpg",
}
GENERATED_TEST_REPORT_PAGE_SIZE = 12
GENERATED_TEST_LOG_EVERY = 25
# Scientific settings below are captured at run creation and fixed on resume.
GENERATED_TEST_DEVICE = DEVICE
GENERATED_TEST_SAMPLING_STEPS = SAMPLING_STEPS
GENERATED_TEST_CFG_SCALE = CFG_SCALE
GENERATED_TEST_SEED = RANDOM_SEED

# Phase 3: frozen classifier evaluation of the successful raw generated images.
# Classes, model weights, resize and normalization come from the saved checkpoint.
GENERATED_EVALUATION_OUTPUT_DIR = PROJECT_DIR / "output" / "generated_evaluations"
GENERATED_EVALUATION_DEVICE = None
GENERATED_EVALUATION_BATCH_SIZE = 128
GENERATED_EVALUATION_NUM_WORKERS = 4
GENERATED_EVALUATION_PREVIEW_PER_CLASS = 2
GENERATED_EVALUATION_LOW_CONFIDENCE_COUNT = 12
GENERATED_EVALUATION_MAX_ERROR_PREVIEWS = 24

# Phase 4: compare saved predictions for the same successful target identities.
PAIRED_EVALUATION_REAL_DIR = CLASSIFIER_EVALUATION_RUN_DIR / "evaluation_test"
PAIRED_EVALUATION_GENERATED_DIR = GENERATED_EVALUATION_OUTPUT_DIR / "20261110_154250_024800"
PAIRED_EVALUATION_OUTPUT_DIR = PROJECT_DIR / "output" / "paired_evaluations"
PAIRED_EVALUATION_CASES_PER_GROUP = 12
PAIRED_EVALUATION_PREVIEW_PER_CLASS = 1

# English slide report for presentation; reads saved paired results without inference.
SUMMARY_REPORT_PAIRED_DIR = PAIRED_EVALUATION_OUTPUT_DIR / "20261110_161606_826155"
SUMMARY_REPORT_OUTPUT_PATH = SUMMARY_REPORT_PAIRED_DIR / "professor_report.pdf"
SUMMARY_REPORT_EXAMPLE_SEED = 9060
SUMMARY_REPORT_EXAMPLES_PER_SLIDE = 10  # One letter per slide, ten distinct examples.

# Read-only landmark-distance experiment on the completed paired evaluation.
# Three palm anchors align the 21-point pose; KNN never retrains the classifier.
POSE_AUDIT_PAIRED_DIR = PAIRED_EVALUATION_OUTPUT_DIR / "20261110_161606_826155"
POSE_AUDIT_GENERATED_ROOT = GENERATED_TEST_DATASET_DIR
POSE_AUDIT_OUTPUT_DIR = PROJECT_DIR / "output" / "keypoint_investigations"
POSE_AUDIT_PDF_DIR = PROJECT_DIR / "output" / "pdf"
POSE_AUDIT_K = 5
POSE_AUDIT_EXCLUDE_NEARBY_NUMBER = 50
POSE_AUDIT_VERIFY_IMAGE_HASHES = True

# Visual review of the completed pose-distance run. K stays at its saved value;
# this setting changes only the number of error/correct pairs shown per letter.
POSE_AUDIT_PAIR_SOURCE_DIR = POSE_AUDIT_OUTPUT_DIR / "20261121_104457_583452_pose_distance"
POSE_AUDIT_PAIR_GALLERY_COUNT = 20
POSE_AUDIT_PAIR_GALLERY_SEED = 9060

# Repeat MediaPipe on the original 402 classification-error test photos, then
# regenerate those identities with the completed run's fixed references.
KEYPOINT_RERUN_PAIRED_DIR = PAIRED_EVALUATION_OUTPUT_DIR / "20261110_161606_826155"
KEYPOINT_RERUN_GENERATION_RUN_DIR = GENERATED_TEST_EVALUATION_RUN_DIR
KEYPOINT_RERUN_CLASSIFIER_RUN_DIR = CLASSIFIER_EVALUATION_RUN_DIR
KEYPOINT_RERUN_OUTPUT_DIR = PROJECT_DIR / "output" / "keypoint_investigations"
KEYPOINT_RERUN_EXPECTED_ERRORS = 402
KEYPOINT_RERUN_CLASSIFIER_DEVICE = "cpu"

# Reference-robustness sweep: regenerate the same frozen test targets with other fixed
# references per letter. set_0 is the completed run above (hand-picked brighter references);
# new sets draw random test identities that pass MediaPipe + MobileSAM. Seed, steps, CFG,
# checkpoints and the frozen classifier stay identical, so only the reference changes.
REFERENCE_SWEEP_OUTPUT_DIR = PROJECT_DIR / "output" / "reference_sweeps"
REFERENCE_SWEEP_NEW_SETS = 4
REFERENCE_SWEEP_SEED = 9060
REFERENCE_SWEEP_BASELINE_RUN = GENERATED_TEST_EVALUATION_RUN_DIR
REFERENCE_SWEEP_BASELINE_EVALUATION = PAIRED_EVALUATION_GENERATED_DIR
REFERENCE_SWEEP_BOOTSTRAP = 2000

# Fixed MediaPipe alternatives on the same 402 original test photos. FoundHand
# and the frozen classifier always use the completed run's saved settings.
KEYPOINT_VARIANTS_OUTPUT_DIR = KEYPOINT_RERUN_OUTPUT_DIR
KEYPOINT_VARIANTS = (
    {"name": "low_threshold", "preprocessing": "none",
     "min_hand_detection_confidence": 0.30, "min_hand_presence_confidence": 0.30},
    {"name": "gamma_0_55", "preprocessing": "gamma_0.55",
     "min_hand_detection_confidence": 0.50, "min_hand_presence_confidence": 0.50},
    {"name": "clahe_3_0", "preprocessing": "clahe_3.0",
     "min_hand_detection_confidence": 0.50, "min_hand_presence_confidence": 0.50},
)
