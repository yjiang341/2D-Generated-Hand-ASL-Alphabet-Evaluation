"""Classifier orchestration called only by scripts.main; all defaults come from config."""
import argparse
import math
from collections import Counter
from pathlib import Path
from scripts.classifier.splits import load_manifest, prepare_split_manifest
from scripts.data.io_utils import read_json, timestamp, write_json

TRAINING_OVERRIDES = ("manifest", "dataset_dir", "samples_per_class", "epochs", "batch_size", "num_workers", "device")
SOURCE_OVERRIDES = ("generation_run", "generated_dataset_dir", "real_evaluation_dir", "generated_evaluation_dir", "run_dir")
REPORT_OVERRIDES = ("paired_report_dir", "summary_output")
RESUME_OVERRIDES = ("rerun_dir", "variant_run_dir")


def classifier_settings(cfg):
    settings = {}
    for name in dir(cfg):
        if name.startswith("CLASSIFIER_") and not name.startswith("CLASSIFIER_EVALUATION_"):
            value = getattr(cfg, name)
            settings[name.removeprefix("CLASSIFIER_").lower()] = str(value) if isinstance(value, Path) else list(value) if isinstance(value, tuple) else value
    return settings


def validate_settings(settings):
    if isinstance(settings["samples_per_class"], bool) or not isinstance(settings["samples_per_class"], int) or settings["samples_per_class"] < 10:
        raise ValueError("samples_per_class must be an integer >= 10.")
    ratios = settings["split_ratios"]
    if len(ratios) != 3 or any(not 0 < r < 1 for r in ratios) or abs(sum(ratios) - 1) > 1e-9:
        raise ValueError("Expected three positive train/validation/test fractions summing to one.")
    for key in ("split_seed", "reference_seed", "train_seed"):
        if isinstance(settings[key], bool) or not isinstance(settings[key], int) or not 0 <= settings[key] < 2**32 - 200:
            raise ValueError(f"{key} must be an integer within 0..2**32-201.")
    for key in ("epochs", "batch_size", "cpu_threads", "early_stopping_patience", "log_every", "image_size"):
        if isinstance(settings[key], bool) or not isinstance(settings[key], int) or settings[key] < 1:
            raise ValueError(f"{key} must be a positive integer.")
    for key in ("num_workers", "warmup_epochs"):
        if isinstance(settings[key], bool) or not isinstance(settings[key], int) or settings[key] < 0:
            raise ValueError(f"{key} must be a nonnegative integer.")
    if settings["warmup_epochs"] >= settings["epochs"]:
        raise ValueError("epochs must include at least one full-network fine-tuning epoch after warmup.")
    for key in ("head_lr", "finetune_lr"):
        if not 0 < settings[key] < float("inf"):
            raise ValueError(f"Invalid {key}.")
    if not 0 < settings["min_lr_factor"] <= 1 or not 0 <= settings["weight_decay"] < float("inf") or not 0 <= settings["min_delta"] < 1:
        raise ValueError("Invalid learning rate/weight decay/early stopping settings.")
    if any(not 0 <= settings[k] < 1 for k in ("brightness", "contrast")):
        raise ValueError("Photometric augmentation must be within [0,1).")
    if len(settings["normalize_mean"]) != 3 or any(not math.isfinite(x) for x in settings["normalize_mean"]) or len(settings["normalize_std"]) != 3 or any(not 0 < x < float("inf") for x in settings["normalize_std"]):
        raise ValueError("Expected three-channel RGB normalization with positive finite standard deviations.")
    if settings["selection_metric"] not in ("macro_f1", "accuracy"):
        raise ValueError("Select checkpoint by validation macro_f1 or accuracy.")
    if settings["classes"] != list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"):
        raise ValueError("Classifier must use A-Z, without del/nothing/space.")
    return settings


def write_split_exports(run_dir, manifest):
    counts = Counter((r["class_label"], r["split"]) for r in manifest["records"])
    write_json(Path(run_dir) / "split_summary.json", {
        "fingerprint": manifest["fingerprint"], "counts": {label: {s: counts[label, s] for s in ("train", "validation", "test")} for label in manifest["classes"]},
        "excluded_exact_duplicates": len(manifest["excluded_duplicates"]),
        "limitations": manifest["limitations"]})
    references = {r["class_label"]: r for r in manifest["records"] if r["is_reference"]}
    targets = [r for r in manifest["records"] if r["split"] == "test" and not r["is_reference"]]
    write_json(Path(run_dir) / "reference_manifest.json", {"manifest_fingerprint": manifest["fingerprint"],
               "dataset_root": manifest["dataset_root"], "status": manifest["reference_status"], "references": references})
    write_json(Path(run_dir) / "generation_targets_manifest.json", {"manifest_fingerprint": manifest["fingerprint"],
               "dataset_root": manifest["dataset_root"], "target_count": len(targets), "targets": targets,
               "note": "Reserved identities only. Generation is a separate stage; no target is replaced on failure."})


def _evaluate(args, cfg, parser):
    from scripts.classifier.evaluation import evaluation_options, run_frozen_evaluation
    run_dir = args.run_dir or getattr(cfg, "CLASSIFIER_EVALUATION_RUN_DIR", None)
    if run_dir is None:
        parser.error("Evaluation requires --run-dir or CLASSIFIER_EVALUATION_RUN_DIR.")
    run_frozen_evaluation(run_dir, args.evaluate_split, evaluation_options(cfg))


def _evaluate_generated(args, cfg, parser):
    from scripts.classifier.evaluation import generated_evaluation_options, run_generated_evaluation
    run_generated_evaluation(args.generation_run or cfg.GENERATED_TEST_EVALUATION_RUN_DIR,
                             args.generated_dataset_dir or cfg.GENERATED_TEST_DATASET_DIR,
                             args.run_dir or cfg.CLASSIFIER_EVALUATION_RUN_DIR, generated_evaluation_options(cfg))


def _compare_paired(args, cfg, parser):
    from scripts.classifier.evaluation import paired_evaluation_options, run_paired_evaluation
    run_paired_evaluation(args.generation_run or cfg.GENERATED_TEST_EVALUATION_RUN_DIR,
                          args.generated_dataset_dir or cfg.GENERATED_TEST_DATASET_DIR,
                          args.run_dir or cfg.CLASSIFIER_EVALUATION_RUN_DIR,
                          args.real_evaluation_dir or cfg.PAIRED_EVALUATION_REAL_DIR,
                          args.generated_evaluation_dir or cfg.PAIRED_EVALUATION_GENERATED_DIR, paired_evaluation_options(cfg))


def _report_summary(args, cfg, parser):
    from scripts.classifier.reports import run_summary_report
    run_summary_report(args.paired_report_dir or cfg.SUMMARY_REPORT_PAIRED_DIR,
                       args.summary_output or cfg.SUMMARY_REPORT_OUTPUT_PATH,
                       seed=cfg.SUMMARY_REPORT_EXAMPLE_SEED, per_slide=cfg.SUMMARY_REPORT_EXAMPLES_PER_SLIDE)


def _analyze_keypoints(args, cfg, parser):
    from scripts.pose_audit.pipeline import run_pose_audit
    run_pose_audit(cfg)


def _review_pairs(args, cfg, parser):
    from scripts.pose_audit.report import build_pair_gallery
    build_pair_gallery(cfg)


def _rerun_errors(args, cfg, parser):
    from scripts.keypoint_rerun.pipeline import run_keypoint_rerun
    run_keypoint_rerun(cfg, args.rerun_dir)


def _rerun_variants(args, cfg, parser):
    from scripts.keypoint_rerun.pipeline import run_keypoint_variants
    run_keypoint_variants(cfg, args.variant_run_dir)


# stage -> (accepted override arguments, requires --evaluate-split test, runner)
SAVED_RESULT_STAGES = {
    "evaluate": (("run_dir",), False, _evaluate),
    "evaluate-generated": (("generation_run", "generated_dataset_dir", "run_dir"), False, _evaluate_generated),
    "compare-paired": (SOURCE_OVERRIDES, True, _compare_paired),
    "report-summary": (REPORT_OVERRIDES, True, _report_summary),
    "analyze-keypoints": ((), True, _analyze_keypoints),
    "review-pairs": ((), True, _review_pairs),
    "rerun-errors": (("rerun_dir",), True, _rerun_errors),
    "rerun-variants": (("variant_run_dir",), True, _rerun_variants),
}


def run_classifier_mode(argv, cfg):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("prepare", "train", "evaluate", "evaluate-generated", "compare-paired", "report-summary", "analyze-keypoints", "rerun-errors", "rerun-variants", "review-pairs"), default="train")
    parser.add_argument("--rerun-dir", type=Path, help="rerun-errors: resume an interrupted 402-image run.")
    parser.add_argument("--variant-run-dir", type=Path, help="rerun-variants: resume an interrupted detector variant run.")
    parser.add_argument("--paired-report-dir", type=Path, help="report-summary: completed paired evaluation directory.")
    parser.add_argument("--summary-output", type=Path, help="report-summary: new compact PDF path; existing files are preserved.")
    parser.add_argument("--generation-run", type=Path, help="Generated evaluation/pairing: source generated-test run.")
    parser.add_argument("--generated-dataset-dir", type=Path, help="Generated evaluation/pairing: current raw generated class storage.")
    parser.add_argument("--real-evaluation-dir", type=Path, help="compare-paired: completed original-test evaluation.")
    parser.add_argument("--generated-evaluation-dir", type=Path, help="compare-paired: completed generated-image evaluation.")
    parser.add_argument("--run-dir", type=Path, help="Prepared/existing classifier run; evaluate defaults to config's frozen run.")
    parser.add_argument("--manifest", type=Path, help="Reuse an immutable split manifest in a new run.")
    parser.add_argument("--resume", action="store_true", help="Resume last completed epoch using the saved run configuration.")
    parser.add_argument("--evaluate-split", choices=("validation", "test"), default=getattr(cfg, "CLASSIFIER_EVALUATION_SPLIT", "test"))
    parser.add_argument("--dataset-dir", type=Path)
    parser.add_argument("--samples-per-class", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--device")
    args = parser.parse_args(argv)
    settings = classifier_settings(cfg)
    if args.resume and (not args.run_dir or args.stage != "train"):
        parser.error("--resume requires --run-dir and --stage train.")
    if args.stage in SAVED_RESULT_STAGES:
        allowed, test_only, runner = SAVED_RESULT_STAGES[args.stage]
        all_overrides = TRAINING_OVERRIDES + SOURCE_OVERRIDES + REPORT_OVERRIDES + RESUME_OVERRIDES
        used = [key for key in all_overrides if key not in allowed and getattr(args, key) is not None]
        if used or (test_only and args.evaluate_split != "test"):
            parser.error(f"--stage {args.stage} does not accept: {', '.join('--' + k.replace('_', '-') for k in used) or '--evaluate-split'}. "
                         "Its defaults live in scripts/config.py.")
        try:
            runner(args, cfg, parser)
            return 0
        except (Exception, KeyboardInterrupt) as exc:
            print(f"{args.stage} error: {type(exc).__name__}: {exc}", flush=True)
            return 130 if isinstance(exc, KeyboardInterrupt) else 1
    used = [key for key in SOURCE_OVERRIDES[:-1] + REPORT_OVERRIDES + RESUME_OVERRIDES if getattr(args, key) is not None]
    if used:
        parser.error(f"{', '.join('--' + k.replace('_', '-') for k in used)} do not apply to --stage {args.stage}.")
    if args.run_dir:
        run_dir = args.run_dir.expanduser().resolve()
        saved = read_json(run_dir / "run_config.json")
        settings = dict(saved["settings"])
        weights_dir = Path(saved["weights_dir"])
        if any(v is not None for v in (args.manifest, args.dataset_dir, args.samples_per_class)):
            parser.error("Existing runs retain their original dataset and split manifest.")
        if args.stage == "prepare":
            parser.error("Prepare always creates a new run; existing manifests are immutable.")
        if args.stage == "train" and not args.resume and (weights_dir / "last.pt").exists():
            parser.error("This run already has checkpoints. Use --resume or create a new run.")
    else:
        run_dir = Path(settings["output_dir"]) / f"{timestamp(cfg.RUN_TIMEZONE)}_resnet18_A-Z"
        weights_dir = Path(settings["weights_dir"]) / run_dir.name
    for key in ("epochs", "batch_size", "num_workers", "device", "samples_per_class", "dataset_dir"):
        value = getattr(args, key)
        if value is not None:
            settings[key] = str(value.resolve()) if isinstance(value, Path) else value
    if args.resume:
        original = saved["settings"]
        for key in original:
            if key != "epochs" and settings[key] != original[key]:
                parser.error(f"Resume cannot change {key}.")
    try:
        validate_settings(settings)
    except (ValueError, KeyError) as exc:
        parser.error(str(exc))
    if not args.run_dir:
        run_dir.mkdir(parents=True, exist_ok=False)
    manifest_path = run_dir / "split_manifest.json"
    state = {"status": "preparing", "stage": args.stage}
    print(f"Classifier run: {run_dir}", flush=True)
    try:
        if args.stage != "evaluate":
            write_json(run_dir / "run_config.json", {"settings": settings, "weights_dir": str(weights_dir.resolve()),
                       "task": "classifier", "architecture": "resnet18", "initialization": "ImageNet IMAGENET1K_V1",
                       "test_used_for_checkpoint_selection": False})
            write_json(run_dir / "status.json", state)
        if manifest_path.exists():
            manifest = load_manifest(manifest_path, verify_files=True, splits=("train", "validation"))
        elif args.manifest:
            manifest = load_manifest(args.manifest, verify_files=True, splits=("train", "validation"))
            write_json(manifest_path, manifest)
            for key, source in (("dataset_dir", "dataset_root"), ("samples_per_class", "samples_per_class"),
                                ("split_ratios", "ratios"), ("split_seed", "seed"), ("reference_seed", "reference_seed")):
                settings[key] = manifest[source]
            write_json(run_dir / "run_config.json", {"settings": settings, "weights_dir": str(weights_dir.resolve()),
                       "task": "classifier", "architecture": "resnet18", "initialization": "ImageNet IMAGENET1K_V1",
                       "test_used_for_checkpoint_selection": False})
        else:
            manifest = prepare_split_manifest(settings["dataset_dir"], settings["classes"], settings["samples_per_class"],
                                              settings["split_ratios"], settings["split_seed"], settings["reference_seed"], manifest_path)
        if args.stage != "evaluate":
            write_split_exports(run_dir, manifest)
        if args.stage == "prepare":
            write_json(run_dir / "status.json", {"status": "prepared", "stage": "prepare", "manifest_fingerprint": manifest["fingerprint"]})
            print(f"Prepared immutable splits: {manifest_path}", flush=True)
            return 0
        if args.stage == "train":
            from scripts.classifier.training import train_classifier
            write_json(run_dir / "status.json", {"status": "training", "stage": "train"})
            summary = train_classifier(manifest, settings, run_dir, weights_dir, resume=args.resume)
            write_json(run_dir / "status.json", {"status": "completed", "stage": "train", "best_checkpoint": summary["best_checkpoint"]})
    except (Exception, KeyboardInterrupt) as exc:
        if args.stage != "evaluate":
            write_json(run_dir / "status.json", {"status": "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                       "stage": args.stage, "error": f"{type(exc).__name__}: {exc}"})
        print(f"Classifier error: {type(exc).__name__}: {exc}", flush=True)
        return 130 if isinstance(exc, KeyboardInterrupt) else 1
    return 0
