"""Frozen-checkpoint evaluation of original or generated images, and same-ID paired comparison."""
from collections import Counter
import gc
import hashlib
from pathlib import Path

import numpy as np
import torch

from scripts.classifier.data import make_generated_loader, make_loader, make_preprocessor
from scripts.classifier.generated_sources import prepare_generated_source, prepare_paired_source
from scripts.classifier.metrics import compute_paired_metrics, evaluate_classifier, write_confusion_matrices, write_evaluation
from scripts.classifier.reports import write_evaluation_report, write_paired_report
from scripts.classifier.splits import load_manifest
from scripts.classifier.training import build_classifier
from scripts.data.io_utils import file_sha256, json_digest, read_json, timestamp, write_json


def _nonnegative_int_options(options, keys, *, positive=()):
    for key in keys:
        minimum = 1 if key in positive else 0
        if isinstance(options[key], bool) or not isinstance(options[key], int) or options[key] < minimum:
            raise ValueError(f"Invalid option: {key}")


def _release_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- frozen model
def evaluation_options(cfg):
    return {"cache_images": cfg.CLASSIFIER_EVALUATION_CACHE_IMAGES,
            "device": cfg.CLASSIFIER_EVALUATION_DEVICE,
            "preview_per_class": cfg.CLASSIFIER_EVALUATION_PREVIEW_PER_CLASS,
            "low_confidence_count": cfg.CLASSIFIER_EVALUATION_LOW_CONFIDENCE_COUNT,
            "max_error_previews": cfg.CLASSIFIER_EVALUATION_MAX_ERROR_PREVIEWS,
            "timezone": cfg.RUN_TIMEZONE}


def generated_evaluation_options(cfg):
    return {"device": cfg.GENERATED_EVALUATION_DEVICE, "batch_size": cfg.GENERATED_EVALUATION_BATCH_SIZE,
            "num_workers": cfg.GENERATED_EVALUATION_NUM_WORKERS, "output_dir": str(cfg.GENERATED_EVALUATION_OUTPUT_DIR),
            "preview_per_class": cfg.GENERATED_EVALUATION_PREVIEW_PER_CLASS,
            "low_confidence_count": cfg.GENERATED_EVALUATION_LOW_CONFIDENCE_COUNT,
            "max_error_previews": cfg.GENERATED_EVALUATION_MAX_ERROR_PREVIEWS, "timezone": cfg.RUN_TIMEZONE}


def paired_evaluation_options(cfg):
    return {"output_dir": str(cfg.PAIRED_EVALUATION_OUTPUT_DIR), "cases_per_group": cfg.PAIRED_EVALUATION_CASES_PER_GROUP,
            "preview_per_class": cfg.PAIRED_EVALUATION_PREVIEW_PER_CLASS, "timezone": cfg.RUN_TIMEZONE}


def model_state_sha256(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def load_frozen_classifier(run_dir, manifest, *, device=None):
    run_dir = Path(run_dir)
    snapshot = read_json(run_dir / "run_config.json")
    path = Path(snapshot["weights_dir"]) / "best.pt"
    digest = file_sha256(path)
    training_summary = read_json(run_dir / "training_summary.json")
    if digest != training_summary["best_checkpoint_sha256"]:
        raise ValueError("best.pt no longer matches the model selected by validation.")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (checkpoint.get("architecture") != "resnet18" or checkpoint.get("classes") != manifest["classes"]
            or checkpoint.get("class_to_idx") != manifest["class_to_idx"]
            or checkpoint.get("manifest_fingerprint") != manifest["fingerprint"]
            or checkpoint.get("selection_split") != "validation"):
        raise ValueError("Frozen checkpoint architecture/class mapping/split provenance mismatch.")
    settings = dict(checkpoint["settings"])
    for key in ("image_size", "normalize_mean", "normalize_std", "classes", "dataset_dir"):
        if settings[key] != snapshot["settings"][key]:
            raise ValueError(f"Saved preprocessing/data configuration changed: {key}")
    if Path(settings["dataset_dir"]).resolve() != Path(manifest["dataset_root"]).resolve():
        raise ValueError("Checkpoint source dataset and manifest differ.")
    settings["device"] = device or settings["device"]
    resolved_device = torch.device(settings["device"])
    if resolved_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Frozen classifier requested CUDA but CUDA is unavailable.")
    torch.set_num_threads(settings["cpu_threads"])
    model = build_classifier()
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval().requires_grad_(False).to(resolved_device)
    provenance = {"checkpoint": str(path.resolve()), "checkpoint_sha256": digest,
                  "epoch": checkpoint["epoch"], "manifest_fingerprint": manifest["fingerprint"],
                  "selection_split": "validation", "checkpoint_updated": False,
                  "frozen_parameters": all(not p.requires_grad for p in model.parameters()),
                  "model_eval_mode": not model.training}
    return model, settings, provenance


def _split_probabilities(predictions, expected_shape):
    probabilities = np.asarray([row.pop("class_probabilities") for row in predictions], dtype=np.float32)
    if probabilities.shape != expected_shape or not np.isfinite(probabilities).all():
        raise RuntimeError("Invalid class probability matrix.")
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-5)
    return probabilities


# ---------------------------------------------------------------- phase 1: original test
def run_frozen_evaluation(run_dir, split, options):
    run_dir = Path(run_dir).expanduser().resolve()
    if split not in ("validation", "test"):
        raise ValueError("Frozen evaluation supports validation or test only.")
    _nonnegative_int_options(options, ("preview_per_class", "low_confidence_count", "max_error_previews"))
    snapshot = read_json(run_dir / "run_config.json")
    checkpoint_path = Path(snapshot["weights_dir"]) / "best.pt"
    protected = [checkpoint_path] + [run_dir / name for name in (
        "run_config.json", "split_manifest.json", "training_summary.json", "history.json",
        "reference_manifest.json", "generation_targets_manifest.json") if (run_dir / name).is_file()]
    before = {str(p): file_sha256(p) for p in protected}
    print(f"Verifying frozen {split} sources against the saved split manifest...", flush=True)
    manifest = load_manifest(run_dir / "split_manifest.json", verify_files=True, splits=(split,))
    records = [r for r in manifest["records"] if r["split"] == split]
    destination = run_dir / ("evaluation_" + split)
    if destination.exists():
        destination = run_dir / f"evaluation_{split}_{timestamp(options['timezone'])}"
    destination.mkdir(parents=True, exist_ok=False)
    print(f"Frozen evaluation: {destination}", flush=True)
    write_json(destination / "status.json", {"status": "evaluating", "split": split, "expected_count": len(records)})
    model = None
    try:
        model, settings, provenance = load_frozen_classifier(run_dir, manifest, device=options["device"])
        settings["cache_images"] = options["cache_images"]
        state_before = model_state_sha256(model)
        loader = make_loader(manifest, split, settings)
        metrics, predictions = evaluate_classifier(model, loader, make_preprocessor(settings), settings["device"],
            manifest["classes"], settings["amp"] and settings["device"].startswith("cuda"), include_scores=True)
        expected = {r["sample_id"]: r for r in records}
        if len(predictions) != len(expected) or {r["sample_id"] for r in predictions} != set(expected):
            raise RuntimeError("Evaluation did not produce exactly one prediction for every selected sample.")
        for row in predictions:
            original = expected[row["sample_id"]]
            if row["path"] != original["path"] or row["true_label"] != original["class_label"] or row["is_reference"] != original["is_reference"]:
                raise RuntimeError("Prediction identity/ground truth differs from immutable split manifest.")
            row["source_sha256"] = original["sha256"]
        probabilities = _split_probabilities(predictions, (len(records), len(manifest["classes"])))
        state_after = model_state_sha256(model)
        unchanged = {str(p): file_sha256(p) == before[str(p)] for p in protected}
        if state_before != state_after or not all(unchanged.values()):
            raise RuntimeError("Frozen model state or original artifacts changed during inference.")
        counts = Counter(row["true_label"] for row in predictions)
        references = sum(row["is_reference"] for row in predictions)
        provenance.update(evaluation_split=split, dataset_root=manifest["dataset_root"],
                          classes=manifest["classes"], image_size=settings["image_size"],
                          normalize_mean=settings["normalize_mean"], normalize_std=settings["normalize_std"],
                          device=settings["device"], amp=settings["amp"] and settings["device"].startswith("cuda"),
                          image_cache_used=options["cache_images"], checkpoint_sha256_after=file_sha256(checkpoint_path),
                          model_state_sha256_before=state_before, model_state_sha256_after=state_after,
                          original_artifacts_unchanged=unchanged)
        write_evaluation(destination, metrics, predictions, context=provenance)
        np.save(destination / "class_probabilities.npy", probabilities, allow_pickle=False)
        write_json(destination / "evaluation_config.json", {"model_and_preprocessing": settings,
                   "report_options": options, "provenance": provenance, "split_limitations": manifest["limitations"]})
        write_evaluation_report(destination, metrics, predictions, manifest["dataset_root"], options, context=provenance)
        summary = {"status": "completed", "split": split, "evaluation_role": "Real_all" if split == "test" else "validation",
                   "sample_count": len(predictions), "expected_count": len(records), "failed_count": 0,
                   "correct_count": sum(r["correct"] for r in predictions), "class_counts": dict(counts),
                   "reference_count": references, "non_reference_count": len(predictions)-references,
                   "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"], "weighted_f1": metrics["weighted_f1"],
                   "checkpoint_epoch": provenance["epoch"], "checkpoint_sha256": provenance["checkpoint_sha256"],
                   "checkpoint_unchanged": True, "model_state_unchanged": True,
                   "manifest_fingerprint": manifest["fingerprint"], "training_performed": False,
                   "generation_performed": False, "report_dir": str(destination),
                   "split_limitations": manifest["limitations"]}
        write_json(destination / "evaluation_summary.json", summary)
        write_json(destination / "status.json", {"status": "completed", "split": split, "sample_count": len(predictions)})
        print(f"{split}: {summary['correct_count']}/{len(predictions)}, accuracy={metrics['accuracy']:.6%}, macro_f1={metrics['macro_f1']:.9f}", flush=True)
        print(f"Report: {destination / 'report.pdf'}", flush=True)
        return summary
    except (Exception, KeyboardInterrupt) as exc:
        write_json(destination / "status.json", {"status": "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                   "split": split, "expected_count": len(records), "error": f"{type(exc).__name__}: {exc}"})
        raise
    finally:
        model = None
        _release_gpu()


# ---------------------------------------------------------------- phase 3: generated images
def run_generated_evaluation(generation_run, dataset_root, classifier_run, options):
    _nonnegative_int_options(options, ("batch_size", "num_workers", "preview_per_class", "low_confidence_count",
                                       "max_error_previews"), positive=("batch_size",))
    source = prepare_generated_source(generation_run, dataset_root, classifier_run)
    manifest, records, state = source["original_manifest"], source["records"], source["state"]
    destination = Path(options["output_dir"]).resolve() / Path(source["generation_run"]).name / timestamp(options["timezone"])
    destination.mkdir(parents=True, exist_ok=False)
    print(f"Generated evaluation: {destination}", flush=True)
    write_json(destination / "status.json", {"status": "evaluating", "evaluation_role": "Generated", "expected_count": len(records)})
    write_json(destination / "input_manifest.json", {"generation_run": source["generation_run"],
               "dataset_root": source["dataset_root"], "sample_count": len(records), "input_fingerprint": source["input_fingerprint"],
               "reference_selection": source["reference_selection"], "generation_summary": source["generation_summary"], "records": records})
    write_json(destination / "generation_failures.json",
               [{k: r.get(k, "") for k in ("sample_id", "class_label", "status", "error")}
                for r in state["targets"] if r["class_label"] in state["classes"] and r["status"] != "success"])
    model = None
    try:
        model, settings, provenance = load_frozen_classifier(source["classifier_run"], manifest, device=options["device"])
        if provenance["checkpoint_sha256"] != state["classifier_checkpoint_sha256"]:
            raise ValueError("Loaded classifier is not the frozen classifier associated with generation.")
        before = model_state_sha256(model)
        amp = settings["amp"] and settings["device"].startswith("cuda")
        print(f"Classifying all {len(records)} raw generated images; no masks or training...", flush=True)
        metrics, predictions = evaluate_classifier(model, make_generated_loader(records, settings, options),
            make_preprocessor(settings), settings["device"], manifest["classes"], amp, include_scores=True)
        expected = {r["sample_id"]: r for r in records}
        if len(predictions) != len(expected) or {r["sample_id"] for r in predictions} != set(expected):
            raise RuntimeError("Generated evaluation must produce exactly one prediction per successful target.")
        for row in predictions:
            original = expected[row["sample_id"]]
            if row["path"] != original["path"] or row["true_label"] != original["class_label"] or row["is_reference"]:
                raise RuntimeError("Generated prediction identity or inherited target label changed.")
            row.update(generated_sha256=original["generated_sha256"], source_image=original["source_image"],
                       source_sha256=original["source_sha256"], input_fingerprint=original["input_fingerprint"])
        probabilities = _split_probabilities(predictions, (len(records), 26))
        after = model_state_sha256(model)
        if before != after:
            raise RuntimeError("Classifier parameters or BatchNorm state changed during generated evaluation.")
        unchanged = {p: file_sha256(p) == digest for p, digest in source["protected_hashes"].items()}
        if not all(unchanged.values()):
            raise RuntimeError("Protected classifier/generation/dataset provenance changed during evaluation.")
        planned = source["generation_summary"]["requested_target_count"]
        provenance.update(evaluation_split="generated_test", evaluation_role="Generated", image_kind="Generated",
            generation_run=source["generation_run"], dataset_root=source["dataset_root"],
            role_fingerprint=source["reference_selection"]["role_fingerprint"], input_fingerprint=source["input_fingerprint"],
            classes=manifest["classes"], image_size=settings["image_size"], source_image_size=[256, 256],
            normalize_mean=settings["normalize_mean"], normalize_std=settings["normalize_std"],
            device=settings["device"], amp=amp, image_cache_used=False, augmentation_used=False,
            checkpoint_sha256_after=file_sha256(provenance["checkpoint"]),
            model_state_sha256_before=before, model_state_sha256_after=after,
            original_artifacts_unchanged=unchanged, protected_hashes_before=source["protected_hashes"],
            generated_images_postprocessed=False, training_performed=False, generation_performed=False,
            planned_target_count=planned, generation_coverage=len(records)/planned)
        write_evaluation(destination, metrics, predictions, context=provenance)
        np.save(destination / "class_probabilities.npy", probabilities, allow_pickle=False)
        write_json(destination / "evaluation_config.json", {"model_and_preprocessing": settings, "execution_and_report_options": options,
            "provenance": provenance, "split_limitations": manifest["limitations"]})
        write_evaluation_report(destination, metrics, predictions, source["dataset_root"], options, context=provenance)
        correct = sum(r["correct"] for r in predictions)
        result = {"status": "completed", "evaluation_role": "Generated", "sample_count": len(records),
                  "expected_count": len(records), "correct_count": correct, "incorrect_count": len(records)-correct,
                  "evaluation_failed_count": 0, "class_counts": dict(Counter(r["true_label"] for r in predictions)),
                  "planned_target_count": planned, "generation_status_counts": source["generation_summary"]["status_counts"],
                  "generation_coverage": len(records)/planned, "end_to_end_correct_fraction": correct/planned,
                  "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"], "weighted_f1": metrics["weighted_f1"],
                  "generation_run": source["generation_run"], "dataset_root": source["dataset_root"],
                  "classifier_run": source["classifier_run"], "checkpoint_epoch": provenance["epoch"],
                  "checkpoint_sha256": provenance["checkpoint_sha256"], "manifest_fingerprint": manifest["fingerprint"],
                  "role_fingerprint": provenance["role_fingerprint"], "input_fingerprint": source["input_fingerprint"],
                  "checkpoint_unchanged": True, "model_state_unchanged": True, "reference_count": 0,
                  "training_performed": False, "generation_performed": False, "paired_comparison_performed": False,
                  "report_dir": str(destination), "split_limitations": manifest["limitations"]}
        write_json(destination / "evaluation_summary.json", result)
        write_json(destination / "status.json", {"status": "completed", "evaluation_role": "Generated", "sample_count": len(records)})
        print(f"Generated: {correct}/{len(records)}, accuracy={metrics['accuracy']:.6%}, macro_f1={metrics['macro_f1']:.9f}", flush=True)
        print(f"Report: {destination / 'report.pdf'}", flush=True)
        return result
    except (Exception, KeyboardInterrupt) as exc:
        write_json(destination / "status.json", {"status": "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
            "evaluation_role": "Generated", "expected_count": len(records), "error": f"{type(exc).__name__}: {exc}"})
        raise
    finally:
        model = None
        _release_gpu()


# ---------------------------------------------------------------- phase 4: paired comparison
def run_paired_evaluation(generation_run, dataset_root, classifier_run, real_evaluation, generated_evaluation, options):
    _nonnegative_int_options(options, ("cases_per_group", "preview_per_class"))
    bundle = prepare_paired_source(generation_run, dataset_root, classifier_run, real_evaluation, generated_evaluation)
    source, pairs = bundle["source"], bundle["pairs"]
    destination = Path(options["output_dir"]).resolve() / Path(source["generation_run"]).name / timestamp(options["timezone"])
    destination.mkdir(parents=True, exist_ok=False)
    print(f"Paired comparison: {destination}", flush=True)
    write_json(destination / "status.json", {"status": "comparing", "expected_count": len(pairs)})
    try:
        classes = source["original_manifest"]["classes"]
        stats = compute_paired_metrics(pairs, classes, source["state"])
        generated_summary = bundle["generated_evaluation"]["summary"]
        for key in ("accuracy", "macro_f1", "weighted_f1"):
            if abs(stats["generated"][key] - generated_summary[key]) > 1e-12:
                raise RuntimeError("Paired generated metrics differ from phase 3.")
        write_json(destination / "paired_predictions.json", pairs)
        write_json(destination / "per_class_comparison.json", stats["per_class"])
        failures = [r for r in source["state"]["targets"] if r["class_label"] in source["state"]["classes"] and r["status"] != "success"]
        write_json(destination / "generation_failures.json",
                   [{k: r.get(k, "") for k in ("sample_id", "class_label", "status", "error")} for r in failures])
        comparison = [{"dataset": label, **{k: values[k] for k in ("sample_count", "accuracy", "macro_f1", "weighted_f1")}}
                      for label, values in (("Real_all", bundle["real_evaluation"]["metrics"]), ("Real_paired", stats["real_paired"]), ("Generated", stats["generated"]))]
        for label in ("real_paired", "generated"):
            write_json(destination / label / "metrics.json", stats[label])
            write_confusion_matrices(destination / label, stats[label])
        pair_digest = json_digest([(r["sample_id"], r["real_sha256"], r["generated_sha256"]) for r in pairs])
        provenance = {"generation_run": source["generation_run"], "dataset_root": source["dataset_root"],
            "classifier_run": source["classifier_run"], "real_evaluation": bundle["real_evaluation"]["directory"],
            "generated_evaluation": bundle["generated_evaluation"]["directory"],
            "checkpoint_sha256": source["state"]["classifier_checkpoint_sha256"],
            "manifest_fingerprint": source["original_manifest"]["fingerprint"],
            "role_fingerprint": source["reference_selection"]["role_fingerprint"],
            "generated_input_fingerprint": source["input_fingerprint"], "paired_input_fingerprint": pair_digest,
            "paired_sample_ids": [r["sample_id"] for r in pairs], "options": options, "protected_hashes_before": bundle["protected_hashes"]}
        write_json(destination / "comparison_manifest.json", provenance)
        result = {"status": "completed", "paired_count": len(pairs), "real_all_count": bundle["real_evaluation"]["metrics"]["sample_count"],
            "checkpoint_sha256": provenance["checkpoint_sha256"], "manifest_fingerprint": provenance["manifest_fingerprint"],
            "role_fingerprint": provenance["role_fingerprint"], "paired_input_fingerprint": pair_digest,
            "metrics": {r["dataset"]: {k: v for k, v in r.items() if k != "dataset"} for r in comparison},
            "deltas": stats["deltas"], "accuracy_delta_percentage_points": stats["accuracy_delta_percentage_points"],
            "transition_counts": stats["transition_counts"], "transition_matrix": stats["transition_matrix"],
            "prediction_changed_count": stats["prediction_changed_count"], "mean_target_probability_delta": stats["mean_target_probability_delta"],
            "paired_original_reference_count": sum(r["was_reference_in_original_evaluation"] for r in pairs),
            "planned_target_count": generated_summary["planned_target_count"], "generation_failed_count": len(failures),
            "generation_coverage": len(pairs)/generated_summary["planned_target_count"],
            "end_to_end_correct_fraction": sum(r["generated_correct"] for r in pairs)/generated_summary["planned_target_count"],
            "training_performed": False, "generation_performed": False, "classification_inference_performed": False,
            "report_dir": str(destination)}
        result.update(write_paired_report(destination, bundle, stats, result, options))
        unchanged = {p: file_sha256(p) == digest for p, digest in bundle["protected_hashes"].items()}
        if not all(unchanged.values()):
            raise RuntimeError("Source classifier/generation/evaluation artifacts changed during comparison.")
        result["source_artifacts_unchanged"] = True
        write_json(destination / "comparison_summary.json", result)
        write_json(destination / "status.json", {"status": "completed", "paired_count": len(pairs)})
        print(f"Paired transitions: {result['transition_counts']}; accuracy delta={result['accuracy_delta_percentage_points']:+.6f} pp", flush=True)
        print(f"Report: {destination / 'report.pdf'}", flush=True)
        return result
    except (Exception, KeyboardInterrupt) as exc:
        write_json(destination / "status.json", {"status": "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", "error": f"{type(exc).__name__}: {exc}"})
        raise
