"""Validate generated identities and join them with saved original predictions."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import numpy as np
from scripts.classifier.metrics import compute_metrics
from scripts.classifier.splits import load_manifest, resolve_source
from scripts.data.io_utils import file_sha256, json_digest, read_json
from scripts.generated_test.manifest import asset, generated_records, restore_journal, select_reference_roles, summary


def prepare_generated_source(generation_run, dataset_root, classifier_run):
    generation_run, dataset_root, classifier_run = (Path(p).expanduser().resolve() for p in (
        generation_run, dataset_root, classifier_run))
    saved = read_json(generation_run / "generation_manifest.json")
    if saved.get("source_type") != "generated_test" or saved.get("schema_version") != 1:
        raise ValueError("Expected a generated-test run, schema 1.")
    state = restore_journal(generation_run, deepcopy(saved))
    if saved["references"] != state["references"] or saved["targets"] != state["targets"]:
        raise ValueError("Completed generation manifest and journal disagree.")
    counts = summary(state)
    if state["status"] not in ("completed", "completed_with_failures") or counts["pending_count"]:
        raise ValueError("Finish the generation run before phase-3 evaluation.")
    if Path(state["source_run"]).resolve() != classifier_run:
        raise ValueError("Classifier run differs from the generation source.")
    if asset(generation_run, "classes") != dataset_root:
        raise ValueError("Generated dataset path differs from the registered class storage.")
    print("Checking classifier/split provenance and fixed generated identities...", flush=True)
    original = load_manifest(classifier_run / "split_manifest.json")
    if state["manifest_fingerprint"] != original["fingerprint"]:
        raise ValueError("Generation and classifier split fingerprints differ.")
    role = state.get("reference_selection", {"policy": "frozen_manifest"})
    receipt = read_json(generation_run / "reference_selection.json") if role["policy"] == "first_valid_test" else None
    references, targets, derived = select_reference_roles(original, role["policy"], receipt,
                                                         role.get("selected_references") if role["policy"] == "fixed_test" else None)
    if state.get("reference_selection") is not None and role != derived:
        raise ValueError("Generation reference/target role fingerprint changed.")
    location_path = generation_run / "asset_locations.json"
    if location_path.is_file():
        location = read_json(location_path)
        if (location["generation_manifest_sha256"] != file_sha256(generation_run / "generation_manifest.json")
                or location["manifest_fingerprint"] != original["fingerprint"]
                or location["role_fingerprint"] != derived["role_fingerprint"]):
            raise ValueError("Registered generation provenance changed after relocation.")
    if set(state["references"]) != set(references):
        raise ValueError("Generated reference classes changed.")
    expected = {r["sample_id"]: r for r in targets}
    if len(state["targets"]) != len(expected) or {r["sample_id"] for r in state["targets"]} != set(expected):
        raise ValueError("Generation target membership changed.")
    for row in list(state["references"].values()) + state["targets"]:
        item = references[row["class_label"]] if row["is_reference"] else expected[row["sample_id"]]
        if any(row[k] != value for k, value in item.items()):
            raise ValueError(f"Generated target label/identity changed: {row['sample_id']}")
        if Path(row["source_image"]).resolve() != resolve_source(item, original["dataset_root"]):
            raise ValueError("Generated target original-image provenance changed.")
    for path, digest in state["source_artifact_hashes"].items():
        if file_sha256(path) != digest:
            raise ValueError(f"Protected classifier/test artifact changed: {path}")
    for path, digest in state.get("role_artifact_hashes", {}).items():
        if file_sha256(asset(generation_run, path)) != digest:
            raise ValueError(f"Generation role export changed: {path}")
    baseline = read_json(classifier_run / "evaluation_test/evaluation_summary.json")
    if (baseline["status"] != "completed" or baseline["evaluation_role"] != "Real_all"
            or baseline["sample_count"] != sum(r["split"] == "test" for r in original["records"])
            or baseline["checkpoint_sha256"] != state["classifier_checkpoint_sha256"]
            or baseline["manifest_fingerprint"] != original["fingerprint"]):
        raise ValueError("Original test baseline and generation classifier differ.")
    print(f"Verifying {counts['success_count']} raw PNGs in {dataset_root}...", flush=True)
    records = generated_records(generation_run, verify=True, state=state)
    if not records or len(records) != counts["success_count"]:
        raise ValueError("Raw generated record count differs from the successful identities.")
    for row in records:
        path = Path(row["generated_image"])
        if path.parent != dataset_root / row["class_label"] / ("generated_" + row["class_label"]):
            raise ValueError("Only raw PNGs inside class/generated_class may be evaluated.")
        row.update(path=path.relative_to(dataset_root).as_posix(), is_reference=False)
    disk = {p.resolve() for c in state["classes"] for p in (dataset_root / c / ("generated_" + c)).glob("*.png")}
    if disk != {Path(r["generated_image"]) for r in records}:
        raise ValueError("Raw PNG folders contain missing or untracked images.")
    index_path = dataset_root / "generated_dataset_manifest.json"
    if index_path.is_file():
        index = read_json(index_path)
        indexed = {r["sample_id"]: r for r in index["records"]}
        if (index["sample_count"] != len(records) or len(index["records"]) != len(records)
                or set(indexed) != {r["sample_id"] for r in records}
                or index["manifest_fingerprint"] != original["fingerprint"]
                or index["role_fingerprint"] != derived["role_fingerprint"]
                or Path(index["dataset_root"]).resolve() != dataset_root
                or Path(index["generation_run"]).resolve() != generation_run):
            raise ValueError("Relocated dataset index differs from the generation run.")
        for row in records:
            item = indexed[row["sample_id"]]
            if any(item[k] != row[k] for k in ("class_label", "label_index", "source_image", "source_sha256", "generated_sha256", "input_fingerprint")) or item["generated_image"] != row["path"]:
                raise ValueError("Relocated dataset index identity changed.")
    paths = set(state["source_artifact_hashes"])
    paths.update(str(generation_run / name) for name in ("generation_manifest.json", "generation_summary.json",
                 "reference_manifest.json", "generation_targets_manifest.json", "asset_locations.json",
                 "relocation_validation.json", "completion_audit.json") if (generation_run / name).is_file())
    if index_path.is_file():
        paths.add(str(index_path))
    history = classifier_run / "history.json"
    if history.is_file():
        paths.add(str(history))
    protected = {p: file_sha256(p) for p in sorted(paths)}
    return {"generation_run": str(generation_run), "dataset_root": str(dataset_root), "classifier_run": str(classifier_run),
            "original_manifest": original, "state": state, "records": records, "generation_summary": counts,
            "reference_selection": derived, "protected_hashes": protected,
            "input_fingerprint": json_digest([(r["sample_id"], r["generated_sha256"], r["input_fingerprint"]) for r in records])}


def _load_evaluation(directory, expected, classes, role, checkpoint_sha, split_fingerprint):
    directory = Path(directory).resolve()
    names = ["evaluation_summary.json", "metrics.json", "predictions.json", "class_probabilities.npy"]
    protected = {str(directory / name): file_sha256(directory / name) for name in names}
    for name in ("input_manifest.json", "evaluation_config.json", "generation_failures.json"):
        if (directory / name).is_file():
            protected[str(directory / name)] = file_sha256(directory / name)
    summary = read_json(directory / "evaluation_summary.json")
    saved_metrics = read_json(directory / "metrics.json")
    context = saved_metrics["context"]
    if (summary["status"] != "completed" or summary["evaluation_role"] != role
            or summary["checkpoint_sha256"] != checkpoint_sha or summary["manifest_fingerprint"] != split_fingerprint
            or not summary.get("checkpoint_unchanged") or not summary.get("model_state_unchanged")
            or summary.get("failed_count", 0) or summary.get("evaluation_failed_count", 0)):
        raise ValueError(f"{role} evaluation status/checkpoint/split differs from the paired source.")
    if (context["checkpoint_sha256"] != checkpoint_sha or context["checkpoint_sha256_after"] != checkpoint_sha
            or context["model_state_sha256_before"] != context["model_state_sha256_after"]
            or not context.get("frozen_parameters") or not context.get("model_eval_mode")
            or context["classes"] != classes or saved_metrics["classes"] != classes):
        raise ValueError(f"{role} evaluation did not use the same frozen classifier/classes.")
    rows = read_json(directory / "predictions.json")
    if len(rows) != len(expected) or {r["sample_id"] for r in rows} != set(expected):
        raise ValueError(f"{role} predictions must contain every expected identity exactly once.")
    probabilities = np.load(directory / "class_probabilities.npy", allow_pickle=False)
    if (probabilities.shape != (len(rows), len(classes)) or not np.isfinite(probabilities).all()
            or np.any(probabilities < 0) or np.any(probabilities > 1)):
        raise ValueError(f"Invalid {role} probability matrix.")
    if not np.allclose(probabilities.sum(axis=1), 1, atol=1e-5):
        raise ValueError(f"{role} probabilities do not sum to one.")
    index = {c: i for i, c in enumerate(classes)}
    scored = {}
    true, predicted = [], []
    for position, row in enumerate(rows):
        item = expected[row["sample_id"]]
        if (row["true_label"] != item["class_label"] or row["path"] != item["path"]
                or row["is_reference"] != item["is_reference"]):
            raise ValueError(f"{role} prediction label/path/role differs from its source identity.")
        fields = {"source_sha256": item["sha256"]} if role == "Real_all" else {
            "source_sha256": item["source_sha256"], "generated_sha256": item["generated_sha256"],
            "input_fingerprint": item["input_fingerprint"]}
        if any(row.get(k) != value for k, value in fields.items()):
            raise ValueError(f"{role} prediction source/image hash changed.")
        score = probabilities[position]
        inferred = int(score.argmax())
        actual = index[row["true_label"]]
        if (row["predicted_label"] != classes[inferred] or type(row["correct"]) is not bool
                or row["correct"] != (actual == inferred) or not np.isfinite(row["confidence"])
                or abs(float(score[inferred]) - row["confidence"]) > 1e-7):
            raise ValueError(f"{role} predictions do not agree with saved probabilities.")
        top = np.argsort(-score, kind="stable")[:3]
        if (len(row["top3"]) != 3 or [p["label"] for p in row["top3"]] != [classes[k] for k in top]
                or any(abs(p["probability"] - float(score[k])) > 1e-7 for p, k in zip(row["top3"], top))):
            raise ValueError(f"{role} Top-3 scores changed.")
        scored[row["sample_id"]] = dict(row, target_probability=float(score[actual]))
        true.append(actual)
        predicted.append(inferred)
    calculated = compute_metrics(true, predicted, classes)
    if summary["sample_count"] != len(rows) or summary["correct_count"] != sum(r["correct"] for r in rows):
        raise ValueError(f"{role} evaluation sample counts changed.")
    if saved_metrics["sample_count"] != len(rows) or summary["class_counts"] != dict(Counter(r["true_label"] for r in rows)):
        raise ValueError(f"{role} saved class counts changed.")
    for key in ("accuracy", "macro_f1", "weighted_f1"):
        if abs(calculated[key] - summary[key]) > 1e-12 or abs(calculated[key] - saved_metrics[key]) > 1e-12:
            raise ValueError(f"{role} saved {key} differs from its predictions.")
    if not np.array_equal(calculated["confusion_matrix"], saved_metrics["confusion_matrix"]):
        raise ValueError(f"{role} saved confusion matrix changed.")
    if not np.allclose(calculated["confusion_matrix_normalized_true"], saved_metrics["confusion_matrix_normalized_true"], atol=1e-12):
        raise ValueError(f"{role} saved normalized confusion matrix changed.")
    for label in classes:
        if any(abs(calculated["classification_report"][label][k] - saved_metrics["classification_report"][label][k]) > 1e-12
               for k in ("precision", "recall", "f1-score", "support")):
            raise ValueError(f"{role} saved per-class metrics changed.")
    return {"directory": str(directory), "summary": summary, "metrics": calculated,
            "context": context, "predictions": scored, "protected_hashes": protected}


def prepare_paired_source(generation_run, dataset_root, classifier_run, real_evaluation, generated_evaluation):
    source = prepare_generated_source(generation_run, dataset_root, classifier_run)
    manifest, state = source["original_manifest"], source["state"]
    original = {r["sample_id"]: r for r in manifest["records"] if r["split"] == "test"}
    expected_generated = {r["sample_id"]: r for r in source["records"]}
    sha = state["classifier_checkpoint_sha256"]
    real = _load_evaluation(real_evaluation, original, manifest["classes"], "Real_all", sha, manifest["fingerprint"])
    generated = _load_evaluation(generated_evaluation, expected_generated, manifest["classes"], "Generated", sha, manifest["fingerprint"])
    for key in ("image_size", "normalize_mean", "normalize_std", "amp"):
        if real["context"][key] != generated["context"][key]:
            raise ValueError(f"Paired preprocessing/precision differs: {key}")
    if real["context"]["model_state_sha256_before"] != generated["context"]["model_state_sha256_before"]:
        raise ValueError("Paired evaluations used different classifier parameter/BN states.")
    declared = generated["summary"]
    if (Path(declared["generation_run"]).resolve() != Path(source["generation_run"])
            or Path(declared["classifier_run"]).resolve() != Path(source["classifier_run"])
            or declared["role_fingerprint"] != source["reference_selection"]["role_fingerprint"]
            or declared["input_fingerprint"] != source["input_fingerprint"]
            or declared["planned_target_count"] != source["generation_summary"]["requested_target_count"]
            or declared["generation_status_counts"] != source["generation_summary"]["status_counts"]):
        raise ValueError("Generated evaluation belongs to a different generation/reference/input set.")
    expected_settings = read_json(Path(classifier_run) / "run_config.json")["settings"]
    for key in ("image_size", "normalize_mean", "normalize_std"):
        if generated["context"][key] != expected_settings[key]:
            raise ValueError(f"Paired preprocessing differs from the frozen checkpoint snapshot: {key}")
    inputs = read_json(Path(generated_evaluation) / "input_manifest.json")
    indexed = {r["sample_id"]: r for r in inputs["records"]}
    if (inputs["sample_count"] != len(expected_generated) or len(inputs["records"]) != len(expected_generated)
            or set(indexed) != set(expected_generated) or inputs["input_fingerprint"] != source["input_fingerprint"]
            or inputs["reference_selection"] != source["reference_selection"]):
        raise ValueError("Generated evaluation input manifest differs from the selected successful targets.")
    for item in source["records"]:
        if any(indexed[item["sample_id"]][k] != item[k] for k in (
                "class_label", "label_index", "path", "source_sha256", "generated_sha256", "input_fingerprint")):
            raise ValueError("Generated evaluation input identity changed.")
    print(f"Joining {len(expected_generated)} identities and verifying their original JPGs...", flush=True)
    pairs = []
    for item in source["records"]:
        identity = item["sample_id"]
        before, after = real["predictions"][identity], generated["predictions"][identity]
        real_path = resolve_source(original[identity], manifest["dataset_root"])
        if file_sha256(real_path) != original[identity]["sha256"]:
            raise ValueError(f"Paired original image changed since the original evaluation: {identity}")
        transition = ("correct" if before["correct"] else "incorrect") + "_to_" + ("correct" if after["correct"] else "incorrect")
        pairs.append({"sample_id": identity, "true_label": item["class_label"], "label_index": item["label_index"],
            "real_path": str(real_path), "generated_path": item["generated_image"],
            "real_sha256": original[identity]["sha256"], "generated_sha256": item["generated_sha256"],
            "real_predicted_label": before["predicted_label"], "generated_predicted_label": after["predicted_label"],
            "real_correct": before["correct"], "generated_correct": after["correct"], "transition": transition,
            "prediction_changed": before["predicted_label"] != after["predicted_label"],
            "real_confidence": before["confidence"], "generated_confidence": after["confidence"],
            "confidence_delta": after["confidence"]-before["confidence"],
            "real_target_probability": before["target_probability"], "generated_target_probability": after["target_probability"],
            "target_probability_delta": after["target_probability"]-before["target_probability"],
            "real_top3": before["top3"], "generated_top3": after["top3"],
            "was_reference_in_original_evaluation": before["is_reference"]})
    protected = dict(source["protected_hashes"])
    for values in (real["protected_hashes"], generated["protected_hashes"]):
        for path, digest in values.items():
            if path in protected and protected[path] != digest:
                raise ValueError("A shared source artifact changed while loading the evaluations.")
            protected[path] = digest
    return {"source": source, "real_evaluation": real, "generated_evaluation": generated,
            "pairs": pairs, "protected_hashes": protected}
