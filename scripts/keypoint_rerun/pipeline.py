"""402-error investigations: unchanged MediaPipe rerun and fixed detector variants, each
regenerated with FoundHand and scored by the frozen classifier (JSON + PNG comparisons)."""
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from scripts.classifier.data import make_preprocessor
from scripts.classifier.evaluation import load_frozen_classifier, model_state_sha256
from scripts.data.io_utils import file_sha256, read_json, timestamp, write_json
from scripts.keypoint_rerun.detection import case_folder, detect_cases, load_error_cases, regenerate_cases


def _comparison(case, result, root):
    with Image.open(case["real_path"]) as image:
        source = image.convert("RGB").resize((256, 256))
    with Image.open(case["old_image"]) as image:
        old = image.convert("RGB")
    with Image.open(result["new_image"]) as image:
        new = image.convert("RGB")
    if old.size != new.size or new.size != (256, 256):
        raise ValueError(f"Old/new image size changed: {case['sample_id']}")
    sheet = Image.new("RGB", (768, 288), "white")
    draw = ImageDraw.Draw(sheet)
    for index, (title, picture) in enumerate((("Original truth", source),
                                             ("Old generated: " + case["old_prediction"], old),
                                             ("New generated: " + result["new_prediction"], new))):
        draw.text((index * 256 + 8, 8), title, fill="black")
        sheet.paste(picture, (index * 256, 32))
    path = Path(root) / "comparisons" / case["class_label"] / (Path(case["real_path"]).stem + "_compare.png")
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)
    difference = np.abs(np.asarray(old, dtype=np.int16) - np.asarray(new, dtype=np.int16))
    return str(path.resolve()), float(difference.mean()), int(difference.max())


def evaluate_rerun(cases, manifest, root, classifier_run, device,
                   experiment_name="same_mediapipe_redetection_of_original_402_errors"):
    """Classify every regenerated image; write case_results.json and summary.json."""
    ready = []
    for case in cases:
        folder = case_folder(root, case)
        generation_path = folder / "generation.json"
        if generation_path.is_file():
            result = read_json(generation_path)
            if result.get("status") == "generated":
                ready.append((case, read_json(folder / "detection.json"), result))
    if not ready:
        raise RuntimeError("No regenerated images are available for frozen classification.")
    model, settings, provenance = load_frozen_classifier(classifier_run, manifest, device=device)
    if provenance["checkpoint_sha256"] != read_json(classifier_run / "training_summary.json")["best_checkpoint_sha256"]:
        raise ValueError("Frozen classifier checkpoint changed.")
    before = model_state_sha256(model)
    preprocessor = make_preprocessor(settings)
    classes = manifest["classes"]
    rows = []
    batch_size = 32
    for start in range(0, len(ready), batch_size):
        batch = ready[start:start + batch_size]
        images = []
        for case, _, generation in batch:
            image_path = Path(generation["image"])
            if file_sha256(image_path) != generation["image_sha256"]:
                raise ValueError(f"Regenerated image changed: {case['sample_id']}")
            with Image.open(image_path) as image:
                if image.size != (256, 256) or image.mode != "RGB":
                    raise ValueError(f"Invalid regenerated RGB image: {case['sample_id']}")
                images.append(torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1))
        with torch.inference_mode():
            pixels = preprocessor(torch.stack(images).to(settings["device"]), augment=False)
            probabilities = model(pixels).float().softmax(dim=1).cpu().numpy()
        for (case, detection, generation), scores in zip(batch, probabilities):
            new_prediction = classes[int(scores.argmax())]
            row = {"sample_id": case["sample_id"], "true_label": case["class_label"],
                   "old_prediction": case["old_prediction"], "new_prediction": new_prediction,
                   "new_correct": new_prediction == case["class_label"],
                   "new_confidence": float(scores.max()),
                   "new_target_probability": float(scores[classes.index(case["class_label"])]),
                   "points_exactly_equal": detection["points_exactly_equal"],
                   "max_keypoint_delta_px": detection["max_keypoint_delta_px"],
                   "old_image": case["old_image"], "new_image": generation["image"],
                   "new_image_sha256": generation["image_sha256"]}
            row["comparison_image"], row["pixel_mae_vs_old"], row["pixel_max_delta_vs_old"] = _comparison(case, row, root)
            rows.append(row)
        print(f"Frozen classifier: {min(start + batch_size, len(ready))}/{len(ready)}", flush=True)
    if model_state_sha256(model) != before:
        raise RuntimeError("Frozen classifier state changed during evaluation.")
    write_json(Path(root) / "case_results.json", rows)
    by_class = Counter(row["true_label"] for row in rows)
    recovered = Counter(row["true_label"] for row in rows if row["new_correct"])
    summary = {"status": "completed" if len(rows) == len(cases) else "completed_with_failures",
               "experiment": experiment_name,
               "selected_error_count": len(cases), "regenerated_and_classified_count": len(rows),
               "failed_count": len(cases) - len(rows), "old_correct_count": 0,
               "new_correct_count": sum(row["new_correct"] for row in rows),
               "new_accuracy_on_classified_subset": sum(row["new_correct"] for row in rows) / len(rows),
               "unchanged_keypoint_count": sum(row["points_exactly_equal"] for row in rows),
               "identical_pixel_count": sum(row["pixel_max_delta_vs_old"] == 0 for row in rows),
               "per_class": {label: {"count": by_class[label], "recovered": recovered[label]}
                             for label in classes if by_class[label]},
               "classifier_checkpoint_sha256": provenance["checkpoint_sha256"],
               "classifier_state_unchanged": True,
               "interpretation": "Detector variants are not independent ground-truth keypoint annotations."}
    write_json(Path(root) / "summary.json", summary)
    return summary


def _run_root(cfg, resume_dir, suffix, identity):
    if resume_dir is None:
        root = Path(cfg.KEYPOINT_RERUN_OUTPUT_DIR).resolve() / f"{timestamp(cfg.RUN_TIMEZONE)}_{suffix}"
        root.mkdir(parents=True, exist_ok=False)
        write_json(root / "source_manifest.json", identity)
        return root
    root = Path(resume_dir).resolve()
    saved = read_json(root / "source_manifest.json")
    if any(saved.get(key) != value for key, value in identity.items() if key != "note"):
        raise ValueError("Cannot resume with changed sample identities, generation conditions or variant settings.")
    return root


def run_keypoint_rerun(cfg, resume_dir=None):
    """Repeat the unchanged MediaPipe detector on the same 402 photos, then regenerate and classify."""
    cases, state, manifest, sources = load_error_cases(cfg)
    root = _run_root(cfg, resume_dir, "mediapipe_rerun_402", {
        "sources": sources, "sample_ids": [case["sample_id"] for case in cases], "generation_settings": state["settings"],
        "note": "Same MediaPipe detector rerun; these landmarks are not independent ground truth."})
    print(f"402-error rerun: {root}", flush=True)
    write_json(root / "status.json", {"status": "running", "selected_error_count": len(cases)})
    try:
        detect_cases(cases, state, root)
        regenerate_cases(cases, state, root, sources["generation_run"])
        summary = evaluate_rerun(cases, manifest, root, Path(sources["classifier_run"]), cfg.KEYPOINT_RERUN_CLASSIFIER_DEVICE)
        write_json(root / "status.json", summary)
        print(f"Recovered: {summary['new_correct_count']}/{summary['regenerated_and_classified_count']} "
              f"({summary['new_accuracy_on_classified_subset']:.2%})", flush=True)
        return summary
    except (Exception, KeyboardInterrupt) as exc:
        write_json(root / "status.json", {"status": "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                   "selected_error_count": len(cases), "error": f"{type(exc).__name__}: {exc}"})
        raise


def run_keypoint_variants(cfg, resume_dir=None):
    """Run each fixed KEYPOINT_VARIANTS detector setting on the same 402 photos (FoundHand/classifier fixed)."""
    cases, state, manifest, sources = load_error_cases(cfg)
    variants = list(cfg.KEYPOINT_VARIANTS)
    names = [variant["name"] for variant in variants]
    if len(set(names)) != len(names) or any(not name.replace("_", "").isalnum() for name in names):
        raise ValueError("Variant names must be unique safe folder names.")
    root = _run_root(cfg, resume_dir, "mediapipe_variants_402", {
        "sources": sources, "sample_ids": [case["sample_id"] for case in cases],
        "generation_settings": state["settings"], "variants": variants})
    print(f"MediaPipe variant run: {root}", flush=True)
    results = {}

    def save():
        write_json(root / "comparison_summary.json", {
            "selected_error_count": len(cases), "sources": sources, "variants": results,
            "interpretation": "Recovery on this selected error subset measures sensitivity to the tested detector settings. "
                              "It does not assign the whole accuracy gap to MediaPipe or provide independent ground-truth landmarks."})

    for variant in variants:
        name = variant["name"]
        arm = root / name
        arm.mkdir(exist_ok=True)
        try:
            detection = detect_cases(cases, state, arm, variant)
            print(f"{name} detection: {detection}", flush=True)
            if detection["changed_keypoints"] == 0:
                result = {"status": "unchanged_keypoints_skip_generation", "variant": variant,
                          "detection": detection, "selected_error_count": len(cases),
                          "new_correct_count": 0 if detection["failed_detection"] == 0 else None,
                          "note": "No successful detection changed landmarks; identical inputs would repeat the deterministic old outputs. Detection failures are not recoveries."}
            else:
                regenerate_cases(cases, state, arm, sources["generation_run"])
                result = evaluate_rerun(cases, manifest, arm, Path(sources["classifier_run"]),
                                        cfg.KEYPOINT_RERUN_CLASSIFIER_DEVICE, experiment_name=f"mediapipe_variant_{name}")
                result.update(variant=variant, detection=detection,
                              recovery_fraction_of_selected_402=result["new_correct_count"] / len(cases))
            write_json(arm / "summary.json", result)
            results[name] = result
            save()
            print(f"{name}: recovered {result['new_correct_count']}/{len(cases)}", flush=True)
        except (Exception, KeyboardInterrupt) as exc:
            results[name] = {"status": "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                             "error": f"{type(exc).__name__}: {exc}"}
            save()
            raise
    save()
    return {"selected_error_count": len(cases), "sources": sources, "variants": results}
