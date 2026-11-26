"""Select the saved 402 generated-image errors, redetect their original photos (unchanged or
alternative MediaPipe settings), and regenerate them with the completed run's fixed references."""
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image

from scripts.classifier.splits import load_manifest, resolve_source
from scripts.data.io_utils import file_sha256, read_image_bgr, read_json, write_json
from scripts.foundhand_generator.foundhand_adapter import to_foundhand_heatmaps
from scripts.generated_test.generation import read_reference_condition
from scripts.generated_test.manifest import asset
from scripts.hand_utils.hand_pose import (ImageHandOptions, create_image_hand_landmarker, detect_hands_image,
                                          prepare_hand_geometry, serialize_detected_hands)


def case_folder(root, case):
    return Path(root) / "poses" / case["class_label"] / Path(case["real_path"]).stem


# ---------------------------------------------------------------- source cases
def load_error_cases(cfg):
    """The exact frozen-test identities that were original-correct but generated-wrong."""
    paired_dir = Path(cfg.KEYPOINT_RERUN_PAIRED_DIR).resolve()
    generation_dir = Path(cfg.KEYPOINT_RERUN_GENERATION_RUN_DIR).resolve()
    classifier_dir = Path(cfg.KEYPOINT_RERUN_CLASSIFIER_RUN_DIR).resolve()
    paired_path = paired_dir / "paired_predictions.json"
    generation_path = generation_dir / "generation_manifest.json"
    split_path = classifier_dir / "split_manifest.json"
    pairs = read_json(paired_path)
    state = read_json(generation_path)
    manifest = load_manifest(split_path)
    tests = {row["sample_id"]: row for row in manifest["records"] if row["split"] == "test"}
    targets = {row["sample_id"]: row for row in state["targets"]}
    errors = [row for row in pairs if row["transition"] == "correct_to_incorrect"]
    if len(errors) != cfg.KEYPOINT_RERUN_EXPECTED_ERRORS or len({row["sample_id"] for row in errors}) != len(errors):
        raise ValueError("The saved 402-error selection changed or contains duplicate identities.")
    if state["classifier_checkpoint_sha256"] != read_json(paired_dir / "comparison_summary.json")["checkpoint_sha256"]:
        raise ValueError("Generation and paired evaluation refer to different classifiers.")
    cases = []
    for pair in errors:
        sample_id = pair["sample_id"]
        record = tests.get(sample_id)
        target = targets.get(sample_id)
        if record is None or target is None or target["status"] != "success":
            raise ValueError(f"Error case is not a successful frozen-test target: {sample_id}")
        real_path = resolve_source(record, manifest["dataset_root"])
        old_image = Path(pair["generated_path"]).resolve()
        if (real_path != Path(pair["real_path"]).resolve()
                or record["sha256"] != pair["real_sha256"] or target["sha256"] != pair["real_sha256"]
                or pair["true_label"] != record["class_label"] or pair["generated_correct"]
                or file_sha256(real_path) != pair["real_sha256"]
                or file_sha256(old_image) != pair["generated_sha256"]):
            raise ValueError(f"Source or old output changed: {sample_id}")
        old_points = asset(generation_dir, target["assets"]["target_keypoints_42x2"])
        cases.append({"sample_id": sample_id, "class_label": pair["true_label"],
                      "real_path": str(real_path), "real_sha256": pair["real_sha256"],
                      "old_image": str(old_image), "old_image_sha256": pair["generated_sha256"],
                      "old_prediction": pair["generated_predicted_label"],
                      "old_points": str(old_points), "old_points_sha256": file_sha256(old_points)})
    cases.sort(key=lambda row: (row["class_label"], row["sample_id"]))
    sources = {"paired_predictions": str(paired_path), "paired_predictions_sha256": file_sha256(paired_path),
               "generation_manifest": str(generation_path), "generation_manifest_sha256": file_sha256(generation_path),
               "split_manifest": str(split_path), "split_manifest_sha256": file_sha256(split_path),
               "classifier_run": str(classifier_dir), "generation_run": str(generation_dir)}
    return cases, state, manifest, sources


# ---------------------------------------------------------------- detection
def detection_pixels(original, variant):
    """Pixels handed to MediaPipe only; truth and FoundHand never see these."""
    method = variant["preprocessing"]
    if method == "none":
        return original
    if method == "gamma_0.55":
        return np.clip((original.astype(np.float32) / 255.0) ** 0.55 * 255.0, 0, 255).astype(np.uint8)
    if method == "clahe_3.0":
        lab = cv.cvtColor(original, cv.COLOR_BGR2LAB)
        lab[:, :, 0] = cv.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(lab[:, :, 0])
        return cv.cvtColor(lab, cv.COLOR_LAB2BGR)
    raise ValueError(f"Unknown detection preprocessing: {method}")


def detect_cases(cases, state, root, variant=None):
    """Write poses/<L>/<stem>/detection.json (+ keypoints/heatmaps). ``variant=None`` repeats the saved detector."""
    settings = state["settings"]
    options = ImageHandOptions(**settings["image_options"])
    thresholds = {} if variant is None else {key: variant[key] for key in (
        "min_hand_detection_confidence", "min_hand_presence_confidence")}
    source = "rerun_of_same_mediapipe_image_detector" if variant is None else "mediapipe_variant"
    with create_image_hand_landmarker(Path(settings["landmarker_path"]), settings["num_hands"], **thresholds) as detector:
        for index, case in enumerate(cases, 1):
            folder = case_folder(root, case)
            status_path = folder / "detection.json"
            if status_path.is_file() and (variant is not None or read_json(status_path).get("status") == "ready"):
                continue
            folder.mkdir(parents=True, exist_ok=True)
            extra = {} if variant is None else {"variant": variant}
            try:
                original = read_image_bgr(case["real_path"])
                pixels = original if variant is None else detection_pixels(original, variant)
                hands = serialize_detected_hands(detect_hands_image(detector, pixels))
                _, _, points, geometry = prepare_hand_geometry(original, hands, options, (256, 256))
                old = np.load(case["old_points"], allow_pickle=False)
                if old.shape != points.shape:
                    raise ValueError("New and old 42-point layouts differ.")
                heatmaps = to_foundhand_heatmaps(points, (256, 256))
                points_path = folder / "keypoints_42x2.npy"
                heatmaps_path = folder / "heatmaps_42x32x32.npy"
                np.save(points_path, points, allow_pickle=False)
                np.save(heatmaps_path, heatmaps, allow_pickle=False)
                delta = np.abs(points.astype(np.float64) - old.astype(np.float64))
                write_json(status_path, {"status": "ready", "sample_id": case["sample_id"], "source": source, **extra,
                           "hand_count": len(hands), "handedness": [hand["handedness"] for hand in hands], "geometry": geometry,
                           "new_points": str(points_path.resolve()), "new_points_sha256": file_sha256(points_path),
                           "new_heatmaps": str(heatmaps_path.resolve()), "new_heatmaps_sha256": file_sha256(heatmaps_path),
                           "old_points_sha256": case["old_points_sha256"],
                           "points_exactly_equal": bool(np.array_equal(points, old)),
                           "max_keypoint_delta_px": float(delta.max()), "mean_keypoint_delta_px": float(delta.mean())})
            except Exception as exc:
                write_json(status_path, {"status": "failed_detection", "sample_id": case["sample_id"], **extra,
                           "error": f"{type(exc).__name__}: {exc}"})
            if index % 25 == 0 or index == len(cases):
                print(f"{variant['name'] if variant else 'MediaPipe redetection'}: {index}/{len(cases)}", flush=True)
    outcomes = [read_json(case_folder(root, case) / "detection.json") for case in cases]
    return {"ready": sum(r["status"] == "ready" for r in outcomes),
            "failed_detection": sum(r["status"] != "ready" for r in outcomes),
            "changed_keypoints": sum(r["status"] == "ready" and not r["points_exactly_equal"] for r in outcomes),
            "unchanged_keypoints": sum(r["status"] == "ready" and r["points_exactly_equal"] for r in outcomes)}


# ---------------------------------------------------------------- FoundHand regeneration
def regenerate_cases(cases, state, root, source_run):
    """Regenerate every detected case with the completed run's fixed per-letter references."""
    from scripts.foundhand_generator.foundhand_runner import FoundHandRunner

    settings = state["settings"]
    ready = [case for case in cases if read_json(case_folder(root, case) / "detection.json")["status"] == "ready"]
    if not ready:
        return
    runner = FoundHandRunner(Path(settings["foundhand_dir"]), Path(settings["weights_dir"]),
                             settings["device"], settings["steps"], settings["cfg_scale"])
    try:
        for label in sorted({case["class_label"] for case in ready}):
            reference = state["references"][label]
            runner.set_reference(seed=settings["seed"], **read_reference_condition(source_run, reference["assets"]))
            try:
                selected = [case for case in ready if case["class_label"] == label]
                for index, case in enumerate(selected, 1):
                    folder = case_folder(root, case)
                    result_path = folder / "generation.json"
                    if result_path.is_file() and read_json(result_path).get("status") == "generated":
                        continue
                    detection = read_json(folder / "detection.json")
                    output = Path(root) / "images" / label / (Path(case["real_path"]).stem + "_rerun.png")
                    try:
                        if output.exists():
                            raise FileExistsError(f"Unregistered regenerated image: {output}")
                        pixels = runner.generate(np.load(detection["new_points"], allow_pickle=False), seed=settings["seed"],
                                                 heatmaps=np.load(detection["new_heatmaps"], allow_pickle=False))
                        output.parent.mkdir(parents=True, exist_ok=True)
                        Image.fromarray(pixels, mode="RGB").save(output)
                        write_json(result_path, {"status": "generated", "sample_id": case["sample_id"],
                                   "image": str(output.resolve()), "image_sha256": file_sha256(output),
                                   "reference_sample_id": reference["sample_id"],
                                   "steps": settings["steps"], "cfg_scale": settings["cfg_scale"], "seed": settings["seed"]})
                    except Exception as exc:
                        write_json(result_path, {"status": "failed_generation", "sample_id": case["sample_id"],
                                   "error": f"{type(exc).__name__}: {exc}"})
                    if index % 10 == 0 or index == len(selected):
                        print(f"FoundHand {label}: {index}/{len(selected)}", flush=True)
            finally:
                runner.clear_reference()
    finally:
        runner.close()
