"""Generated-test work: prepare listed sources (MediaPipe), white references (one shared MobileSAM),
optional first-valid reference search, then raw FoundHand PNGs with one fixed reference per letter."""
from pathlib import Path
import time
import uuid

import cv2 as cv
import numpy as np
from PIL import Image, PngImagePlugin

from scripts.classifier.splits import resolve_source
from scripts.data.io_utils import (file_sha256, image_sample_id, json_digest, natural_key, read_image_bgr, read_json,
                                   write_json)
from scripts.generated_test.manifest import (asset, checkpoint_state, hash_assets, persist_entry, persist_runtime,
                                             portable_assets, summary)
from scripts.hand_utils.hand_pose import ImageHandOptions, create_image_hand_landmarker, prepare_hand_image

ASSET_KEYS = {"sample_id", "source_image", "source_sha256", "filename", "hand_count", "geometry",
              "ground_truth_image", "original_image", "target_keypoints_42x2", "target_heatmaps_42x32x32", "keypoints_preview"}
METADATA_KEYS = {"sample_id", "source_image", "source_sha256", "filename", "hand_count", "geometry"}


# ---------------------------------------------------------------- source preparation (MediaPipe)
def prepare_one(row, detector, root, settings):
    source = Path(row["source_image"])
    if file_sha256(source) != row["sha256"]:
        raise ValueError(f"Source changed: {row['sample_id']}")
    role = "reference" if row["is_reference"] else "targets"
    folder = Path(root) / "classes" / row["class_label"] / "inputs" / role / image_sample_id(source)
    metadata_path = folder / "prepared.json"
    if folder.exists():
        metadata = read_json(metadata_path)
        if metadata["source_sha256"] != row["sha256"]:
            raise ValueError("Existing prepared source does not match its frozen identity.")
    else:
        staging = Path(root) / ".staging" / uuid.uuid4().hex
        metadata = prepare_hand_image(source, detector, staging, ImageHandOptions(**settings["image_options"]), (256, 256))
        old_folder = Path(metadata["ground_truth_image"]).parent
        for key in ASSET_KEYS - METADATA_KEYS:
            if key in metadata:
                metadata[key] = str((folder / Path(metadata[key]).name).resolve())
        folder.parent.mkdir(parents=True, exist_ok=True)
        write_json(old_folder / "prepared.json", metadata)
        old_folder.rename(folder)
        staging.rmdir()
    if metadata["source_sha256"] != row["sha256"]:
        raise ValueError("Prepared source hash differs from the original manifest.")
    row["assets"] = portable_assets({k: v for k, v in metadata.items() if k in ASSET_KEYS}, root)
    row["asset_hashes"] = hash_assets(row, root)
    row.update(preparation_status="ready", status="ready")
    row.pop("error", None)


def _failed_truth(row, root):
    """A report-only full-frame preview; failed detection never supplies model poses."""
    image = read_image_bgr(row["source_image"])
    if image.shape != (200, 200, 3):
        return
    path = Path(root) / "classes" / row["class_label"] / "failed_inputs" / (image_sample_id(row["source_image"]) + ".png")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv.imwrite(str(path), cv.resize(image, (256, 256), interpolation=cv.INTER_LINEAR)):
        raise RuntimeError("Cannot save failed-source report preview.")
    row["assets"] = {"sample_id": image_sample_id(row["source_image"]), "filename": Path(row["source_image"]).name,
                     "ground_truth_image": path.relative_to(Path(root)).as_posix()}
    row["asset_hashes"] = hash_assets(row, root)


def prepare_sources(state, root, limit_per_class=None):
    settings = state["settings"]
    pending = [r for r in state["references"].values() if r["class_label"] in state["classes"] and r["preparation_status"] == "pending"]
    for label in state["classes"]:
        rows = [r for r in state["targets"] if r["class_label"] == label and r["preparation_status"] == "pending" and r["status"] != "blocked_reference"]
        pending += rows if limit_per_class is None else rows[:limit_per_class]
    if not pending:
        return
    state["status"] = "preparing_sources"
    checkpoint_state(root, state)
    with create_image_hand_landmarker(Path(settings["landmarker_path"]), settings["num_hands"]) as detector:
        for index, row in enumerate(pending):
            if not row["is_reference"] and state["references"][row["class_label"]]["preparation_status"] == "failed":
                row.update(status="blocked_reference", error=f"Fixed reference detection failed: {state['references'][row['class_label']]['sample_id']}")
                persist_entry(root, row)
                continue
            try:
                prepare_one(row, detector, root, settings)
            except Exception as exc:
                row.update(preparation_status="failed", status="failed_detection", error=f"{type(exc).__name__}: {exc}")
                if row["is_reference"]:
                    row["segmentation_status"] = "not_run_detection_failed"
                _failed_truth(row, root)
            persist_entry(root, row)
            if row["is_reference"] or (index + 1) % settings["log_every"] == 0:
                write_json(Path(root) / "generation_summary.json", summary(state))
                print(f"Prepared sources {index+1}/{len(pending)}; {row['sample_id']}: {row['status']}", flush=True)
    checkpoint_state(root, state)


# ---------------------------------------------------------------- white references (MobileSAM)
def prepare_references(state, root):
    from scripts.hand_utils.reference_segmentation import MobileSAMReferenceSegmenter, ReferenceMaskOptions, prepare_white_reference
    settings = state["settings"]
    pending = [state["references"][c] for c in state["classes"] if state["references"][c]["preparation_status"] == "ready"
               and state["references"][c]["segmentation_status"] == "pending"]
    segmenter = None
    if pending:
        state["status"] = "preparing_references"
        checkpoint_state(root, state)
        try:
            segmenter = MobileSAMReferenceSegmenter(settings["mobile_sam_path"], settings["device"])
            state["runtime"]["mobile_sam_loads"] += 1
            persist_runtime(root, state)
            for row in pending:
                values = dict(row["assets"])
                for key in row["asset_hashes"]:
                    values[key] = str(asset(root, values[key]))
                try:
                    diagnostics = prepare_white_reference(values, settings["mobile_sam_path"], settings["device"],
                        ReferenceMaskOptions(**settings["mask_options"]), segmenter=segmenter)
                    row["assets"] = portable_assets(values, root)
                    row["asset_hashes"] = hash_assets(row, root)
                    row.update(segmentation_status="ready", status="ready", segmentation_diagnostics=diagnostics)
                    state["runtime"]["reference_image_encodes"] += diagnostics["image_encode_count"]
                except Exception as exc:
                    row.update(segmentation_status="failed", status="failed_segmentation", error=f"{type(exc).__name__}: {exc}")
                    diagnostic = asset(root, row["assets"]["ground_truth_image"]).parent / "reference_segmentation.json"
                    if diagnostic.is_file():
                        row["segmentation_diagnostics"] = read_json(diagnostic)
                        state["runtime"]["reference_image_encodes"] += row["segmentation_diagnostics"].get("image_encode_count", 0)
                persist_entry(root, row)
                persist_runtime(root, state)
                print(f"Reference {row['sample_id']}: {row['segmentation_status']}", flush=True)
        finally:
            if segmenter is not None:
                segmenter.close()
            checkpoint_state(root, state)
    for row in state["targets"]:
        if row["class_label"] not in state["classes"] or row["status"] not in ("ready", "pending_detection", "blocked_reference"):
            continue
        reference = state["references"][row["class_label"]]
        if reference["preparation_status"] != "ready" or reference["segmentation_status"] == "failed":
            row.update(status="blocked_reference", error=f"Fixed reference unavailable: {reference['sample_id']}; {reference.get('error', '')}")
            persist_entry(root, row)
    checkpoint_state(root, state)


# ---------------------------------------------------------------- first-valid reference search
def _save_selection(path, receipt):
    """Windows readers/antivirus can briefly prevent atomic destination replacement."""
    for attempt in range(6):
        try:
            write_json(path, receipt)
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(0.05 * (attempt + 1))


def select_valid_test_references(plan, root, settings):
    """Audit natural-order test candidates; freeze the first valid pose AND SAM mask."""
    from scripts.hand_utils.reference_segmentation import MobileSAMReferenceSegmenter, ReferenceMaskOptions, prepare_white_reference
    root = Path(root)
    path = root / "reference_selection.json"
    provenance = {"source_run": plan["source_run"], "dataset_root": plan["dataset_root"], "classes": plan["classes"],
                  "manifest_fingerprint": plan["manifest_fingerprint"], "source_artifact_hashes": plan["source_artifact_hashes"],
                  "settings": settings, "policy": "first_valid_test"}
    if path.exists():
        receipt = read_json(path)
        if any(receipt[k] != value for k, value in provenance.items()):
            raise ValueError("Reference search source/settings changed; start a separate run.")
        for row in receipt["selected"].values():
            if row is not None and hash_assets(row, root) != row["asset_hashes"]:
                raise ValueError("Selected reference assets changed during reference search.")
        if receipt["status"] == "completed":
            return receipt
    else:
        receipt = dict(provenance, status="selecting", completed_classes=[], selected={},
                       attempts={c: [] for c in plan["classes"]},
                       runtime={"mobile_sam_loads": 0, "reference_image_encodes": 0, "foundhand_loads": 0})
        _save_selection(path, receipt)
    all_test = list(plan["references"].values()) + plan["targets"]
    segmenter = None
    try:
        with create_image_hand_landmarker(Path(settings["landmarker_path"]), settings["num_hands"]) as detector:
            for label in plan["classes"]:
                if label in receipt["completed_classes"]:
                    continue
                candidates = sorted((r for r in all_test if r["class_label"] == label), key=lambda r: natural_key(r["path"]))
                previous = receipt["attempts"][label]
                if [r["sample_id"] for r in previous] != [r["sample_id"] for r in candidates[:len(previous)]]:
                    raise ValueError("Reference candidate audit is not a natural-order test prefix.")
                if previous and previous[-1]["status"] == "success":
                    # Recovery after the successful candidate was committed but before the class marker.
                    if receipt["selected"].get(label, {}).get("sample_id") != previous[-1]["sample_id"]:
                        raise ValueError("Reference success receipt is missing its selected assets.")
                    receipt["completed_classes"].append(label)
                    _save_selection(path, receipt)
                    continue
                for source in candidates[len(previous):]:
                    row = dict(source, is_reference=True, source_image=str(resolve_source(source, plan["dataset_root"])),
                               assets=None, asset_hashes={}, preparation_status="pending", status="pending_detection",
                               segmentation_status="pending", generation_attempts=0)
                    attempt = {"sample_id": source["sample_id"], "sha256": source["sha256"]}
                    try:
                        prepare_one(row, detector, root, settings)
                    except (OSError, MemoryError):
                        raise
                    except Exception as exc:
                        attempt.update(status="failed_detection", error=f"{type(exc).__name__}: {exc}")
                    else:
                        if segmenter is None:
                            # A missing/broken shared model is an infrastructure error, not a bad candidate.
                            segmenter = MobileSAMReferenceSegmenter(settings["mobile_sam_path"], settings["device"])
                            receipt["runtime"]["mobile_sam_loads"] += 1
                            _save_selection(path, receipt)
                        values = dict(row["assets"])
                        for key in row["asset_hashes"]:
                            values[key] = str(asset(root, values[key]))
                        try:
                            diagnostics = prepare_white_reference(values, settings["mobile_sam_path"], settings["device"],
                                                                 ReferenceMaskOptions(**settings["mask_options"]), segmenter=segmenter)
                        except (OSError, MemoryError):
                            raise
                        except Exception as exc:
                            attempt.update(status="failed_segmentation", error=f"{type(exc).__name__}: {exc}")
                            diagnostic = asset(root, row["assets"]["ground_truth_image"]).parent / "reference_segmentation.json"
                            diagnostics = read_json(diagnostic) if diagnostic.is_file() else {}
                        else:
                            row.update(assets=portable_assets(values, root), segmentation_status="ready", status="ready",
                                       segmentation_diagnostics=diagnostics)
                            row["asset_hashes"] = hash_assets(row, root)
                            receipt["selected"][label] = row
                            attempt.update(status="success", asset_hashes=row["asset_hashes"])
                        receipt["runtime"]["reference_image_encodes"] += diagnostics.get("image_encode_count", 0)
                        attempt["segmentation_diagnostics"] = diagnostics
                    previous.append(attempt)
                    _save_selection(path, receipt)
                    print(f"Reference candidate {source['sample_id']}: {attempt['status']}", flush=True)
                    if attempt["status"] == "success":
                        break
                receipt["selected"].setdefault(label, None)
                receipt["completed_classes"].append(label)
                _save_selection(path, receipt)
    finally:
        if segmenter is not None:
            segmenter.close()
    receipt["status"] = "completed"
    receipt["candidate_order_digest"] = json_digest({c: [r["sample_id"] for r in sorted(
        (row for row in all_test if row["class_label"] == c), key=lambda row: natural_key(row["path"]))] for c in plan["classes"]})
    _save_selection(path, receipt)
    return receipt


def apply_selected_references(state, receipt):
    state["runtime"] = dict(receipt["runtime"])
    for label in receipt["classes"]:
        selected = receipt["selected"][label]
        if selected is None:
            state["references"][label].update(status="failed_detection", preparation_status="failed",
                segmentation_status="not_run_selection_exhausted", error="No test candidate passed MediaPipe and MobileSAM; see reference_selection.json.")
        else:
            # Derived identity is already verified against the immutable test records.
            destination = state["references"][label]
            if destination["sample_id"] != selected["sample_id"]:
                raise ValueError("Selected reference differs from the derived role manifest.")
            destination.update({k: v for k, v in selected.items() if k not in destination or k in (
                "assets", "asset_hashes", "preparation_status", "status", "segmentation_status")})


# ---------------------------------------------------------------- FoundHand generation
def _generation_identity(state, reference, target):
    return json_digest({"settings": state["settings"], "target_sample_id": target["sample_id"],
                        "target_source_sha256": target["sha256"], "reference_sample_id": reference["sample_id"],
                        "reference_assets": reference["asset_hashes"], "target_assets": target["asset_hashes"]})


def _output(root, target):
    name = target["assets"]["sample_id"] + "_generated.png"
    return Path(root) / "classes" / target["class_label"] / ("generated_" + target["class_label"]) / name


def _recover_output(state, root, reference, target):
    path = _output(root, target)
    if not path.exists():
        return False
    identity = _generation_identity(state, reference, target)
    with Image.open(path) as image:
        if image.size != (256, 256) or image.mode != "RGB" or image.info.get("target_sample_id") != target["sample_id"] or image.info.get("input_fingerprint") != identity:
            raise ValueError(f"Existing output has incompatible identity/pixels: {path}")
        image.load()
    target.update(status="success", generated_image=path.relative_to(Path(root)).as_posix(), generated_sha256=file_sha256(path),
                  input_fingerprint=identity, seed=state["settings"]["seed"], recovered_committed_pixels=True)
    target.pop("error", None)
    persist_entry(root, target)
    return True


def _save_raw(path, pixels, sample_id, identity, seed):
    if pixels.dtype != np.uint8 or pixels.shape != (256, 256, 3):
        raise ValueError("FoundHand must return direct uint8 RGB 256x256 pixels.")
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing generated output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    info = PngImagePlugin.PngInfo()
    for key, value in {"target_sample_id": sample_id, "input_fingerprint": identity, "seed": seed}.items():
        info.add_text(key, str(value))
    temporary = path.with_suffix(".tmp.png")
    Image.fromarray(pixels).save(temporary, pnginfo=info)
    temporary.rename(path)


def read_reference_condition(root, reference_assets):
    """Saved white reference as FoundHandRunner.set_reference arguments (RGB, pose, heatmaps, binary mask)."""
    rgb = cv.cvtColor(read_image_bgr(asset(root, reference_assets["conditioning_image"])), cv.COLOR_BGR2RGB)
    mask = cv.imread(str(asset(root, reference_assets["conditioning_mask"])), cv.IMREAD_GRAYSCALE)
    if mask is None or mask.shape != (256, 256) or not np.isin(mask, [0, 255]).all():
        raise ValueError("Saved reference mask is invalid.")
    return {"image_rgb": rgb, "keypoints": np.load(asset(root, reference_assets["target_keypoints_42x2"]), allow_pickle=False),
            "heatmaps": np.load(asset(root, reference_assets["target_heatmaps_42x32x32"]), allow_pickle=False),
            "reference_mask": mask.astype(bool)}


def generate_targets(state, root, limit_per_class=None):
    """One FoundHand instance per invocation, fixed reference per letter, raw PNG outputs."""
    settings = state["settings"]
    state["status"] = "generating"
    checkpoint_state(root, state)
    runner = None
    try:
        for label in state["classes"]:
            reference = state["references"][label]
            if reference["preparation_status"] != "ready" or reference["segmentation_status"] != "ready":
                continue
            pending = [r for r in state["targets"] if r["class_label"] == label and r["status"] in ("ready", "generating")]
            remaining = [row for row in pending if not _recover_output(state, root, reference, row)]
            if limit_per_class is not None:
                remaining = remaining[:limit_per_class]  # attempt budget, never a successful-image quota
            if not remaining:
                continue
            if runner is None:
                from scripts.foundhand_generator.foundhand_runner import FoundHandRunner
                runner = FoundHandRunner(Path(settings["foundhand_dir"]), Path(settings["weights_dir"]),
                                         settings["device"], settings["steps"], settings["cfg_scale"])
                state["runtime"]["foundhand_loads"] += 1
                state["model_loading"] = runner.load_info
                persist_runtime(root, state)
            condition = read_reference_condition(root, reference["assets"])
            try:
                runner.set_reference(seed=settings["seed"], **condition)
            except Exception as exc:
                reference.update(status="failed_conditioning", error=f"{type(exc).__name__}: {exc}")
                persist_entry(root, reference)
                for row in pending:
                    if row["status"] != "success":
                        row.update(status="blocked_reference", error=f"Fixed reference conditioning failed: {reference['sample_id']}; {exc}")
                        persist_entry(root, row)
                continue
            reference["conditioning_info"] = dict(runner.reference_condition_info)
            persist_entry(root, reference)
            try:
                for index, row in enumerate(remaining):
                    row.update(status="generating", generation_attempts=row["generation_attempts"]+1, seed=settings["seed"])
                    persist_entry(root, row)
                    try:
                        values = row["assets"]
                        pixels = runner.generate(np.load(asset(root, values["target_keypoints_42x2"])), seed=settings["seed"],
                            heatmaps=np.load(asset(root, values["target_heatmaps_42x32x32"])))
                        path = _output(root, row)
                        identity = _generation_identity(state, reference, row)
                        _save_raw(path, pixels, row["sample_id"], identity, settings["seed"])
                        row.update(status="success", generated_image=path.relative_to(Path(root)).as_posix(),
                                   generated_sha256=file_sha256(path), input_fingerprint=identity)
                        row.pop("error", None)
                    except Exception as exc:
                        row.update(status="failed_generation", error=f"{type(exc).__name__}: {exc}")
                    persist_entry(root, row)
                    if (index+1) % settings["log_every"] == 0:
                        write_json(Path(root) / "generation_summary.json", summary(state))
                        print(f"Generated {label}: {index+1}/{len(remaining)} this invocation", flush=True)
            finally:
                runner.clear_reference()
                checkpoint_state(root, state)
    finally:
        if runner is not None:
            runner.close()
        checkpoint_state(root, state)
