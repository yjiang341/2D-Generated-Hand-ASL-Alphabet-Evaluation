"""Choose extra fixed reference sets: seeded random test identities that pass MediaPipe + MobileSAM.

set_0 is the completed run's saved references. Every new candidate is screened with the same
detection and white-reference code the generation run uses, so a selected reference will not
block its letter overnight. Candidate order is fixed before screening; results never steer it.
"""
from pathlib import Path
import random

import cv2 as cv
import numpy as np

from scripts.classifier.splits import load_manifest, resolve_source
from scripts.data.io_utils import json_digest, natural_key, read_image_bgr, read_json, write_json
from scripts.generated_test.generation import prepare_one
from scripts.generated_test.manifest import asset, portable_assets, restore_journal
from scripts.hand_utils.hand_pose import create_image_hand_landmarker


def baseline_references(baseline_run):
    """Saved fixed references of the completed run (not today's config)."""
    baseline_run = Path(baseline_run).resolve()
    state = restore_journal(baseline_run, read_json(baseline_run / "generation_manifest.json"))
    selection = state["reference_selection"]
    if selection["policy"] != "fixed_test":
        raise ValueError("The baseline run must use the fixed_test reference policy.")
    return state, dict(selection["selected_references"])


def candidate_order(test_rows, label, excluded, seed):
    """Seeded shuffle of a letter's frozen test identities; independent of any screening result."""
    ids = sorted((r["sample_id"] for r in test_rows if r["class_label"] == label and r["sample_id"] not in excluded), key=natural_key)
    random.Random(f"{seed}:{label}").shuffle(ids)
    return ids


def _screen(row, detector, segmenter, root, settings):
    from scripts.hand_utils.reference_segmentation import ReferenceMaskOptions, prepare_white_reference
    try:
        prepare_one(row, detector, root, settings)
    except (OSError, MemoryError):
        raise
    except Exception as exc:
        return {"status": "failed_detection", "error": f"{type(exc).__name__}: {exc}"}, None
    values = dict(row["assets"])
    for key in row["asset_hashes"]:
        values[key] = str(asset(root, values[key]))
    try:
        diagnostics = prepare_white_reference(values, settings["mobile_sam_path"], settings["device"],
                                              ReferenceMaskOptions(**settings["mask_options"]), segmenter=segmenter)
    except (OSError, MemoryError):
        raise
    except Exception as exc:
        return {"status": "failed_segmentation", "error": f"{type(exc).__name__}: {exc}"}, None
    return {"status": "success", "segmentation_status": diagnostics.get("status")}, portable_assets(values, root)


def select_reference_sets(cfg, sweep_dir, new_sets, seed, classes):
    from scripts.hand_utils.reference_segmentation import MobileSAMReferenceSegmenter
    sweep_dir = Path(sweep_dir).resolve()
    baseline_state, baseline = baseline_references(cfg.REFERENCE_SWEEP_BASELINE_RUN)
    source_run = Path(baseline_state["source_run"]).resolve()
    manifest = load_manifest(source_run / "split_manifest.json", verify_files=True, splits=("test",))
    if manifest["fingerprint"] != baseline_state["manifest_fingerprint"]:
        raise ValueError("Baseline generation and classifier split differ.")
    test = [r for r in manifest["records"] if r["split"] == "test"]
    settings = {"image_options": dict(cfg.IMAGE_OPTIONS), "mask_options": dict(cfg.REFERENCE_MASK_OPTIONS),
                "landmarker_path": str(Path(cfg.MODEL_PATH).resolve()), "mobile_sam_path": str(Path(cfg.MOBILE_SAM_PATH).resolve()),
                "num_hands": cfg.NUM_HANDS, "device": cfg.GENERATED_TEST_DEVICE}
    screening_root = sweep_dir / "screening"
    orders = {label: candidate_order(test, label, {baseline[label]}, seed) for label in classes}
    attempts, chosen = {label: [] for label in classes}, {label: [] for label in classes}
    previews = {label: [] for label in classes}
    segmenter = MobileSAMReferenceSegmenter(settings["mobile_sam_path"], settings["device"])
    try:
        with create_image_hand_landmarker(Path(settings["landmarker_path"]), settings["num_hands"]) as detector:
            for label in classes:
                records = {r["sample_id"]: r for r in test if r["class_label"] == label}
                for sample_id in orders[label]:
                    if len(chosen[label]) == new_sets:
                        break
                    item = records[sample_id]
                    row = dict(item, is_reference=True, source_image=str(resolve_source(item, manifest["dataset_root"])))
                    result, assets = _screen(row, detector, segmenter, screening_root, settings)
                    attempts[label].append(dict(result, sample_id=sample_id))
                    if assets is not None:
                        chosen[label].append(sample_id)
                        previews[label].append(assets["conditioning_image"])
                print(f"{label}: {len(chosen[label])}/{new_sets} references after {len(attempts[label])} candidates", flush=True)
                if len(chosen[label]) < new_sets:
                    raise RuntimeError(f"Only {len(chosen[label])} valid test references for {label}.")
    finally:
        segmenter.close()
    sets = [{"name": f"set_{k+1}", "kind": "random_screened",
             "references": {label: chosen[label][k] for label in classes}} for k in range(new_sets)]
    baseline_previews = {label: baseline_state["references"][label]["assets"]["conditioning_image"] for label in classes}
    record = {"schema_version": 1, "status": "selected", "seed": seed, "classes": list(classes),
              "source_run": str(source_run), "manifest_fingerprint": manifest["fingerprint"],
              "sampling_steps": cfg.GENERATED_TEST_SAMPLING_STEPS, "cfg_scale": cfg.GENERATED_TEST_CFG_SCALE,
              "generation_seed": cfg.GENERATED_TEST_SEED,
              "baseline": {"name": "set_0", "kind": "existing_hand_picked_brighter",
                           "generation_run": str(Path(cfg.REFERENCE_SWEEP_BASELINE_RUN).resolve()),
                           "generated_evaluation": str(Path(cfg.REFERENCE_SWEEP_BASELINE_EVALUATION).resolve()),
                           "references": {label: baseline[label] for label in classes}},
              "sets": sets, "candidate_order_digest": json_digest(orders),
              "selection_rule": ("Per letter, frozen test identities except the set_0 reference are shuffled with "
                                 "random.Random(f'{seed}:{letter}'); the first candidates passing MediaPipe IMAGE detection "
                                 "and MobileSAM white-reference segmentation become set_1, set_2, ... in that order.")}
    write_json(sweep_dir / "screening_audit.json", {"seed": seed, "candidate_orders": orders, "attempts": attempts})
    write_json(sweep_dir / "reference_sets.json", record)
    save_reference_sheet(sweep_dir / "reference_sets.png", classes, ["set_0"] + [s["name"] for s in sets],
                         [[asset(cfg.REFERENCE_SWEEP_BASELINE_RUN, baseline_previews[label])] +
                          [asset(screening_root, path) for path in previews[label]] for label in classes])
    return record


def save_reference_sheet(path, classes, names, paths, size=96):
    """Letters as rows, reference sets as columns; white-background conditions FoundHand receives."""
    label_width, header = 34, 26
    sheet = np.full((header + size*len(classes), label_width + size*len(names), 3), 255, np.uint8)
    for j, name in enumerate(names):
        cv.putText(sheet, name, (label_width + j*size + 18, 18), cv.FONT_HERSHEY_SIMPLEX, 0.45, (40, 40, 40), 1, cv.LINE_AA)
    for i, label in enumerate(classes):
        top = header + i*size
        cv.putText(sheet, label, (10, top + size//2 + 6), cv.FONT_HERSHEY_SIMPLEX, 0.6, (40, 40, 40), 2, cv.LINE_AA)
        for j, image_path in enumerate(paths[i]):
            image = cv.resize(read_image_bgr(image_path), (size - 4, size - 4), interpolation=cv.INTER_AREA)
            sheet[top + 2:top + size - 2, label_width + j*size + 2:label_width + (j+1)*size - 2] = image
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv.imwrite(str(path), sheet):
        raise RuntimeError(f"Cannot save reference sheet: {path}")
