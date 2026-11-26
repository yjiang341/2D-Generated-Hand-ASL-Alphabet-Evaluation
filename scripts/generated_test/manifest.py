"""Generated-test identities: reference roles, portable run state, journals, asset paths and relocation."""
from collections import Counter
from functools import lru_cache
from pathlib import Path

from scripts.classifier.splits import load_manifest, resolve_source
from scripts.data.io_utils import file_sha256, json_digest, natural_key, read_json, write_json

REFERENCE_POLICIES = ("frozen_manifest", "first_test", "first_valid_test", "fixed_test")
TERMINAL_TARGET_STATUSES = {"success", "failed_detection", "failed_generation", "blocked_reference", "not_requested"}
ASSET_NAMES = ("ground_truth_image", "original_image", "target_keypoints_42x2", "target_heatmaps_42x32x32", "keypoints_preview",
               "conditioning_image", "conditioning_mask", "segmentation_diagnostics")


# ---------------------------------------------------------------- reference / target roles
def select_reference_roles(manifest, policy, selection_receipt=None, fixed_references=None):
    """Version reference/target roles without altering the classifier's frozen split."""
    if policy not in REFERENCE_POLICIES:
        raise ValueError(f"Unknown generated-test reference policy: {policy}")
    test = [dict(row) for row in manifest["records"] if row["split"] == "test"]
    original = {row["class_label"]: row["sample_id"] for row in test if row["is_reference"]}
    selected = dict(original)
    if policy != "frozen_manifest":
        for label in manifest["classes"]:
            selected[label] = min((row for row in test if row["class_label"] == label),
                                  key=lambda row: natural_key(row["path"]))["sample_id"]
    if policy == "fixed_test":
        if not isinstance(fixed_references, dict) or set(fixed_references) != set(manifest["classes"]):
            raise ValueError("Fixed test references must specify exactly one identity for every A-Z class.")
        for label, sample_id in fixed_references.items():
            if not any(row["sample_id"] == sample_id and row["class_label"] == label for row in test):
                raise ValueError(f"Fixed reference must belong to its class's frozen test split: {label}: {sample_id}")
        selected = dict(fixed_references)
    if policy == "first_valid_test":
        if selection_receipt is None or selection_receipt.get("status") != "completed":
            raise ValueError("First-valid-test roles require a completed reference selection audit.")
        for label in selection_receipt["classes"]:
            ordered = sorted((row for row in test if row["class_label"] == label), key=lambda row: natural_key(row["path"]))
            attempts = selection_receipt["attempts"][label]
            if not attempts or [r["sample_id"] for r in attempts] != [r["sample_id"] for r in ordered[:len(attempts)]]:
                raise ValueError("Reference search must check the natural-order test prefix.")
            chosen = selection_receipt["selected"][label]
            if any(r["status"] == "success" for r in attempts[:-1]):
                raise ValueError("Reference search skipped an earlier valid candidate.")
            if chosen is not None:
                if attempts[-1]["status"] != "success" or attempts[-1]["sample_id"] != chosen["sample_id"]:
                    raise ValueError("Selected reference lacks a successful selection audit.")
                if any(chosen[k] != v for k, v in ordered[len(attempts)-1].items() if k != "is_reference"):
                    raise ValueError("Selected reference source identity changed.")
                selected[label] = chosen["sample_id"]
            elif len(attempts) != len(ordered) or attempts[-1]["status"] == "success":
                raise ValueError("An exhausted reference search must record every candidate.")
    for row in test:
        row["is_reference"] = row["sample_id"] == selected[row["class_label"]]
    references = {row["class_label"]: row for row in test if row["is_reference"]}
    targets = [row for row in test if not row["is_reference"]]
    fingerprint = json_digest({"source_manifest_fingerprint": manifest["fingerprint"], "policy": policy,
                               "references": references, "targets": targets})
    selection = {"policy": policy, "role_fingerprint": fingerprint,
                 "ordering": ("configured_test_identities" if policy == "fixed_test" else
                              "original_frozen_roles" if policy == "frozen_manifest" else "natural_filename"),
                 "original_references": original, "selected_references": selected,
                 "changed_classes": [label for label in manifest["classes"] if selected[label] != original[label]],
                 "test_membership_changed": False}
    if policy == "first_valid_test":
        selection.update(selection_audit_digest=json_digest(selection_receipt),
                         unresolved_classes=[c for c in selection_receipt["classes"] if selection_receipt["selected"][c] is None])
    return references, targets, selection


def write_role_exports(root, plan):
    """Each new run owns its derived roles; original experiment files stay untouched."""
    common = {"source_run": plan["source_run"], "manifest_fingerprint": plan["manifest_fingerprint"],
              "reference_selection": plan["reference_selection"]}
    write_json(Path(root) / "reference_manifest.json", dict(common, references=plan["references"]))
    write_json(Path(root) / "generation_targets_manifest.json", dict(common, targets=plan["targets"],
                                                                   target_count=len(plan["targets"])))


# ---------------------------------------------------------------- source plan and run state
def load_source_plan(source_run, classes, reference_policy="frozen_manifest", selection_receipt=None, fixed_references=None):
    source_run = Path(source_run).expanduser().resolve()
    manifest = load_manifest(source_run / "split_manifest.json", verify_files=True, splits=("test",))
    classes = list(classes)
    if not classes or len(set(classes)) != len(classes) or any(c not in manifest["classes"] for c in classes):
        raise ValueError("Requested classes must be distinct A-Z labels.")
    references = {r["class_label"]: r for r in manifest["records"] if r["split"] == "test" and r["is_reference"]}
    targets = [r for r in manifest["records"] if r["split"] == "test" and not r["is_reference"]]
    saved_refs = read_json(source_run / "reference_manifest.json")
    saved_targets = read_json(source_run / "generation_targets_manifest.json")
    if (saved_refs["manifest_fingerprint"] != manifest["fingerprint"] or saved_targets["manifest_fingerprint"] != manifest["fingerprint"]
            or saved_refs["references"] != references or saved_targets["targets"] != targets
            or saved_targets["target_count"] != len(targets)):
        raise ValueError("Reference/target export differs from the frozen test split.")
    snapshot = read_json(source_run / "run_config.json")
    checkpoint = Path(snapshot["weights_dir"]) / "best.pt"
    checkpoint_sha = file_sha256(checkpoint)
    if checkpoint_sha != read_json(source_run / "training_summary.json")["best_checkpoint_sha256"]:
        raise ValueError("Frozen classifier checkpoint changed since model selection.")
    protected = [source_run / name for name in ("split_manifest.json", "reference_manifest.json", "generation_targets_manifest.json",
                 "run_config.json", "training_summary.json")]
    protected.append(checkpoint)
    baseline = source_run / "evaluation_test" / "evaluation_summary.json"
    if not baseline.is_file():
        raise ValueError("Phase 1 original-test evaluation must be completed before phase 2.")
    evaluated = read_json(baseline)
    expected_test_count = sum(r["split"] == "test" for r in manifest["records"])
    if (evaluated["status"] != "completed" or evaluated["checkpoint_sha256"] != checkpoint_sha
            or evaluated["manifest_fingerprint"] != manifest["fingerprint"] or evaluated["sample_count"] != expected_test_count
            or evaluated["evaluation_role"] != "Real_all"):
        raise ValueError("Phase 1 baseline and generation source differ.")
    protected.append(baseline)
    references, targets, reference_selection = select_reference_roles(manifest, reference_policy, selection_receipt, fixed_references)
    return {"source_run": str(source_run), "dataset_root": manifest["dataset_root"], "classes": classes,
            "manifest_fingerprint": manifest["fingerprint"], "classifier_checkpoint": str(checkpoint),
            "classifier_checkpoint_sha256": checkpoint_sha, "source_artifact_hashes": {str(p): file_sha256(p) for p in protected},
            "references": references, "targets": targets, "total_source_target_count": len(targets),
            "reference_selection": reference_selection}


def create_state(plan, settings):
    def entry(item, requested):
        return dict(item, source_image=str(resolve_source(item, plan["dataset_root"])),
                    preparation_status="pending" if requested else "not_requested",
                    status="pending_detection" if requested else "not_requested", assets=None,
                    asset_hashes={}, generation_attempts=0)
    return {"schema_version": 1, "source_type": "generated_test", "status": "created", "settings": settings,
            "source_run": plan["source_run"], "dataset_root": plan["dataset_root"], "classes": plan["classes"],
            "manifest_fingerprint": plan["manifest_fingerprint"], "classifier_checkpoint_sha256": plan["classifier_checkpoint_sha256"],
            "reference_selection": plan["reference_selection"],
            "source_artifact_hashes": plan["source_artifact_hashes"], "total_source_target_count": plan["total_source_target_count"],
            "references": {label: dict(entry(item, label in plan["classes"]), segmentation_status="pending" if label in plan["classes"] else "not_requested")
                           for label, item in plan["references"].items()},
            "targets": [entry(item, item["class_label"] in plan["classes"]) for item in plan["targets"]],
            "runtime": {"mobile_sam_loads": 0, "reference_image_encodes": 0, "foundhand_loads": 0}, "invocations": []}


# ---------------------------------------------------------------- asset paths (honouring relocation)
@lru_cache(maxsize=16)
def _read_locations(path, modified, size):
    return read_json(path)


def classes_location(root):
    """Honor a completed run's explicit class-folder relocation registry."""
    root = Path(root).resolve()
    path = root / "asset_locations.json"
    if not path.is_file():
        return root / "classes"
    info = path.stat()
    values = _read_locations(str(path), info.st_mtime_ns, info.st_size)
    if (values.get("schema_version") != 1 or values.get("prefix") != "classes"
            or Path(values["generation_run"]).resolve() != root):
        raise ValueError("Invalid generated-run asset location registry.")
    mapped = Path(values["classes_root"])
    if not mapped.is_absolute():
        raise ValueError("Registered classes_root must be absolute.")
    return mapped.resolve()


def asset(root, name):
    """Resolve a run-relative asset path, mapping ``classes/...`` through any registered relocation."""
    root = Path(root).resolve()
    path = Path(name)
    original = path.resolve() if path.is_absolute() else (root / path).resolve()
    if not original.is_relative_to(root):
        raise ValueError(f"Generated-run assets must remain inside their run: {name}")
    relative = original.relative_to(root)
    if relative.parts and relative.parts[0] == "classes":
        base = classes_location(root)
        mapped = (base / Path(*relative.parts[1:])).resolve()
        if not mapped.is_relative_to(base):
            raise ValueError(f"Generated-run asset escapes its registered classes directory: {name}")
        return mapped
    return original


def portable_assets(values, root):
    output = dict(values)
    for key in ASSET_NAMES:
        if output.get(key):
            output[key] = asset(root, output[key]).relative_to(Path(root).resolve()).as_posix()
    return output


def hash_assets(item, root):
    values = item.get("assets") or {}
    return {name: file_sha256(asset(root, values[name])) for name in ASSET_NAMES if values.get(name)}


def validate_resume(state, root, plan, settings):
    if state.get("schema_version") != 1 or state.get("source_type") != "generated_test" or state["settings"] != settings:
        raise ValueError("Generation state schema/settings changed; start a separate run.")
    if (state["manifest_fingerprint"] != plan["manifest_fingerprint"] or state["classes"] != plan["classes"]
            or state["classifier_checkpoint_sha256"] != plan["classifier_checkpoint_sha256"]
            or state["dataset_root"] != plan["dataset_root"] or state["source_run"] != plan["source_run"]
            or state["source_artifact_hashes"] != plan["source_artifact_hashes"]):
        raise ValueError("Original classifier/test provenance changed on resume.")
    saved_selection = state.get("reference_selection")
    if saved_selection is None:
        if plan["reference_selection"]["policy"] != "frozen_manifest":
            raise ValueError("Reference policy changed; start a separate generation run.")
    elif saved_selection != plan["reference_selection"]:
        raise ValueError("Reference policy/roles changed; start a separate generation run.")
    for path, digest in state.get("role_artifact_hashes", {}).items():
        if file_sha256(asset(root, path)) != digest:
            raise ValueError("Derived reference/target export changed on resume.")
    originals = {r["sample_id"]: r for r in plan["targets"]}
    if len(state["targets"]) != len(originals) or {r["sample_id"] for r in state["targets"]} != set(originals):
        raise ValueError("Resume target identities changed.")
    for row in list(state["references"].values()) + state["targets"]:
        original = plan["references"][row["class_label"]] if row["is_reference"] else originals[row["sample_id"]]
        if any(row[k] != original[k] for k in original):
            raise ValueError("Reference/target identity changed on resume.")
        if row.get("asset_hashes") and hash_assets(row, root) != row["asset_hashes"]:
            raise ValueError(f"Prepared assets changed for {row['sample_id']}.")
        if row["status"] == "success":
            path = asset(root, row["generated_image"])
            if file_sha256(path) != row["generated_sha256"]:
                raise ValueError(f"Generated pixels changed for {row['sample_id']}.")


def summary(state):
    requested = [r for r in state["targets"] if r["class_label"] in state["classes"]]
    counts = Counter(r["status"] for r in requested)
    failures = sum(counts[s] for s in ("failed_detection", "failed_generation", "blocked_reference"))
    return {"source_type": "generated_test", "status": state["status"], "manifest_fingerprint": state["manifest_fingerprint"],
            "reference_selection": state.get("reference_selection", {"policy": "frozen_manifest"}),
            "classifier_checkpoint_sha256": state["classifier_checkpoint_sha256"], "classes": state["classes"],
            "total_source_target_count": state["total_source_target_count"], "requested_target_count": len(requested),
            "success_count": counts["success"], "failed_count": failures,
            "pending_count": len(requested)-counts["success"]-failures,
            "status_counts": dict(counts), "coverage": counts["success"]/len(requested) if requested else 0,
            "reference_statuses": {c: {"detection": state["references"][c]["preparation_status"],
                                     "segmentation": state["references"][c]["segmentation_status"],
                                     "error": state["references"][c].get("error")} for c in state["classes"]},
            "per_class": {c: dict(Counter(r["status"] for r in requested if r["class_label"] == c)) for c in state["classes"]},
            "runtime": state["runtime"], "generated_images_segmented": 0, "truth_images_segmented": 0,
            "generation_seed": state["settings"]["seed"], "sampling_steps": state["settings"]["steps"],
            "classifier_evaluated": False}


# ---------------------------------------------------------------- persistence
def checkpoint_state(root, state):
    write_json(Path(root) / "generation_manifest.json", state)
    write_json(Path(root) / "generation_summary.json", summary(state))


def journal_path(root, row):
    role = "references" if row["is_reference"] else "targets"
    return Path(root) / "journal" / role / (json_digest(row["sample_id"])[:20] + ".json")


def persist_entry(root, row):
    write_json(journal_path(root, row), row)


def persist_runtime(root, state):
    write_json(Path(root) / "runtime.json", state["runtime"])


def restore_journal(root, state):
    runtime = Path(root) / "runtime.json"
    if runtime.is_file():
        state["runtime"] = read_json(runtime)
    for label, row in list(state["references"].items()):
        path = journal_path(root, row)
        if path.is_file():
            replacement = read_json(path)
            if replacement["sample_id"] != row["sample_id"]:
                raise ValueError("Reference journal identity changed.")
            state["references"][label] = replacement
    for i, row in enumerate(state["targets"]):
        path = journal_path(root, row)
        if path.is_file():
            replacement = read_json(path)
            if replacement["sample_id"] != row["sample_id"]:
                raise ValueError("Target journal identity changed.")
            state["targets"][i] = replacement
    return state


# ---------------------------------------------------------------- generated records and relocation
def generated_records(root, *, verify=True, state=None):
    """All successful identities, with current paths; never recurse into truth/comparisons."""
    root = Path(root).resolve()
    if state is None:
        state = restore_journal(root, read_json(root / "generation_manifest.json"))
    records = []
    for row in state["targets"]:
        if row["status"] != "success":
            continue
        path = asset(root, row["generated_image"])
        if not path.is_file() or (verify and file_sha256(path) != row["generated_sha256"]):
            raise ValueError(f"Missing or changed raw generated image: {row['sample_id']}")
        records.append({"sample_id": row["sample_id"], "class_label": row["class_label"], "label_index": row["label_index"],
                        "source_image": row["source_image"], "source_sha256": row["sha256"],
                        "generated_image": str(path), "generated_sha256": row["generated_sha256"],
                        "input_fingerprint": row["input_fingerprint"]})
    return records


def register_classes_location(root, classes_root):
    """Register a completed run's moved class folders after verifying every hash."""
    root, classes_root = Path(root).resolve(), Path(classes_root).resolve()
    manifest_path = root / "generation_manifest.json"
    state = restore_journal(root, read_json(manifest_path))
    result = summary(state)
    if state["status"] not in ("completed", "completed_with_failures") or result["pending_count"]:
        raise ValueError("Only a completed generation run can register moved class folders.")
    if classes_root == root / "classes" or not classes_root.is_dir():
        raise ValueError("Provide the existing new directory directly containing A-Z.")
    if not all((classes_root / c / ("generated_" + c)).is_dir() for c in state["classes"]):
        raise ValueError("The new directory must contain each class/generated_{class} folder.")
    prior = root / "asset_locations.json"
    if prior.exists() and Path(read_json(prior)["classes_root"]).resolve() != classes_root:
        raise ValueError("A different relocation is already registered; preserve its audit before changing it.")

    def relocated(name):
        path = Path(name)
        relative = path.relative_to(root) if path.is_absolute() else path
        if not relative.parts or relative.parts[0] != "classes" or ".." in relative.parts:
            raise ValueError(f"Expected an original classes-relative asset: {name}")
        resolved = (classes_root / Path(*relative.parts[1:])).resolve()
        if not resolved.is_relative_to(classes_root):
            raise ValueError("Relocated asset escapes its registered directory.")
        return resolved

    checked_assets = 0
    for row in list(state["references"].values()) + state["targets"]:
        values = row.get("assets") or {}
        for key, digest in row.get("asset_hashes", {}).items():
            path = relocated(values[key])
            if not path.is_file() or file_sha256(path) != digest:
                raise ValueError(f"Moved conditioning/truth/pose asset differs: {row['sample_id']}: {key}")
            checked_assets += 1
    expected = set()
    for row in state["targets"]:
        if row["status"] != "success":
            continue
        path = relocated(row["generated_image"])
        if not path.is_file() or file_sha256(path) != row["generated_sha256"]:
            raise ValueError(f"Moved raw PNG differs: {row['sample_id']}")
        expected.add(path)
    actual = {p.resolve() for c in state["classes"] for p in (classes_root / c / ("generated_" + c)).glob("*.png")}
    if actual != expected:
        raise ValueError("Moved raw PNG inventory differs from the saved successful identities.")
    location = {"schema_version": 1, "prefix": "classes", "generation_run": str(root), "classes_root": str(classes_root),
                "generation_manifest_sha256": file_sha256(manifest_path), "manifest_fingerprint": state["manifest_fingerprint"],
                "role_fingerprint": state["reference_selection"]["role_fingerprint"], "verified_generated_count": len(expected),
                "verified_prepared_asset_count": checked_assets, "original_records_unchanged": True}
    write_json(prior, location)
    records = generated_records(root, verify=False)
    for row in records:
        row["generated_image"] = Path(row["generated_image"]).relative_to(classes_root).as_posix()
    write_json(classes_root / "generated_dataset_manifest.json", {
        "schema_version": 1, "source_type": "generated_test_dataset", "generation_run": str(root),
        "dataset_root": str(classes_root), "manifest_fingerprint": state["manifest_fingerprint"],
        "role_fingerprint": state["reference_selection"]["role_fingerprint"], "sample_count": len(records),
        "planned_target_count": result["requested_target_count"], "status_counts": result["status_counts"], "records": records})
    write_json(root / "relocation_validation.json", dict(location, dataset_manifest=str(classes_root / "generated_dataset_manifest.json")))
    print(f"Registered moved class assets: {classes_root}; {len(expected)} raw PNGs verified.", flush=True)
    return location
