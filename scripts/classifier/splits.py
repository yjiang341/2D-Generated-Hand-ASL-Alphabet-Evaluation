"""Immutable class-balanced splits; exact image duplicates cannot cross splits."""
from collections import Counter
import hashlib
import io
from pathlib import Path
import random
from PIL import Image
from scripts.data.io_utils import discover_class_images, file_sha256, json_digest, read_json, write_json

SPLITS = ("train", "validation", "test")


def resolve_source(record, root):
    root = Path(root).resolve()
    path = (root / record["path"]).resolve()
    if not path.is_relative_to(root / record["class_label"]) or path.parent != root / record["class_label"]:
        raise ValueError(f"Image must remain inside its class directory: {record['path']}")
    return path


def prepare_split_manifest(root, classes, samples_per_class, ratios, seed, reference_seed, destination):
    """Pick unique images first, then sklearn-shuffle per class with exact counts."""
    from sklearn.model_selection import train_test_split
    root = Path(root).expanduser().resolve()
    classes = list(classes)
    if classes != list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"):
        raise ValueError("The classifier requires exactly A-Z in that order.")
    if isinstance(samples_per_class, bool) or not isinstance(samples_per_class, int) or samples_per_class < 10:
        raise ValueError("samples_per_class must be an integer >= 10.")
    if len(ratios) != 3 or any(not 0 < r < 1 for r in ratios) or abs(sum(ratios) - 1) > 1e-9:
        raise ValueError("Split ratios must be three positive fractions summing to one.")
    train_count, val_count = round(samples_per_class * ratios[0]), round(samples_per_class * ratios[1])
    test_count = samples_per_class - train_count - val_count
    if min(train_count, val_count) < 1 or test_count < 2:
        raise ValueError("Need train/validation samples and at least two test images per class.")
    if Path(destination).exists():
        raise FileExistsError(f"Refusing to overwrite split manifest: {destination}")
    records, duplicates, seen_pixels = [], [], {}
    for label_index, label in enumerate(classes):
        candidates = [p for p in discover_class_images(root, label) if p.suffix.lower() in (".jpg", ".jpeg")]
        random.Random(seed + label_index).shuffle(candidates)
        selected = []
        for path in candidates:
            raw = path.read_bytes()
            with Image.open(io.BytesIO(raw)) as image:
                if image.size != (200, 200):
                    raise ValueError(f"Expected a full 200x200 source: {path}, got {image.size}")
                pixel_hash = hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()
            relative = path.relative_to(root).as_posix()
            if pixel_hash in seen_pixels:
                previous = seen_pixels[pixel_hash]
                if previous["class_label"] != label:
                    raise ValueError(f"Identical RGB pixels have conflicting labels: {relative}, {previous['path']}")
                duplicates.append({"path": relative, "duplicate_of": previous["path"]})
                continue
            item = {"sample_id": f"{label}/{path.name}", "path": relative, "class_label": label,
                    "label_index": label_index, "sha256": hashlib.sha256(raw).hexdigest(), "pixel_sha256": pixel_hash}
            seen_pixels[pixel_hash] = item
            selected.append(item)
            if len(selected) == samples_per_class:
                break
        if len(selected) < samples_per_class:
            raise ValueError(f"{label}: need {samples_per_class} unique images, found {len(selected)}.")
        train, holdout = train_test_split(selected, train_size=train_count, random_state=seed + label_index, shuffle=True)
        validation, test = train_test_split(holdout, train_size=val_count, random_state=seed + 100 + label_index, shuffle=True)
        reference_id = random.Random(reference_seed + label_index).choice(test)["sample_id"]
        for split, items in zip(SPLITS, (train, validation, test)):
            for item in items:
                records.append(dict(item, split=split, is_reference=item["sample_id"] == reference_id))
        print(f"Split {label}: train={len(train)}, validation={len(validation)}, test={len(test)} (1 reference reserved)", flush=True)
    manifest = {"schema_version": 1, "dataset_root": str(root), "classes": classes,
                "class_to_idx": {c: i for i, c in enumerate(classes)}, "samples_per_class": samples_per_class,
                "ratios": list(ratios), "seed": seed, "reference_seed": reference_seed,
                "records": records, "excluded_duplicates": duplicates,
                "reference_status": "fixed_identity_not_yet_validated_by_MediaPipe_or_MobileSAM",
                "split_protocol": "per_class_random_after_exact_RGB_deduplication",
                "limitations": ["No signer/session identifiers are available; this is not a signer-independent split.",
                                "Near-duplicate images are not automatically grouped; exact RGB duplicates are removed."]}
    manifest["fingerprint"] = json_digest({k: v for k, v in manifest.items() if k != "dataset_root"})
    validate_manifest(manifest)
    write_json(destination, manifest)
    return manifest


def validate_manifest(manifest):
    if manifest.get("schema_version") != 1 or manifest.get("classes") != list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"):
        raise ValueError("Expected an A-Z classifier split manifest, schema 1.")
    classes = manifest["classes"]
    if manifest["class_to_idx"] != {c: i for i, c in enumerate(classes)}:
        raise ValueError("Class mapping must use A=0 through Z=25.")
    expected = json_digest({k: v for k, v in manifest.items() if k not in ("dataset_root", "fingerprint")})
    if expected != manifest["fingerprint"]:
        raise ValueError("Split manifest fingerprint mismatch.")
    ids, pixels = set(), set()
    counts, references = Counter(), Counter()
    for item in manifest["records"]:
        if item["sample_id"] in ids or item["pixel_sha256"] in pixels:
            raise ValueError("Repeated image identity or identical RGB pixels in split manifest.")
        ids.add(item["sample_id"])
        pixels.add(item["pixel_sha256"])
        if item["class_label"] not in classes or item["label_index"] != classes.index(item["class_label"]) or item["split"] not in SPLITS:
            raise ValueError("Invalid class or split in manifest.")
        resolve_source(item, manifest["dataset_root"])
        counts[item["class_label"], item["split"]] += 1
        if item["is_reference"]:
            if item["split"] != "test":
                raise ValueError("Reference must be reserved from its own class's test split.")
            references[item["class_label"]] += 1
    n = manifest["samples_per_class"]
    tr, va = round(n * manifest["ratios"][0]), round(n * manifest["ratios"][1])
    for label in classes:
        if [counts[label, split] for split in SPLITS] != [tr, va, n-tr-va] or references[label] != 1:
            raise ValueError(f"Invalid split counts or reference count for {label}.")
    return manifest


def load_manifest(path, verify_files=False, splits=SPLITS):
    manifest = validate_manifest(read_json(path))
    if verify_files:
        for item in manifest["records"]:
            if item["split"] in splits and file_sha256(resolve_source(item, manifest["dataset_root"])) != item["sha256"]:
                raise ValueError(f"Source content changed after split preparation: {item['path']}")
    return manifest
