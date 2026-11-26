"""Shared file I/O: class-image discovery, image read/write, JSON, hashes, timestamps."""
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re
from zoneinfo import ZoneInfo

import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASS_LABELS = (*"ABCDEFGHIJKLMNOPQRSTUVWXYZ", "del", "nothing", "space")


# ---------------------------------------------------------------- images
def natural_key(path):
    return tuple((0, int(x)) if x.isdigit() else (1, x.casefold())
                 for x in re.split(r"(\d+)", Path(path).name))


def validate_class_label(class_label):
    if not isinstance(class_label, str) or class_label not in CLASS_LABELS:
        raise ValueError("Class must be A-Z, del, nothing, or space.")
    return class_label


def discover_class_images(train_dir, class_label, *, allow_flat=False):
    """Natural-sorted images of one class folder (or a flat test folder)."""
    root = Path(train_dir).expanduser().resolve()
    validate_class_label(class_label)
    folder = (root / class_label).resolve()
    if allow_flat and root.is_dir() and not folder.is_dir():
        pattern = re.compile(re.escape(class_label) + r"(?:_test)?(?:\d+)?$", re.IGNORECASE)
        paths = sorted((p.resolve() for p in root.iterdir() if p.is_file()
                        and p.suffix.lower() in IMAGE_EXTENSIONS and pattern.fullmatch(p.stem)), key=natural_key)
        if any(p.parent != root for p in paths):
            raise ValueError("Image symlinks must remain inside the dataset directory.")
        if not paths:
            raise ValueError(f"No flat test images for class {class_label} in {root}")
        return paths
    if folder.parent != root or not folder.is_dir():
        raise FileNotFoundError(f"Class directory missing: {folder}")
    paths = sorted((p.resolve() for p in folder.iterdir()
                    if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS), key=natural_key)
    if any(p.parent != folder for p in paths):
        raise ValueError("Image symlinks must remain inside the class directory.")
    if not paths:
        raise ValueError(f"No images in {folder}")
    return paths


def read_image_bgr(path):
    import cv2 as cv
    path = Path(path)
    # imdecode supports Windows paths containing non-ASCII characters.
    image = cv.imdecode(np.fromfile(path, dtype=np.uint8), cv.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode image: {path}")
    return image


def save_image(path, image):
    import cv2 as cv
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv.imwrite(str(path), image):
        raise RuntimeError(f"Could not save image: {path}")


def image_sample_id(path):
    path = Path(path)
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", path.stem)
    digest = hashlib.sha256(path.name.encode("utf-8")).hexdigest()[:8]
    return f"{safe}_{digest}"


# ---------------------------------------------------------------- JSON / hashes
def _json_safe(value):
    """Valid JSON for Paths, NumPy scalars and non-finite floats; drop private '_' keys."""
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()
                if not (isinstance(key, str) and key.startswith("_"))}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path, value):
    """Atomic UTF-8 JSON write."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(_json_safe(value), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def timestamp(timezone_name):
    return datetime.now(ZoneInfo(timezone_name)).strftime("%Y%m%d_%H%M%S_%f")
