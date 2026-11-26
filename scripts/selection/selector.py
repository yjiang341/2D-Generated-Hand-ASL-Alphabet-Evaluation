"""Fix one in-class reference and sample distinct same-class targets with a local RNG."""
from pathlib import Path
import random

from scripts.data.io_utils import natural_key


def find_reference_image(images, prepare, manual_reference=None):
    """Fix the first natural-sorted image or a manual in-class image; never replace it."""
    paths = sorted((Path(p).resolve() for p in images), key=natural_key)
    if not paths:
        raise ValueError("The selected class has no reference images.")
    if manual_reference is not None:
        wanted = Path(manual_reference).expanduser().resolve()
        if not Path(manual_reference).expanduser().is_absolute():
            wanted = (paths[0].parent / manual_reference).resolve()
        if wanted not in paths:
            raise ValueError("Manual reference must be one of the selected class images.")
    else:
        wanted = paths[0]
    try:
        reference = prepare(wanted)
    except Exception as exc:
        raise ValueError(f"Fixed reference failed: {wanted}: {type(exc).__name__}: {exc}") from exc
    reference["selection_method"] = "manual" if manual_reference is not None else "first_natural"
    return reference, []


def select_target_images(images, reference, prepare, num_targets=25, selection_mode="random", seed=2026):
    """Select valid images without replacement; never force rejected images in."""
    if isinstance(num_targets, bool) or not isinstance(num_targets, int) or num_targets < 1 or selection_mode not in ("random", "natural"):
        raise ValueError("Invalid image target selection options.")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("The target sampling seed must be an integer.")
    excluded = Path(reference["source_image"]).resolve()
    pool = list(dict.fromkeys(Path(p).resolve() for p in images if Path(p).resolve() != excluded))
    if selection_mode == "random":
        random.Random(seed).shuffle(pool)
    targets, rejected = [], []
    for path in pool:
        if len(targets) >= num_targets:
            break
        try:
            targets.append(prepare(path))
        except Exception as exc:
            rejected.append({"source_image": str(path), "error": f"{type(exc).__name__}: {exc}"})
    return targets, rejected
