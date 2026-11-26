"""Paginated truth / generated / keypoint comparison PNGs and the run summary JSON; no model inference."""
from pathlib import Path
import shutil

from scripts.data.io_utils import read_json, write_json
from scripts.generated_test.manifest import asset, restore_journal, summary
from scripts.report.image_report import save_image_group


def _display_row(row, root):
    values = dict(row.get("assets") or {})
    values.update(filename=Path(row["path"]).name, status=row["status"])
    for key in ("ground_truth_image", "original_image", "keypoints_preview"):
        if values.get(key):
            values[key] = str(asset(root, values[key]))
    if row.get("generated_image"):
        values["generated_raw_image"] = str(asset(root, row["generated_image"]))
    return values


def write_generated_test_report(root, state):
    """classes/{L}/comparisons/page_NNN/comparison.png (+ classes/{L}/comparison.png) and generation_summary.json."""
    root = Path(root).resolve()
    result = summary(state)
    page_size = state["settings"]["page_size"]
    pages = {}
    for label in state["classes"]:
        folder = asset(root, Path("classes") / label)
        folder.mkdir(parents=True, exist_ok=True)
        rows = [r for r in state["targets"] if r["class_label"] == label and (r.get("assets") or r.get("generated_image"))]
        chunks = [rows[start:start+page_size] for start in range(0, len(rows), page_size)] or [[]]
        pages[label] = []
        for page, chunk in enumerate(chunks, 1):
            destination = folder / "comparisons" / f"page_{page:03d}"
            destination.mkdir(parents=True, exist_ok=True)
            report = {"reference": _display_row(state["references"][label], root),
                      "targets": [_display_row(r, root) for r in chunk]}
            path = save_image_group(destination, report, root)
            pages[label].append(str(path))
            if page == 1:
                shutil.copyfile(path, folder / "comparison.png")
    result["comparison_pages"] = pages
    write_json(root / "generation_summary.json", result)
    return result


def rebuild_generated_test_report(root):
    root = Path(root).resolve()
    state = restore_journal(root, read_json(root / "generation_manifest.json"))
    return write_generated_test_report(root, state)
