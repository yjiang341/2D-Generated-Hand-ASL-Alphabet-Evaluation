"""Single-letter run records (JSON) and truth/raw/keypoint comparison grids (PNG); no model calls."""
import math
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from scripts.data.io_utils import read_json, write_json


def pil_font(size):
    """Prefer a readable TrueType font, with a portable Pillow fallback."""
    for name in ("DejaVuSans.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def _relative(path, root):
    return Path(os.path.relpath(path, root)).as_posix()


def _resolve(path, root):
    path = Path(path)
    return path if path.is_absolute() else Path(root) / path


def _portable(value, root):
    if isinstance(value, dict):
        return {key: _portable(item, root) for key, item in value.items() if not key.startswith("_")}
    if isinstance(value, (tuple, list)):
        return [_portable(item, root) for item in value]
    if isinstance(value, (str, Path)):
        path = Path(value)
        if path.is_absolute() and path.is_relative_to(root):
            return _relative(path, root)
        return str(value)
    return value


def _panel(path, label, size=256, blank=False):
    panel = Image.new("RGB", (size, size + 40), "white")
    if path:
        try:
            with Image.open(path) as image:
                if image.size != (size, size):
                    raise ValueError(f"Report assets must use model geometry, got {image.size}: {path}")
                panel.paste(image.convert("RGB"), (0, 0))
        except (OSError, FileNotFoundError):
            ImageDraw.Draw(panel).text((8, 110), "MISSING ASSET", fill="red", font=pil_font(16))
    elif not blank:
        ImageDraw.Draw(panel).text((8, 110), label, fill="#555555", font=pil_font(14))
    ImageDraw.Draw(panel).text((6, size + 6), label[:42], fill="black", font=pil_font(12))
    return panel


def save_image_group(report_dir, report, batch_dir):
    """Columns: reference + targets. Rows: truth / raw generated / original + keypoints."""
    root = Path(batch_dir)
    report_dir = Path(report_dir)
    entries = [("Reference", report.get("reference"))] + [
        (item["filename"], item) for item in report.get("targets", [])]
    canvas = Image.new("RGB", (256 * len(entries), 296 * 3), "white")
    for column, (name, item) in enumerate(entries):
        item = item or {}
        paths = [item.get("ground_truth_image"), item.get("generated_raw_image"), item.get("keypoints_preview")]
        labels = [f"Truth: {name}", "Generated: " + item.get("status", "reference"), "Original + keypoints: " + name]
        if column == 0:
            paths[1] = None
            labels[1] = "Reference (no generated image)"
        for row, (path, label) in enumerate(zip(paths, labels)):
            canvas.paste(_panel(_resolve(path, root) if path else None, label, blank=column == 0 and row == 1),
                         (256 * column, 296 * row))
    destination = report_dir / "comparison.png"
    temporary = destination.with_suffix(".tmp.png")
    canvas.save(temporary)
    temporary.replace(destination)
    report["comparison_grid"] = str(destination.resolve())
    return destination


def write_image_batch(batch_dir, jobs, settings):
    root = Path(batch_dir).resolve()
    if len(jobs) != 1:
        raise ValueError("An image run must contain exactly one class.")
    job = jobs[0]
    report = job.get("_report", {"source_type": "image", "class_label": job["class_label"], "reference": None, "targets": []})
    save_image_group(root, report, root)
    public_report = _portable(report, root)
    selected = {key: public_report.get(key) for key in (
        "source_type", "class_label", "reference", "requested_target_count", "target_shortfall", "target_rejections")}
    selected["targets"] = [{key: value for key, value in target.items() if key not in
                            {"generated_raw_image", "metrics", "metric_error", "error", "seed", "status", "metric_status"}}
                           for target in public_report.get("targets", [])]
    write_json(root / "selected_targets.json", selected)
    write_json(root / "comparison_results.json", dict(public_report, job_status=job["status"], job_error=job.get("error")))
    write_json(root / "run_config.json", _portable(settings, root))
    record = {key: value for key, value in job.items() if not key.startswith("_")}
    record["report"] = report
    manifest = {"schema_version": 2, "source_type": "image", "settings": settings, "jobs": [record]}
    write_json(root / "batch_manifest.json", _portable(manifest, root))
    targets = report.get("targets", [])
    summary = {"source_type": "image", "class_label": job["class_label"], "status": job["status"],
               "error": job.get("error"), "selected_targets": len(targets),
               "requested_targets": report.get("requested_target_count", settings.get("num_targets")),
               "target_shortfall": report.get("target_shortfall", 0),
               "success_count": sum(item.get("status") == "success" for item in targets),
               "failed_count": sum(item.get("status") == "failed" for item in targets),
               "metric_failed_count": sum(item.get("metric_status") == "failed" for item in targets),
               "metric_space": "full_image_raw_RGB", "reference_fixed": True,
               "reference_background": settings.get("reference_background", "original"),
               "reference_segmentation_used": bool(report.get("reference") and report["reference"].get("conditioning_mask")),
               "generated_segmentation_used": False, "truth_segmentation_used": False,
               "target_errors": {item["sample_id"]: item.get("error") or item.get("metric_error")
                                 for item in targets if item.get("error") or item.get("metric_error")}}
    for metric in ("psnr", "ssim", "lpips"):
        values = [item.get("metrics", {}).get(metric) for item in targets if item.get("status") == "success"]
        values = [float(value) for value in values if value is not None and math.isfinite(float(value))]
        summary[metric] = {"mean": sum(values) / len(values) if values else None, "valid_count": len(values)}
    write_json(root / "batch_summary.json", summary)
    return summary


def rebuild_image_batch(batch_dir):
    root = Path(batch_dir).expanduser().resolve()
    manifest = read_json(root / "batch_manifest.json")
    if manifest.get("source_type") != "image" or manifest.get("schema_version") != 2:
        raise ValueError("Expected a schema-2 full-image run.")
    jobs = []
    for record in manifest["jobs"]:
        job = dict(record)
        job["report_dir"] = str(root)
        job["_report"] = job.pop("report")
        jobs.append(job)
    return write_image_batch(root, jobs, manifest["settings"])
