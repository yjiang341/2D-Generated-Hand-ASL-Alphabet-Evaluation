"""Main-dispatched, model-free keypoint/KNN experiment: JSON evidence plus a slide PDF."""
from pathlib import Path

from scripts.data.io_utils import file_sha256, timestamp, write_json
from scripts.pose_audit.analysis import analyze, load_pose_records

SCORE_FIELDS = ("sample_id", "true_label", "predicted_label", "correct", "handedness",
    "handedness_score", "image_number", "classifier_confidence", "score_status",
    "neighbor_count", "correct_neighbor_count", "knn_error_fraction_cosine",
    "knn_error_fraction_euclidean", "mean5_correct_cosine", "mean5_correct_euclidean",
    "nearest_correct_sample_id", "nearest_correct_cosine", "nearest_correct_euclidean",
    "finger_thumb_distance", "finger_index_distance", "finger_middle_distance",
    "finger_ring_distance", "finger_pinky_distance", "real_path", "generated_path",
    "keypoints_preview", "prepared_folder")
EXCLUSION_FIELDS = ("sample_id", "true_label", "predicted_label", "correct", "handedness", "hand_count", "reason")
PAIR_FIELDS = ("sample_id", "true_label", "predicted_label", "handedness", "nearest_correct_sample_id",
               "nearest_correct_cosine", "nearest_correct_euclidean", "mean5_correct_cosine", "knn_error_fraction_cosine")


def _select(rows, fields):
    return [{name: row.get(name) for name in fields} for row in rows]


def run_pose_audit(cfg):
    stamp = timestamp(cfg.RUN_TIMEZONE)
    destination = Path(cfg.POSE_AUDIT_OUTPUT_DIR).resolve() / f"{stamp}_pose_distance"
    pdf_path = Path(cfg.POSE_AUDIT_PDF_DIR).resolve() / f"pose_distance_{stamp}.pdf"
    if pdf_path.exists():
        raise FileExistsError(pdf_path)
    destination.mkdir(parents=True, exist_ok=False)
    print(f"Keypoint experiment: {destination}", flush=True)
    write_json(destination / "status.json", {"status": "running"})
    try:
        settings = {"k": cfg.POSE_AUDIT_K, "exclude_nearby_number": cfg.POSE_AUDIT_EXCLUDE_NEARBY_NUMBER,
                    "verify_image_hashes": cfg.POSE_AUDIT_VERIFY_IMAGE_HASHES,
                    "paired_dir": str(Path(cfg.POSE_AUDIT_PAIRED_DIR).resolve()),
                    "generated_root": str(Path(cfg.POSE_AUDIT_GENERATED_ROOT).resolve())}
        records, source_exclusions, provenance = load_pose_records(settings["paired_dir"],
            settings["generated_root"], verify_images=settings["verify_image_hashes"])
        print(f"Loaded {len(records)} single-hand poses; {len(source_exclusions)} multi-hand exclusions.", flush=True)
        scores, summary, alignment_exclusions = analyze(records, k=settings["k"],
            exclude_nearby=settings["exclude_nearby_number"])
        exclusions = source_exclusions + alignment_exclusions
        summary["counts"].update(total_paired=provenance["paired_count"],
            multi_hand_excluded=len(source_exclusions), total_errors=provenance["generated_error_count"],
            planned_targets=provenance["planned_target_count"],
            generation_failures=provenance["generation_failed_count"],
            original_accuracy=provenance["original_accuracy"],
            generated_accuracy=provenance["generated_accuracy"])
        write_json(destination / "sample_scores.json", _select(scores, SCORE_FIELDS))
        write_json(destination / "excluded_cases.json", _select(exclusions, EXCLUSION_FIELDS))
        write_json(destination / "nearest_correct_pairs.json",
                   _select([r for r in scores if not r["correct"] and r["score_status"] == "ok"], PAIR_FIELDS))
        write_json(destination / "analysis_summary.json", summary)  # includes per_class and major_transitions
        write_json(destination / "source_manifest.json", {"settings": settings, "provenance": provenance,
            "method_version": 1, "training_performed": False, "generation_performed": False,
            "classification_inference_performed": False})
        from scripts.pose_audit.report import build_report
        build_report(pdf_path, summary, scores, exclusions, provenance, destination)
        from pypdf import PdfReader
        pages = len(PdfReader(str(pdf_path)).pages)
        if not 12 <= pages <= 15:
            raise RuntimeError(f"Expected a 12-15-page PDF; got {pages} pages.")
        result = {"status": "completed", "output_dir": str(destination), "pdf_path": str(pdf_path),
                  "pdf_page_count": pages, "pdf_sha256": file_sha256(pdf_path),
                  "score_count": len(scores), "exclusion_count": len(exclusions),
                  "source_hash_verified": settings["verify_image_hashes"]}
        write_json(destination / "status.json", result)
        print(f"Keypoint experiment complete: {len(scores)} aligned poses, {pages}-page PDF: {pdf_path}", flush=True)
        return result
    except (Exception, KeyboardInterrupt) as exc:
        pdf_path.unlink(missing_ok=True)
        write_json(destination / "status.json", {"status": "interrupted" if isinstance(exc, KeyboardInterrupt)
            else "failed", "error": f"{type(exc).__name__}: {exc}"})
        raise
