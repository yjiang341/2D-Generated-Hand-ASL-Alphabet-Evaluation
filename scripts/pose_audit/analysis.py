"""Saved-landmark audit: trace paired predictions to MediaPipe poses, align them, and score
class- and hand-matched cosine distance / 5-NN error risk with nearby frames withheld."""
from collections import defaultdict
from pathlib import Path
import re
from statistics import median

import numpy as np
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score

from scripts.data.io_utils import file_sha256, read_json

SAMPLE_NAME = re.compile(r"([A-Z])/\1(\d+)\.jpg\Z")
MAJOR_TRANSITIONS = (("D", "O"), ("T", "A"), ("X", "S"), ("V", "W"))
FINGERS = {"thumb": (1, 2, 3, 4), "index": (5, 6, 7, 8), "middle": (9, 10, 11, 12),
           "ring": (13, 14, 15, 16), "pinky": (17, 18, 19, 20)}


# ---------------------------------------------------------------- sources
def load_pose_records(paired_dir, generated_root, verify_images=True):
    """Trace frozen paired predictions to their saved MediaPipe pose arrays."""
    paired_dir = Path(paired_dir).resolve()
    generated_root = Path(generated_root).resolve()
    pairs_path = paired_dir / "paired_predictions.json"
    summary_path = paired_dir / "comparison_summary.json"
    pairs = read_json(pairs_path)
    summary = read_json(summary_path)
    if summary.get("status") != "completed" or len(pairs) != summary.get("paired_count"):
        raise ValueError("Paired evaluation is incomplete or its count changed.")
    if len({row["sample_id"] for row in pairs}) != len(pairs):
        raise ValueError("Duplicate paired sample identity.")
    records, exclusions = [], []
    for pair in pairs:
        match = SAMPLE_NAME.fullmatch(pair["sample_id"])
        if not match or match.group(1) != pair["true_label"]:
            raise ValueError(f"Unexpected sample identity: {pair['sample_id']}")
        label, image_number = match.group(1), int(match.group(2))
        generated_path = Path(pair["generated_path"]).resolve()
        generated_folder = generated_root / label / f"generated_{label}"
        if generated_path.parent != generated_folder or not generated_path.name.endswith("_generated.png"):
            raise ValueError(f"Generated image is outside its class folder: {pair['sample_id']}")
        stem = generated_path.name.removesuffix("_generated.png")
        if not stem.startswith(f"{label}{image_number}_"):
            raise ValueError(f"Generated filename does not match identity: {pair['sample_id']}")
        prepared_folder = generated_root / label / "inputs" / "targets" / stem
        prepared = read_json(prepared_folder / "prepared.json")
        original_path = Path(pair["real_path"]).resolve()
        if (prepared.get("sample_id") != stem or prepared.get("filename") != original_path.name
                or Path(prepared["source_image"]).resolve() != original_path
                or prepared.get("source_sha256") != pair["real_sha256"]):
            raise ValueError(f"Prepared identity differs from paired evaluation: {pair['sample_id']}")
        if verify_images and (file_sha256(original_path) != pair["real_sha256"]
                              or file_sha256(generated_path) != pair["generated_sha256"]):
            raise ValueError(f"Image content changed since evaluation: {pair['sample_id']}")
        if pair["generated_correct"] != (pair["generated_predicted_label"] == label):
            raise ValueError(f"Classifier outcome differs from labels: {pair['sample_id']}")
        points = np.load(prepared_folder / "keypoints_42x2.npy", allow_pickle=False)
        if points.shape != (42, 2) or not np.isfinite(points).all():
            raise ValueError(f"Invalid saved keypoint array: {pair['sample_id']}")
        hands = prepared["hands"]
        if len(hands) != prepared["hand_count"]:
            raise ValueError(f"Saved hand count mismatch: {pair['sample_id']}")
        common = {"sample_id": pair["sample_id"], "true_label": label,
                  "predicted_label": pair["generated_predicted_label"],
                  "correct": bool(pair["generated_correct"]), "image_number": image_number,
                  "real_path": str(original_path), "generated_path": str(generated_path),
                  "keypoints_preview": str(prepared_folder / "original_with_keypoints.png"),
                  "prepared_folder": str(prepared_folder), "hand_count": len(hands),
                  "classifier_confidence": float(pair["generated_confidence"])}
        if len(hands) != 1:
            exclusions.append(dict(common, reason="multi_hand_input"))
            continue
        hand = hands[0]
        side = hand["handedness"]
        if side not in ("Right", "Left"):
            exclusions.append(dict(common, reason="unknown_handedness"))
            continue
        slot = 0 if side == "Right" else 1
        selected = points[slot * 21:(slot + 1) * 21].astype(np.float64)
        if not np.allclose(selected, np.asarray(hand["landmarks_xy"]) * 256, atol=0.001):
            raise ValueError(f"Saved points differ from serialized MediaPipe coordinates: {pair['sample_id']}")
        if not np.allclose(points[(1 - slot) * 21:(2 - slot) * 21], 0, atol=1e-6):
            raise ValueError(f"Unused hand slot is nonzero: {pair['sample_id']}")
        records.append(dict(common, handedness=side, handedness_score=float(hand["handedness_score"]),
                            points=selected))
    return records, exclusions, {"paired_predictions_sha256": file_sha256(pairs_path),
                                 "comparison_summary_sha256": file_sha256(summary_path),
                                 "paired_count": len(pairs), "original_accuracy": summary["metrics"]["Real_paired"]["accuracy"],
                                 "generated_accuracy": summary["metrics"]["Generated"]["accuracy"],
                                 "generated_error_count": summary["transition_counts"]["correct_to_incorrect"],
                                 "planned_target_count": summary["planned_target_count"],
                                 "generation_failed_count": summary["generation_failed_count"]}


# ---------------------------------------------------------------- geometry
def align_pose(points):
    """Place wrist at origin, palm axis up, thumb left, and palm span at 1.

    Landmarks 0, 2, and 17 define the alignment. All 21 landmarks remain in
    the returned feature; dropping the other fingers would discard the sign.
    """
    points = np.asarray(points, dtype=np.float64)
    if points.shape != (21, 2) or not np.isfinite(points).all():
        raise ValueError("Expected 21 finite 2D landmarks.")
    wrist, thumb_mcp, pinky_mcp = points[[0, 2, 17]]
    palm_axis = (thumb_mcp + pinky_mcp) / 2 - wrist
    palm_length = float(np.linalg.norm(palm_axis))
    palm_span = float(np.linalg.norm(thumb_mcp - pinky_mcp))
    if palm_length < 3 or palm_span < 3:
        raise ValueError("Degenerate wrist/thumb/pinky anchors.")
    up = palm_axis / palm_length
    across = np.array((up[1], -up[0]))
    centered = points - wrist
    x = centered @ across
    if x[2] > x[17]:
        x = -x
    y = centered @ up
    aligned = np.stack((x, y), axis=1) / palm_span
    feature = aligned[1:].reshape(-1)
    norm = float(np.linalg.norm(feature))
    if norm < 1e-9:
        raise ValueError("Degenerate aligned pose feature.")
    return aligned, feature / norm, feature


def cosine_matrix(unit_features):
    features = np.asarray(unit_features, dtype=np.float64)
    if features.ndim != 2 or not np.isfinite(features).all():
        raise ValueError("Expected finite feature matrix.")
    return np.clip(1 - features @ features.T, 0, 2)


def finger_distance(first, second):
    """Mean normalized joint displacement for each digit, including its tip."""
    return {name: float(np.linalg.norm(first[list(indices)] - second[list(indices)], axis=1).mean())
            for name, indices in FINGERS.items()}


# ---------------------------------------------------------------- neighbor analysis
def _auc(outcomes, scores):
    return float(roc_auc_score(outcomes, scores)) if len(set(outcomes)) == 2 else None


def analyze(records, *, k=5, exclude_nearby=50):
    """Return per-image held-out-neighbor scores and class summaries.

    Each sample only searches its own target letter and handedness. Images
    within +/-exclude_nearby numeric IDs are withheld for that query. KNN
    neighbors can be correct or incorrect; the separate pose-distance score
    searches correctly classified neighbors only.
    """
    if type(k) is not int or k < 1 or type(exclude_nearby) is not int or exclude_nearby < 0:
        raise ValueError("k must be positive and exclude_nearby nonnegative.")
    grouped = defaultdict(list)
    alignment_exclusions = []
    for record in records:
        try:
            aligned, unit, full = align_pose(record["points"])
        except ValueError as exc:
            alignment_exclusions.append({"sample_id": record["sample_id"], "true_label": record["true_label"],
                                         "predicted_label": record["predicted_label"],
                                         "correct": record["correct"], "handedness": record["handedness"],
                                         "reason": str(exc)})
            continue
        grouped[record["true_label"], record["handedness"]].append(
            dict(record, aligned=aligned, unit=unit, full=full))
    outcomes = []
    for (label, side), group in sorted(grouped.items()):
        group.sort(key=lambda row: row["sample_id"])
        ids = np.array([row["image_number"] for row in group])
        wrong = np.array([not row["correct"] for row in group], dtype=bool)
        aligned = np.stack([row["aligned"] for row in group])
        unit = np.stack([row["unit"] for row in group])
        full = np.stack([row["full"] for row in group])
        cosine = cosine_matrix(unit)
        norms = (full * full).sum(axis=1)
        euclidean = np.sqrt(np.maximum(norms[:, None] + norms[None, :] - 2 * full @ full.T, 0))
        eligible = np.abs(ids[:, None] - ids[None, :]) > exclude_nearby
        for index, row in enumerate(group):
            available = np.flatnonzero(eligible[index])
            good = available[~wrong[available]]
            result = {key: value for key, value in row.items() if key not in ("points", "aligned", "unit", "full")}
            result.update(neighbor_count=int(len(available)), correct_neighbor_count=int(len(good)),
                          score_status="ok" if len(available) >= k and len(good) >= k else "too_few_independent_neighbors")
            if result["score_status"] == "ok":
                nearest_cos = available[np.argsort(cosine[index, available], kind="stable")[:k]]
                nearest_euc = available[np.argsort(euclidean[index, available], kind="stable")[:k]]
                good_cos = good[np.argsort(cosine[index, good], kind="stable")[:k]]
                good_euc = good[np.argsort(euclidean[index, good], kind="stable")[:k]]
                closest = int(good_cos[0])
                result.update(
                    knn_error_fraction_cosine=float(wrong[nearest_cos].mean()),
                    knn_error_fraction_euclidean=float(wrong[nearest_euc].mean()),
                    mean5_correct_cosine=float(cosine[index, good_cos].mean()),
                    mean5_correct_euclidean=float(euclidean[index, good_euc].mean()),
                    nearest_correct_sample_id=group[closest]["sample_id"],
                    nearest_correct_cosine=float(cosine[index, closest]),
                    nearest_correct_euclidean=float(euclidean[index, closest]),
                    **{f"finger_{name}_distance": value for name, value in
                       finger_distance(aligned[index], aligned[closest]).items()},
                )
            outcomes.append(result)
    return outcomes, _summarize(outcomes, records, k, exclude_nearby, alignment_exclusions), alignment_exclusions


def _summarize(outcomes, records, k, exclude_nearby, alignment_exclusions):
    scorable = [r for r in outcomes if r["score_status"] == "ok"]
    per_class = []
    for label in sorted({r["true_label"] for r in records}):
        for side in ("Right", "Left"):
            group = [r for r in outcomes if r["true_label"] == label and r["handedness"] == side]
            if not group:
                continue
            valid = [r for r in group if r["score_status"] == "ok"]
            y = [not r["correct"] for r in valid]
            risk = [r["knn_error_fraction_cosine"] for r in valid]
            dist = [r["mean5_correct_cosine"] for r in valid]
            per_class.append({"letter": label, "handedness": side, "n": len(group),
                "errors": sum(not r["correct"] for r in group), "scored_n": len(valid),
                "scored_errors": sum(y), "error_rate": sum(not r["correct"] for r in group) / len(group),
                "knn_cosine_auc": _auc(y, risk) if valid else None,
                "knn_euclidean_auc": _auc(y, [r["knn_error_fraction_euclidean"] for r in valid]) if valid else None,
                "distance_cosine_auc": _auc(y, dist) if valid else None,
                "knn_average_precision": float(average_precision_score(y, risk)) if len(set(y)) == 2 else None,
                "knn_balanced_accuracy": float(balanced_accuracy_score(y, [v >= 0.5 for v in risk]))
                    if len(set(y)) == 2 else None,
            })
    transitions = []
    for target, predicted in MAJOR_TRANSITIONS:
        all_errors = [r for r in outcomes if r["true_label"] == target and
                      r["predicted_label"] == predicted and not r["correct"]]
        errors = [r for r in all_errors if r["score_status"] == "ok"]
        controls = [r for r in scorable if r["true_label"] == target and r["correct"]]
        control_by_side = defaultdict(list)
        for row in controls:
            control_by_side[row["handedness"]].append(row["mean5_correct_cosine"])
        above_p90 = []
        for row in errors:
            values = control_by_side[row["handedness"]]
            if values:
                above_p90.append(row["mean5_correct_cosine"] > float(np.percentile(values, 90)))
        transitions.append({"transition": f"{target}->{predicted}", "n": len(all_errors),
            "scored_n": len(errors), "error_distance_median": median(r["mean5_correct_cosine"] for r in errors) if errors else None,
            "correct_control_distance_median": median(r["mean5_correct_cosine"] for r in controls) if controls else None,
            "error_knn_risk_median": median(r["knn_error_fraction_cosine"] for r in errors) if errors else None,
            "correct_control_knn_risk_median": median(r["knn_error_fraction_cosine"] for r in controls) if controls else None,
            "above_correct_side_p90_count": sum(above_p90), "compared_to_p90_count": len(above_p90),
            "finger_median": {finger: median(r[f"finger_{finger}_distance"] for r in errors) if errors else None
                              for finger in ("thumb", "index", "middle", "ring", "pinky")},
        })
    right = [r for r in per_class if r["handedness"] == "Right" and r["knn_cosine_auc"] is not None]
    right_min5 = [r for r in right if r["scored_errors"] >= 5]
    return {"method": {"k": k, "exclude_nearby_number": exclude_nearby,
                "distance": "cosine on all 21 wrist/thumb/pinky-aligned 2D points; Euclidean sensitivity",
                "neighbor_pool": "same dataset label and same MediaPipe handedness; exclude +/- numeric image IDs",
                "outcome": "frozen classifier incorrect on raw generated image"},
            "counts": {"single_hand_input": len(records), "alignment_excluded": len(alignment_exclusions),
                       "aligned": len(outcomes),
                       "single_hand_right": sum(r["handedness"] == "Right" for r in records),
                       "single_hand_left": sum(r["handedness"] == "Left" for r in records),
                       "single_hand_errors": sum(not r["correct"] for r in records),
                       "scored": len(scorable), "unscored": len(outcomes) - len(scorable)},
            "right_hand_macro_knn_auc": float(np.mean([r["knn_cosine_auc"] for r in right])) if right else None,
            "right_hand_macro_distance_auc": float(np.mean([r["distance_cosine_auc"] for r in right])) if right else None,
            "right_hand_auc_letter_count": len(right),
            "right_hand_min5_error_letter_count": len(right_min5),
            "right_hand_min5_error_macro_knn_auc": float(np.mean([r["knn_cosine_auc"] for r in right_min5])) if right_min5 else None,
            "right_hand_min5_error_macro_distance_auc": float(np.mean([r["distance_cosine_auc"] for r in right_min5])) if right_min5 else None,
            "per_class": per_class, "major_transitions": transitions,
            "limitations": ["KNN association does not identify a causal pipeline component.",
                "Target letters are inherited from original images; generated images were not independently relabeled.",
                "Numeric image proximity is a proxy for near duplicates, not an independently known capture-session ID.",
                "MediaPipe handedness confidence is not landmark localization accuracy."]}
