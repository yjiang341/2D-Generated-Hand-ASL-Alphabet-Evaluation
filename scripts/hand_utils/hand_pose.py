"""MediaPipe IMAGE detection, full-image 200->256 geometry, and saved pose assets (no crops/masks)."""
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np

from scripts.data.io_utils import file_sha256, image_sample_id, read_image_bgr, save_image
from scripts.foundhand_generator.foundhand_adapter import to_foundhand_heatmaps, to_foundhand_keypoints


# ---------------------------------------------------------------- MediaPipe
def create_image_hand_landmarker(model_path, num_hands=2, *, min_hand_detection_confidence=None,
                                 min_hand_presence_confidence=None):
    """IMAGE-mode landmarker; confidence thresholds default to MediaPipe's own (0.5)."""
    import mediapipe as mp
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    thresholds = {name: value for name, value in (
        ("min_hand_detection_confidence", min_hand_detection_confidence),
        ("min_hand_presence_confidence", min_hand_presence_confidence)) if value is not None}
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE, num_hands=num_hands, **thresholds)
    return mp.tasks.vision.HandLandmarker.create_from_options(options)


def detect_hands_image(landmarker, image_bgr):
    import mediapipe as mp
    rgb = cv.cvtColor(image_bgr, cv.COLOR_BGR2RGB)
    return landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))


def serialize_detected_hands(result):
    """Preserve XY, XYZ, world coordinates, and raw MediaPipe identities."""
    output = []
    worlds = getattr(result, "hand_world_landmarks", [])
    for index, landmarks in enumerate(result.hand_landmarks):
        categories = result.handedness[index]
        category = categories[0] if categories else None
        output.append({
            "detection_index": index,
            "handedness": category.category_name if category else "Unknown",
            "handedness_score": float(category.score) if category else None,
            "landmarks_xy": [[float(p.x), float(p.y)] for p in landmarks],
            "landmarks_xyz": [[float(p.x), float(p.y), float(p.z)] for p in landmarks],
            "world_landmarks_xyz": [[float(p.x), float(p.y), float(p.z)] for p in worlds[index]] if index < len(worlds) else None,
        })
    return output


# ---------------------------------------------------------------- geometry
@dataclass(frozen=True)
class ImageHandOptions:
    min_handedness_score: float = 0.70
    edge_gap: float = 0.0
    source_size: tuple[int, int] = (200, 200)

    def __post_init__(self):
        if not 0 <= self.min_handedness_score <= 1 or not 0 <= self.edge_gap < 0.5:
            raise ValueError("Invalid image detection thresholds.")
        if len(self.source_size) != 2 or any(isinstance(n, bool) or not isinstance(n, int) or n < 1 for n in self.source_size):
            raise ValueError("source_size must contain two positive integers.")
        if self.source_size[0] != self.source_size[1]:
            raise ValueError("The full-image pipeline requires square source images.")


def prepare_hand_geometry(image_bgr, hands, options=None, image_size=(256, 256)):
    options = options or ImageHandOptions()
    if image_bgr.dtype != np.uint8 or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError("Expected uint8 BGR source pixels.")
    height, width = image_bgr.shape[:2]
    if (width, height) != tuple(options.source_size):
        raise ValueError(f"Expected full source size {options.source_size}, got {(width, height)}; no automatic cropping/padding.")
    if tuple(image_size) != (256, 256):
        raise ValueError("This FoundHand checkpoint requires a 256x256 model image.")
    if not 1 <= len(hands) <= 2:
        raise ValueError("Expected one or two detected hands.")
    labels = [hand.get("handedness") for hand in hands]
    if any(label not in ("Left", "Right") for label in labels) or len(set(labels)) != len(labels):
        raise ValueError("Invalid or duplicate handedness labels.")
    for hand in hands:
        points = np.asarray(hand.get("landmarks_xy"), dtype=np.float32)
        score = hand.get("handedness_score")
        if points.shape != (21, 2) or not np.isfinite(points).all():
            raise ValueError("Expected 21 finite normalized XY landmarks per hand.")
        if np.any(points < options.edge_gap) or np.any(points > 1 - options.edge_gap):
            raise ValueError("Hand landmarks leave the configured image boundary.")
        if score is None or not np.isfinite(score) or score < options.min_handedness_score:
            raise ValueError("Low handedness confidence.")
    resized = cv.resize(image_bgr, tuple(image_size), interpolation=cv.INTER_LINEAR)
    points = to_foundhand_keypoints(hands, tuple(image_size))
    geometry = {"mode": "full_image", "source_size": [width, height],
                "model_size": list(image_size), "scale_xy": [256 / width, 256 / height],
                "offset_xy": [0, 0], "padding_ltrb": [0, 0, 0, 0],
                "interpolation": "opencv_linear"}
    return resized, hands, points, geometry


def draw_keypoints(image_bgr, points):
    """Draw FoundHand's two hand slots (right=orange, left=green) onto a BGR image."""
    preview = image_bgr.copy()
    for color, hand in (((0, 165, 255), points[:21]), ((0, 255, 0), points[21:])):
        for x, y in hand:
            if x != 0 or y != 0:
                cv.circle(preview, (round(float(x)), round(float(y))), 2, color, -1)
    return preview


def prepare_hand_image(path, landmarker, output_dir, options=None, image_size=(256, 256)):
    """Detect one source photo and save truth, keypoints, heatmaps and a keypoint preview."""
    source = read_image_bgr(path)
    hands = serialize_detected_hands(detect_hands_image(landmarker, source))
    truth, _, points, geometry = prepare_hand_geometry(source, hands, options, image_size)
    sample_id = image_sample_id(path)
    folder = Path(output_dir) / sample_id
    folder.mkdir(parents=True, exist_ok=False)
    paths = {"ground_truth_image": folder / "truth.png", "original_image": folder / "original.png",
             "target_keypoints_42x2": folder / "keypoints_42x2.npy",
             "target_heatmaps_42x32x32": folder / "heatmaps_42x32x32.npy",
             "keypoints_preview": folder / "original_with_keypoints.png"}
    save_image(paths["ground_truth_image"], truth)
    save_image(paths["original_image"], source)
    save_image(paths["keypoints_preview"], draw_keypoints(truth, points))
    np.save(paths["target_keypoints_42x2"], points)
    np.save(paths["target_heatmaps_42x32x32"], to_foundhand_heatmaps(points, tuple(image_size)))
    return {"sample_id": sample_id, "source_image": str(Path(path).resolve()),
            "source_sha256": file_sha256(path),
            "filename": Path(path).name, "hand_count": len(hands), "hands": hands,
            "geometry": geometry, "source_shape": list(source.shape), "status": "pending",
            **{name: str(value.resolve()) for name, value in paths.items()}}
