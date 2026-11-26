"""One MobileSAM load and one reference image encoding, never target segmentation."""
from dataclasses import asdict, dataclass
import gc
from pathlib import Path
import cv2 as cv
import numpy as np
from scripts.data.io_utils import read_image_bgr, save_image, write_json


def pose_region_mask(keypoints: np.ndarray, size: tuple[int, int] = (256, 256), padding: int = 9) -> np.ndarray:
    """Return the union of two padded hand landmark hulls as a boolean mask."""
    width, height = size
    points = np.asarray(keypoints, dtype=np.float32)
    if points.shape != (42, 2):
        raise ValueError("Expected 42 pixel (x, y) points.")
    if padding < 0:
        raise ValueError("Padding must be nonnegative.")
    mask = np.zeros((height, width), dtype=np.uint8)
    for hand in (points[:21], points[21:]):
        if np.all(hand == 0):
            continue
        hull = cv.convexHull(np.rint(hand).astype(np.int32))
        cv.fillConvexPoly(mask, hull, 1)
    if not mask.any():
        raise ValueError("No hand keypoints are present.")
    if padding:
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * padding + 1, 2 * padding + 1))
        mask = cv.dilate(mask, kernel)
    return mask.astype(bool)


def on_white(image_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Keep masked pixels and replace every other pixel with white."""
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3 or image_rgb.dtype != np.uint8:
        raise ValueError("Expected a uint8 RGB image.")
    if mask.shape != image_rgb.shape[:2]:
        raise ValueError("Mask and image dimensions do not match.")
    result = np.full_like(image_rgb, 255)
    result[np.asarray(mask, dtype=bool)] = image_rgb[np.asarray(mask, dtype=bool)]
    return result


@dataclass(frozen=True)
class ReferenceMaskOptions:
    box_padding: float = 0.15
    pose_padding: int = 9
    min_area_ratio: float = 0.02
    max_area_ratio: float = 0.95
    min_landmark_coverage: float = 0.65

    def __post_init__(self):
        if not 0 <= self.box_padding <= 2:
            raise ValueError("Invalid reference box padding.")
        if isinstance(self.pose_padding, bool) or not isinstance(self.pose_padding, int) or self.pose_padding < 0:
            raise ValueError("Reference pose padding must be a nonnegative integer.")
        if not 0 <= self.min_area_ratio < self.max_area_ratio <= 1:
            raise ValueError("Invalid reference mask area thresholds.")
        if not 0 <= self.min_landmark_coverage <= 1:
            raise ValueError("Invalid reference landmark coverage threshold.")


def segment_reference(predictor, image_rgb, keypoints, options=None):
    """Prompt each present hand on one cached reference embedding; reject bad masks."""
    options = options or ReferenceMaskOptions()
    if image_rgb.dtype != np.uint8 or image_rgb.shape != (256, 256, 3):
        raise ValueError("Expected the full 256x256 uint8 RGB reference.")
    points = np.asarray(keypoints, dtype=np.float32)
    if points.shape != (42, 2) or not np.isfinite(points).all():
        raise ValueError("Expected finite 42x2 reference keypoints.")
    diagnostics = {"status": "failed", "options": asdict(options), "hands": [],
                   "segmented_role": "reference_only", "image_encode_count": 0}
    combined = np.zeros((256, 256), dtype=bool)
    predictor.set_image(image_rgb)
    diagnostics["image_encode_count"] = 1
    for start, label in ((0, "Right"), (21, "Left")):
        hand = points[start:start + 21]
        if not np.any(hand):
            continue
        entry = {"handedness": label, "candidates": []}
        diagnostics["hands"].append(entry)
        if np.any(hand < 0) or np.any(hand >= [256, 256]):
            entry["reason"] = "keypoints_outside_image"
            return None, diagnostics
        low, high = hand.min(axis=0), hand.max(axis=0)
        extent = np.maximum(high - low, 4)
        box = np.r_[np.maximum(low - extent * options.box_padding, 0),
                    np.minimum(high + extent * options.box_padding, 255)].astype(np.float32)
        entry["box_xyxy"] = box.tolist()
        one_hand = np.zeros_like(points)
        one_hand[start:start + 21] = hand
        region = pose_region_mask(one_hand, padding=options.pose_padding)
        xy = np.clip(np.rint(hand).astype(int), 0, 255)
        palm = hand[[0, 5, 9, 13, 17]].mean(axis=0, keepdims=True)
        best = None
        for attempt, prompts in enumerate((palm, hand[[0, 5, 9, 13, 17, 4, 8, 12, 16, 20]])):
            try:
                masks, scores, _ = predictor.predict(point_coords=prompts.astype(np.float32),
                    point_labels=np.ones(len(prompts), dtype=np.int32), box=box, multimask_output=True)
            except Exception as exc:
                entry["candidates"].append({"attempt": attempt, "error": str(exc)})
                continue
            for index, (candidate, score) in enumerate(zip(masks, scores)):
                candidate = np.asarray(candidate)
                if candidate.shape != combined.shape or not np.isfinite(candidate).all():
                    entry["candidates"].append({"attempt": attempt, "index": index, "reason": "invalid_mask"})
                    continue
                mask = candidate.astype(bool) & region
                original_area = float(candidate.astype(bool).mean())
                area = float(mask.mean())
                near = cv.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8))
                coverage = float(near[xy[:, 1], xy[:, 0]].mean())
                valid = bool(np.isfinite(score) and options.min_area_ratio <= original_area <= options.max_area_ratio
                             and options.min_area_ratio <= area <= options.max_area_ratio
                             and coverage >= options.min_landmark_coverage)
                entry["candidates"].append({"attempt": attempt, "index": index, "score": float(score),
                    "area_ratio": area, "original_area_ratio": original_area, "landmark_coverage": coverage, "valid": valid})
                if valid and (best is None or coverage + float(score) > best[0]):
                    best = coverage + float(score), mask, attempt, index
            if best is not None:
                break
        if best is None:
            entry["reason"] = "no_valid_reference_mask"
            return None, diagnostics
        combined |= best[1]
        entry.update(status="success", selected_attempt=best[2], selected_index=best[3])
    if not combined.any():
        diagnostics["reason"] = "no_reference_hand"
        return None, diagnostics
    diagnostics.update(status="success", mask_area_ratio=float(combined.mean()))
    return combined, diagnostics


class MobileSAMReferenceSegmenter:
    """Own one predictor; clear all GPU references before diffusion model loading."""
    def __init__(self, checkpoint, device):
        import torch
        from mobile_sam import SamPredictor, sam_model_registry
        checkpoint = Path(checkpoint)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"MobileSAM reference weight missing: {checkpoint}")
        self.device = torch.device(device)
        self.model = sam_model_registry["vit_t"](checkpoint=str(checkpoint)).to(self.device).eval()
        self.model.requires_grad_(False)
        self.predictor = SamPredictor(self.model)

    def segment(self, image_rgb, keypoints, options):
        import torch
        with torch.inference_mode():
            return segment_reference(self.predictor, image_rgb, keypoints, options)

    def close(self):
        import torch
        self.predictor = None
        self.model = None
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()


def prepare_white_reference(reference, checkpoint, device, options=None, *, segmenter=None):
    """Save separate conditioning assets; never write to original/truth assets."""
    truth_path = Path(reference["ground_truth_image"])
    rgb = cv.cvtColor(read_image_bgr(truth_path), cv.COLOR_BGR2RGB)
    points = np.load(reference["target_keypoints_42x2"])
    folder = truth_path.parent
    owns_segmenter = segmenter is None
    if owns_segmenter:
        segmenter = MobileSAMReferenceSegmenter(checkpoint, device)
    try:
        mask, diagnostics = segmenter.segment(rgb, points, options or ReferenceMaskOptions())
        diagnostics.update(model_load_count=int(owns_segmenter), shared_model=not owns_segmenter,
                           generated_images_segmented=0, truth_images_segmented=0)
        diagnostic_path = folder / "reference_segmentation.json"
        write_json(diagnostic_path, diagnostics)
        if mask is None:
            raise RuntimeError(f"Fixed reference segmentation failed; inspect {diagnostic_path}. Reference was not replaced.")
        white = on_white(rgb, mask)
        condition_path = folder / "reference_condition_white.png"
        mask_path = folder / "reference_mask.png"
        save_image(condition_path, cv.cvtColor(white, cv.COLOR_RGB2BGR))
        save_image(mask_path, mask.astype(np.uint8) * 255)
        reference.update(conditioning_image=str(condition_path.resolve()), conditioning_mask=str(mask_path.resolve()),
                         segmentation_diagnostics=str(diagnostic_path.resolve()), reference_background="white")
        return diagnostics
    finally:
        if owns_segmenter:
            segmenter.close()
