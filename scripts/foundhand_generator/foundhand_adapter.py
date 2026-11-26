"""Convert MediaPipe hand results into FoundHand's 42-point layout."""

import warnings

import numpy as np


def _preferred_slot(hand: dict) -> int:
    """Match the handedness convention used by FoundHand's Image2Image demo."""
    label = hand.get("handedness")
    if label == "Left":
        return 21
    if label == "Right":
        return 0
    raise ValueError(f"Unknown MediaPipe handedness label: {label!r}")


def _choose_slots(hands: list[dict]) -> list[int]:
    if len(hands) == 1:
        return [_preferred_slot(hands[0])]
    if len(hands) != 2:
        raise ValueError(f"Expected one or two hands, got {len(hands)}.")

    preferred = [_preferred_slot(hand) for hand in hands]
    if preferred[0] != preferred[1]:
        return preferred

    # Keep the more confident label; put the other hand in the free slot.
    scores = [float(hand.get("handedness_score", 0.0)) for hand in hands]
    keep = 0 if scores[0] >= scores[1] else 1
    slots = [0, 0]
    slots[keep] = preferred[keep]
    slots[1 - keep] = 21 if preferred[keep] == 0 else 0
    warnings.warn(
        "MediaPipe assigned the same handedness to both hands. "
        "The higher-confidence hand kept its label; inspect the keypoint preview.",
        RuntimeWarning,
        stacklevel=2,
    )
    return slots


def to_foundhand_keypoints(
    hands: list[dict], image_size: tuple[int, int] = (256, 256)
) -> np.ndarray:
    """Return 42 pixel (x, y) points with zeroes in a missing hand's slot."""
    width, height = image_size
    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive.")
    if not hands:
        raise ValueError("At least one detected hand is required.")

    output = np.zeros((42, 2), dtype=np.float32)
    scale = np.array([width, height], dtype=np.float32)
    for hand, start in zip(hands, _choose_slots(hands)):
        points = np.asarray(hand["landmarks_xy"], dtype=np.float32)
        if points.shape != (21, 2) or not np.isfinite(points).all():
            raise ValueError("Each hand must have 21 finite normalized (x, y) points.")
        if np.any(points < 0) or np.any(points > 1):
            raise ValueError("Hand points must lie within the fixed crop.")
        output[start:start + 21] = points * scale
    return output


# The three helpers below are copied verbatim from FoundHand's utils/utils.py.
def keypoint_heatmap(pts, size, var=1.0):
    H, W = size
    x = np.linspace(0, W - 1, W)
    y = np.linspace(0, H - 1, H)
    xv, yv = np.meshgrid(x, y)
    grid = np.stack((xv, yv), axis=-1)
    modes_exp = np.expand_dims(np.expand_dims(pts, axis=1), axis=1)
    diff = grid - modes_exp
    normal = np.exp(-np.sum(diff**2, axis=-1) / (2 * var)) / (2.0 * np.pi * var)
    return normal


def check_keypoints_validity(keypoints, image_size):
    H, W = image_size
    valid_x = (keypoints[:, 0] > 0) & (keypoints[:, 0] < W)
    valid_y = (keypoints[:, 1] > 0) & (keypoints[:, 1] < H)
    return (valid_x & valid_y).astype(int)


def scale_keypoint(keypoint, original_size, target_size):
    """Scale a keypoint based on the resizing of the image."""
    keypoint_copy = keypoint.copy()
    keypoint_copy[:, 0] *= target_size[0] / original_size[0]
    keypoint_copy[:, 1] *= target_size[1] / original_size[1]
    return keypoint_copy


def to_foundhand_heatmaps(keypoints, image_size=(256, 256), latent_size=(32, 32)):
    """Use the original FoundHand Gaussian heatmap implementation."""
    points = np.asarray(keypoints, dtype=np.float32)
    if points.shape != (42, 2) or not np.isfinite(points).all():
        raise ValueError("Expected finite 42x2 pixel keypoints.")
    valid = check_keypoints_validity(points, image_size)
    scaled = scale_keypoint(points, image_size, latent_size)
    return np.asarray(keypoint_heatmap(scaled, latent_size, var=1.0) * valid[:, None, None], dtype=np.float32)
