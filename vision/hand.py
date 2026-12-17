"""Hand keypoints (RTMPose-Hand via rtmlib, 21 points per hand), moved onto the straightened
neck, and a hand mask drawn from them.

From the teammate's vision_module (source/finger_detection.py); here it runs on the CPU.
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
from rtmlib import Hand

HAND_KEYPOINT_COUNT = 21
MIN_HAND_SCORE = 0.35

PALM_INDICES = (0, 1, 5, 9, 13, 17)
FINGER_CHAINS = (
    (1, 2, 3, 4),
    (5, 6, 7, 8),
    (9, 10, 11, 12),
    (13, 14, 15, 16),
    (17, 18, 19, 20),
)


class HandLandmarker:
    """Thin wrapper around the RTMPose hand estimator."""

    def __init__(self, device: str = "cpu", backend: str = "onnxruntime") -> None:
        self._hand = Hand(
            to_openpose=False,
            backend=backend,
            device=device,
        )

    def close(self) -> None:
        return None

    def detect(self, image: np.ndarray) -> List[np.ndarray]:
        keypoints, scores = self._hand(image)
        hands: List[np.ndarray] = []

        if keypoints is None or len(keypoints) == 0:
            return hands

        for kpts, scs in zip(keypoints, scores):
            if float(np.mean(scs)) < MIN_HAND_SCORE:
                continue
            hands.append(np.asarray(kpts, dtype=np.float32).reshape(HAND_KEYPOINT_COUNT, 2))

        return hands


def create_landmarker() -> HandLandmarker:
    """Create an RTMPose hand estimator. Caller owns lifetime via close()."""
    return HandLandmarker(device="cpu", backend="onnxruntime")


def extract_landmarks(
    image: np.ndarray,
    landmarker: HandLandmarker,
    roi: Optional[Tuple[int, int, int, int]] = None,
) -> List[np.ndarray]:
    """Detect hands in an image or padded ROI and return (21, 2) coordinates."""
    h, w = image.shape[:2]
    x0, y0 = 0, 0
    sub_img = image

    if roi is not None:
        x1, y1, x2, y2 = roi
        x0 = max(0, min(int(x1), w - 1))
        y0 = max(0, min(int(y1), h - 1))
        x_end = max(x0 + 1, min(int(x2), w))
        y_end = max(y0 + 1, min(int(y2), h))
        sub_img = image[y0:y_end, x0:x_end]

    sh, sw = sub_img.shape[:2]
    if sh < 4 or sw < 4:
        return []

    hands = landmarker.detect(sub_img)
    for pts in hands:
        pts[:, 0] += x0
        pts[:, 1] += y0

    return hands


def warp_landmarks(
    hands: Sequence[np.ndarray],
    homography: np.ndarray,
) -> List[np.ndarray]:
    """Transform hand landmarks from original image coordinates into warped fretboard coordinates."""
    warped: List[np.ndarray] = []
    for hand in hands:
        pts = cv2.perspectiveTransform(
            np.asarray(hand, dtype=np.float32).reshape(-1, 1, 2),
            homography,
        ).reshape(-1, 2)
        warped.append(pts.astype(np.float32))
    return warped


def synthesize_hand_mask(
    hands: Sequence[np.ndarray],
    shape: Tuple[int, int],
    finger_diam_px: float = 8.0,
) -> np.ndarray:
    """Rasterize warped hand landmarks into a binary hand mask."""
    h, w = shape
    mask = np.zeros((h, w), dtype=np.uint8)
    thickness = max(8, int(round(finger_diam_px * 2.5)))
    radius = max(1, thickness // 2)

    for pts in hands:
        pts = np.asarray(pts, dtype=np.float32)
        if pts.shape[0] < HAND_KEYPOINT_COUNT:
            continue

        palm = pts[list(PALM_INDICES)].astype(np.int32)
        hull = cv2.convexHull(palm.reshape(-1, 1, 2))
        cv2.fillConvexPoly(mask, hull, 255)

        for chain in FINGER_CHAINS:
            for a, b in zip(chain[:-1], chain[1:]):
                p1 = tuple(np.round(pts[a]).astype(int))
                p2 = tuple(np.round(pts[b]).astype(int))
                cv2.line(mask, p1, p2, 255, thickness, cv2.LINE_AA)
                cv2.circle(mask, p1, radius, 255, -1, cv2.LINE_AA)
                cv2.circle(mask, p2, radius, 255, -1, cv2.LINE_AA)

    return mask
