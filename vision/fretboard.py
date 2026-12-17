"""Find the guitar neck and the nut (YOLO segmentation, models/fretboard_segmentation.pt) and
straighten the neck into a flat rectangle: nut on the right, body on the left.

From the teammate's vision_module (source/fretboard_segmentation.py), unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

NUT_CLASS = "nut"
NECK_CLASS = "neck"
NUT_CONF = 0.25


@dataclass
class RectificationResult:
    warped_fretboard: np.ndarray
    corners: np.ndarray
    homography: np.ndarray
    inv_homography: np.ndarray


def mask_points(mask: np.ndarray) -> np.ndarray:
    """Return (x, y) coordinates for all nonzero pixels in a mask."""
    ys, xs = np.nonzero(mask)
    return np.column_stack((xs, ys)).astype(np.float64)


def neck_frame(neck: np.ndarray, nut: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Build a local coordinate frame with u pointing toward the nut."""
    if len(neck) < 4 or not len(nut):
        return None

    origin = neck.mean(axis=0)
    centered = neck - origin
    _, vectors = np.linalg.eigh(centered.T @ centered)
    along = vectors[:, -1]

    if np.dot(nut.mean(axis=0) - origin, along) < 0:
        along = -along

    across = np.array([-along[1], along[0]])
    return origin, np.column_stack((along, across))


def select_neck(
    candidates: np.ndarray,
    masks: np.ndarray,
    nut_mask: np.ndarray,
) -> Optional[int]:
    """Select the neck mask whose nut-facing end is closest to the nut."""
    nut = mask_points(nut_mask)
    ranked = []

    for i in candidates:
        neck = mask_points(masks[i])
        if not len(neck):
            continue
        if not len(nut):
            ranked.append((0.0, -len(neck), int(i)))
            continue

        frame = neck_frame(neck, nut)
        if frame is None:
            continue

        origin, axes = frame
        n = (neck - origin) @ axes
        t = (nut - origin) @ axes

        end_u = np.quantile(n[:, 0], 0.98)
        tip = n[n[:, 0] >= end_u - max(3.0, 0.05 * np.ptp(n[:, 0]))]
        nut_enter, nut_exit = np.quantile(t[:, 0], [0.05, 0.95])
        tip_lo, tip_hi = np.quantile(tip[:, 1], [0.05, 0.95])
        nut_lo, nut_hi = np.quantile(t[:, 1], [0.05, 0.95])

        along_gap = max(nut_enter - end_u, end_u - nut_exit, 0.0)
        across_gap = max(nut_lo - tip_hi, tip_lo - nut_hi, 0.0)
        ranked.append((np.hypot(along_gap, across_gap), -len(neck), int(i)))

    return min(ranked)[2] if ranked else None


def edge_profile(points: np.ndarray, axis: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bin on one axis and return the low/high boundary samples on the other axis."""
    bins = np.rint(points[:, axis]).astype(int)
    offset = bins.min()
    index = bins - offset
    values = points[:, 1 - axis]

    low = np.full(index.max() + 1, np.inf)
    high = np.full_like(low, -np.inf)
    np.minimum.at(low, index, values)
    np.maximum.at(high, index, values)

    used = np.flatnonzero(np.isfinite(low))
    trim = len(used) // 10
    if trim:
        used = used[trim:-trim]

    return used + offset, low[used], high[used]


def fit_line(x: np.ndarray, y: np.ndarray) -> Optional[Tuple[float, float, float]]:
    """Fit y = m*x + b and return (m, b, median residual)."""
    if len(x) < 3 or np.ptp(x) < 2:
        return None

    samples = np.column_stack((x, y)).astype(np.float32)
    vx, vy, x0, y0 = map(float, cv2.fitLine(samples, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel())
    if abs(vx) < 1e-6:
        return None

    m = vy / vx
    b = y0 - m * x0
    return m, b, float(np.median(np.abs(y - (m * x + b))))


def end_cut(points: np.ndarray, outer: bool, padding: float) -> Tuple[float, float]:
    """Fit u = a*v + b to an end edge, or cut perpendicular to the neck."""
    vs, near, far = edge_profile(points, axis=1)
    line = fit_line(vs, far if outer else near)
    if line is not None and abs(line[0]) <= 1.0 and line[2] <= 3.0:
        a, b = line[:2]
    else:
        a, b = 0.0, 0.0

    residual = points[:, 0] - a * points[:, 1]
    if outer:
        b = max(b, float(residual.max())) + padding
    else:
        b = float(np.quantile(residual, 0.02))

    return a, b


def main_component(mask: np.ndarray) -> np.ndarray:
    """Remove small connected components while retaining substantial fretboard pieces."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    if count <= 1:
        return mask

    areas = stats[1:, cv2.CC_STAT_AREA]
    min_area = max(8, int(np.ceil(0.003 * areas.max())))
    keep = np.flatnonzero(areas >= min_area) + 1
    if not keep.size:
        keep = np.array([1 + int(np.argmax(areas))])

    return np.isin(labels, keep)


def straighten_frets(
    original: np.ndarray,
    transform: np.ndarray,
    width: int,
    height: int,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Return the final crop and its four corners in the original image."""
    width, height = int(width), int(height)

    def project(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
        points = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(points, matrix).reshape(-1, 2)

    initial_bounds = np.array(
        [
            (0, 0),
            (width - 1, 0),
            (width - 1, height - 1),
            (0, height - 1),
        ],
        dtype=np.float64,
    )

    preview = cv2.warpPerspective(original, transform, (width, height))
    gray = cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 45, 120)

    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=max(12, round(0.20 * height)),
        minLineLength=max(12, round(0.35 * height)),
        maxLineGap=max(3, round(0.08 * height)),
    )

    cx, cy = (width - 1) / 2, (height - 1) / 2
    candidates = []
    if lines is not None:
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            dy = float(y2 - y1)
            if abs(dy) < max(10, 0.30 * height):
                continue
            p = float(x2 - x1) / dy
            if abs(p) > 0.65:
                continue
            q = (x1 - cx) - p * (y1 - cy)
            if 0.03 * width < q + cx < 0.92 * width:
                candidates.append((float(q), p, abs(dy)))

    frets = []
    merge_px = max(4.0, 0.008 * width)
    for q, p, _length in sorted(candidates, key=lambda row: -row[2]):
        if all(abs(q - other[0]) > merge_px for other in frets):
            frets.append((q, p))
    frets.sort()

    correction = np.eye(3, dtype=np.float64)

    if len(frets) >= 7:
        q, p = np.asarray(frets).T
        if np.ptp(q) >= 0.45 * width:
            q_fit, p_fit = q[::2], p[::2]
            q_check, p_check = q[1::2], p[1::2]

            slopes = [
                (p_fit[j] - p_fit[i]) / (q_fit[j] - q_fit[i])
                for i in range(len(q_fit))
                for j in range(i + 1, len(q_fit))
                if q_fit[j] - q_fit[i] >= 0.12 * width
            ]
            if slopes:
                c = float(np.median(slopes))
                a = float(np.median(p_fit - c * q_fit))

                before = np.degrees(np.arctan(np.abs(p_check)))
                after = np.degrees(np.arctan(np.abs(p_check - a - c * q_check)))
                before_med = float(np.median(before))
                after_med = float(np.median(after))

                if (
                    abs(c) * height / 2 < 0.25
                    and before_med - after_med >= 1.0
                    and after_med <= 0.75 * before_med
                    and np.count_nonzero(after < before) > len(after) / 2
                ):
                    to_center = np.array(
                        [[1, 0, -cx], [0, 1, -cy], [0, 0, 1]],
                        dtype=np.float64,
                    )
                    rectify = np.array(
                        [[1, -a, 0], [0, 1, 0], [0, c, 1]],
                        dtype=np.float64,
                    )
                    correction = np.linalg.inv(to_center) @ rectify @ to_center

    for candidate in (correction, np.eye(3, dtype=np.float64)):
        combined = candidate @ transform
        outline = project(initial_bounds, candidate)

        lo = outline.min(axis=0)
        hi = outline.max(axis=0)
        if not np.all(np.isfinite([lo, hi])):
            continue

        lo, hi = np.floor(lo), np.ceil(hi)
        out_w, out_h = map(int, hi - lo + 1)
        if not (2 <= out_w <= 2 * width and 2 <= out_h <= 2 * height):
            continue

        shift = np.array(
            [[1, 0, -lo[0]], [0, 1, -lo[1]], [0, 0, 1]],
            dtype=np.float64,
        )
        final = shift @ combined
        corners = np.array(
            [
                (0, 0),
                (out_w - 1, 0),
                (out_w - 1, out_h - 1),
                (0, out_h - 1),
            ],
            dtype=np.float64,
        )
        quad = project(corners, np.linalg.inv(final)).astype(np.float32)
        crop = cv2.warpPerspective(original, final, (out_w, out_h))
        return crop, quad

    return None, None


def crop_fretboard(
    image: np.ndarray,
    neck_mask: np.ndarray,
    nut_mask: np.ndarray,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Return a clean, unpadded perspective crop and its source quadrilateral."""
    neck_xy = mask_points(main_component(neck_mask))
    nut_xy = mask_points(nut_mask)
    frame = neck_frame(neck_xy, nut_xy)
    if frame is None or len(nut_xy) < 4:
        return None, None

    origin, axes = frame
    neck = (neck_xy - origin) @ axes
    nut = (nut_xy - origin) @ axes

    neck_profile = edge_profile(neck, axis=0)
    nut_profile = edge_profile(nut, axis=0)
    neck_width = float(np.median(neck_profile[2] - neck_profile[1] + 1))
    nut_width = float(np.median(nut_profile[2] - nut_profile[1] + 1))

    body_cut = end_cut(neck, outer=False, padding=0)

    vs_nut, near_nut, _ = edge_profile(nut, axis=1)
    nut_line = fit_line(vs_nut, near_nut)
    if nut_line is not None and abs(nut_line[0]) <= 1.0 and nut_line[2] <= 3.0:
        a_nut, b_nut = nut_line[:2]
    else:
        a_nut, b_nut = 0.0, 0.0
    res_nut = nut[:, 0] - a_nut * nut[:, 1]
    nut_cut = (a_nut, float(np.min(res_nut)) - 4.0)

    def intersect(edge: Tuple[float, float], cut: Tuple[float, float]):
        m, c = edge
        a, b = cut
        if abs(1 - a * m) < 0.15:
            return None
        u = (a * c + b) / (1 - a * m)
        return u, m * u + c

    references = [("neck", neck_profile, neck_width)]
    if nut_width > neck_width:
        references.insert(0, ("nut", nut_profile, nut_width))

    for _name, (us, upper, lower), thickness in references:
        span = float(np.ptp(us))
        top = fit_line(us, upper)
        bottom = fit_line(us, lower)

        if (
            span < 12
            or top is None
            or bottom is None
            or max(top[2], bottom[2]) > max(3.0, 0.15 * thickness)
        ):
            continue

        mt, ct = top[:2]
        mb, cb = bottom[:2]

        corners = [
            intersect((mt, ct), body_cut),
            intersect((mt, ct), nut_cut),
            intersect((mb, cb), nut_cut),
            intersect((mb, cb), body_cut),
        ]
        if any(p is None for p in corners):
            continue

        uv = np.asarray(corners, dtype=np.float64)
        extension = max(us[0] - uv[:, 0].min(), uv[:, 0].max() - us[-1], 0.0)
        if extension > 3 * span:
            continue

        if (
            uv[1, 0] <= uv[0, 0]
            or uv[2, 0] <= uv[3, 0]
            or uv[3, 1] <= uv[0, 1]
            or uv[2, 1] <= uv[1, 1]
        ):
            continue

        quad = (uv @ axes.T + origin).astype(np.float32)
        if not cv2.isContourConvex(quad.reshape(4, 1, 2)):
            continue

        h, w = image.shape[:2]
        if (
            np.any(quad[:, 0] < 0)
            or np.any(quad[:, 0] > w - 1)
            or np.any(quad[:, 1] < 0)
            or np.any(quad[:, 1] > h - 1)
        ):
            continue

        tl, tr, br, bl = quad
        width = max(2, round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))))
        height = max(2, round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))))
        target = np.array(
            [(0, 0), (width - 1, 0), (width - 1, height - 1), (0, height - 1)],
            dtype=np.float32,
        )
        transform = cv2.getPerspectiveTransform(quad, target)
        return straighten_frets(image, transform, width, height)

    return None, None


class FretboardRectifier:
    """Segment and perspective-rectify the guitar fretboard."""

    def __init__(
        self,
        model_path: str = "models/fretboard_segmentation.pt",
    ) -> None:
        self.model_path = model_path
        self._model: Optional[YOLO] = None

    def _get_model(self) -> YOLO:
        if self._model is None:
            self._model = YOLO(self.model_path)
        return self._model

    @staticmethod
    def _class_ids(model: YOLO) -> Tuple[int, int]:
        names = model.names
        if isinstance(names, dict):
            lut = {str(v).strip().casefold(): int(k) for k, v in names.items()}
        else:
            lut = {str(v).strip().casefold(): i for i, v in enumerate(names)}
        if NUT_CLASS.casefold() not in lut:
            raise ValueError(f"Nut class missing from model names: {model.names}")
        if NECK_CLASS.casefold() not in lut:
            raise ValueError(f"Neck class missing from model names: {model.names}")
        return lut[NUT_CLASS.casefold()], lut[NECK_CLASS.casefold()]

    def process(self, image: np.ndarray) -> RectificationResult:
        """Segment the fretboard and return its rectified crop and homography."""
        model = self._get_model()
        nut_id, neck_id = self._class_ids(model)

        seg_result = model.predict(
            image,
            classes=[nut_id, neck_id],
            conf=NUT_CONF,
            retina_masks=True,
            verbose=False,
        )[0]

        if (
            seg_result is None
            or seg_result.masks is None
            or not len(seg_result.masks.data)
        ):
            raise ValueError("No nut or neck detected.")

        img_h, img_w = image.shape[:2]
        masks = seg_result.masks.data.cpu().numpy() > 0
        if masks.shape[1:] != (img_h, img_w):
            masks = np.stack(
                [
                    cv2.resize(
                        m.astype(np.uint8),
                        (img_w, img_h),
                        interpolation=cv2.INTER_NEAREST,
                    )
                    > 0
                    for m in masks
                ]
            )

        labels = seg_result.boxes.cls.cpu().numpy().astype(int)
        scores = seg_result.boxes.conf.cpu().numpy()

        nuts = np.flatnonzero(labels == nut_id)
        neck_candidates = np.flatnonzero(labels == neck_id)

        if not neck_candidates.size:
            raise ValueError("No neck detected.")
        if not nuts.size:
            raise ValueError("No nut detected.")

        nut = int(nuts[np.argmax(scores[nuts])])
        nut_mask = masks[nut]
        if np.count_nonzero(nut_mask) < 4:
            raise ValueError("Nut mask too small.")

        neck = select_neck(neck_candidates, masks, nut_mask)
        if neck is None:
            raise ValueError("No usable neck detected.")

        crop, quad = crop_fretboard(image, masks[neck], nut_mask)
        if crop is None or quad is None:
            raise ValueError("Failed to crop fretboard.")

        h, w = crop.shape[:2]
        target = np.array(
            [(0, 0), (w - 1, 0), (w - 1, h - 1), (0, h - 1)],
            dtype=np.float32,
        )
        homography = cv2.getPerspectiveTransform(quad, target)
        inv_homography = np.linalg.inv(homography)

        return RectificationResult(
            warped_fretboard=crop,
            corners=quad,
            homography=homography,
            inv_homography=inv_homography,
        )
