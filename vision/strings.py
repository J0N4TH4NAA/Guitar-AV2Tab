"""y of the 6 strings on the straightened neck (edges along the neck, an evenly spaced comb).

From the teammate's vision_module (source/string_detection.py), unchanged.
"""
from __future__ import annotations

from typing import List, Optional

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

STRING_COUNT = 6
BORDER_MARGIN_FRAC = 0.06
MIN_STRING_GAP_FRAC = 0.08
MIN_GRID_SPAN_FRAC = 0.65
MAX_GRID_SPAN_FRAC = 0.90


def detect_strings(
    warped_img: np.ndarray,
    warped_hand_mask: Optional[np.ndarray] = None,
) -> List[int]:
    """Detect six string y-coordinates in a rectified fretboard image (S6 top, S1 bottom)."""
    gray = cv2.cvtColor(warped_img, cv2.COLOR_BGR2GRAY)
    img_height, img_width = gray.shape

    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(16, 4))
    enhanced = clahe.apply(gray)

    blurred = cv2.GaussianBlur(enhanced, (5, 3), 0)
    sobely = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
    abs_sobely = np.abs(sobely)

    valid_mask = np.ones((img_height, img_width), dtype=np.float32)
    if warped_hand_mask is not None and np.any(warped_hand_mask > 0):
        mask_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
        dilated_mask = cv2.dilate(warped_hand_mask, mask_kernel)
        valid_mask[dilated_mask > 0] = 0.0

    masked_sobely = abs_sobely * valid_mask
    valid_pixel_counts = np.maximum(np.sum(valid_mask, axis=1), 1.0)
    row_profile = np.sum(masked_sobely, axis=1) / valid_pixel_counts

    border_margin = max(3, int(round(img_height * BORDER_MARGIN_FRAC)))
    row_profile[:border_margin] = 0.0
    row_profile[-border_margin:] = 0.0

    row_profile = gaussian_filter1d(row_profile, sigma=1.5)

    min_string_gap = max(5, int(img_height * MIN_STRING_GAP_FRAC))
    positive = row_profile[row_profile > 0]
    prom_thresh = float(np.percentile(positive, 50) * 0.35) if positive.size else 2.0
    peaks, _ = find_peaks(
        row_profile,
        distance=min_string_gap,
        prominence=prom_thresh,
    )

    best_grid: Optional[np.ndarray] = None
    best_score = -1.0

    min_spacing = (img_height * MIN_GRID_SPAN_FRAC) / 5.0
    max_spacing = (img_height * MAX_GRID_SPAN_FRAC) / 5.0

    for spacing in np.linspace(min_spacing, max_spacing, 60):
        total_span = 5.0 * spacing
        max_y0 = img_height - border_margin - total_span
        if max_y0 <= border_margin:
            continue
        for y0 in np.linspace(border_margin, max_y0, 80):
            grid = y0 + np.arange(STRING_COUNT) * spacing
            score = sum(row_profile[int(round(y))] for y in grid)
            if score > best_score:
                best_score = score
                best_grid = grid

    if best_grid is None:
        return [int(p) for p in peaks[:STRING_COUNT]]

    spacing_est = best_grid[1] - best_grid[0]
    final_strings: List[int] = []
    for y_pred in best_grid:
        snap = [int(p) for p in peaks if abs(p - y_pred) <= spacing_est * 0.25]
        final_strings.append(snap[0] if snap else int(round(y_pred)))

    return final_strings
