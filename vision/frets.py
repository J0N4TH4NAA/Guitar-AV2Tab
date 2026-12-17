"""x of each fret wire on the straightened neck (edges across the neck, spaced by 2^(1/12)).

From the teammate's vision_module (source/fret_segmentation.py), unchanged.
"""
from __future__ import annotations

from typing import List, Optional

import cv2
import numpy as np
from scipy.signal import find_peaks

FRET_RATIO = 2.0 ** (1.0 / 12.0)
MIN_FRET_SPACING_FRAC = 0.015
MIN_PROMINENCE = 5.0


def detect_frets(
    warped_img: np.ndarray,
    warped_hand_mask: Optional[np.ndarray] = None,
) -> List[int]:
    """Detect fret wire x-coordinates in a rectified fretboard image (nut on the right)."""
    gray = cv2.cvtColor(warped_img, cv2.COLOR_BGR2GRAY)
    img_height, img_width = gray.shape

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    blurred = cv2.GaussianBlur(enhanced, (3, 3), 0)
    sobelx = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
    abs_sobelx = np.abs(sobelx)

    valid_mask = np.ones((img_height, img_width), dtype=np.float32)
    if warped_hand_mask is not None and np.any(warped_hand_mask > 0):
        mask_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
        dilated_mask = cv2.dilate(warped_hand_mask, mask_kernel)
        valid_mask[dilated_mask > 0] = 0.0

    masked_sobel = abs_sobelx * valid_mask
    valid_pixel_counts = np.maximum(np.sum(valid_mask, axis=0), 1.0)
    col_profile = np.sum(masked_sobel, axis=0) / valid_pixel_counts
    col_profile[valid_pixel_counts < (img_height * 0.15)] = 0.0

    col_profile = np.convolve(col_profile, np.ones(7) / 7.0, mode="same")

    min_fret_spacing = max(12, int(img_width * MIN_FRET_SPACING_FRAC))
    raw_peaks, props = find_peaks(
        col_profile,
        distance=min_fret_spacing,
        prominence=MIN_PROMINENCE,
    )

    if len(raw_peaks) > 0:
        strong_thresh = np.percentile(props["prominences"], 65) * 0.45
        peaks = raw_peaks[props["prominences"] >= strong_thresh]
    else:
        peaks = np.array([], dtype=int)

    if len(peaks) < 3:
        return [int(p) for p in peaks]

    peaks = sorted(int(p) for p in peaks)

    best_run: List[int] = []
    for start_idx in range(len(peaks) - 2):
        run = [peaks[start_idx], peaks[start_idx + 1]]
        for k in range(start_idx + 2, len(peaks)):
            expected_gap = (run[-1] - run[-2]) * FRET_RATIO
            actual_gap = peaks[k] - run[-1]
            if 0.82 * expected_gap <= actual_gap <= 1.18 * expected_gap:
                run.append(peaks[k])
            elif actual_gap > 1.18 * expected_gap:
                n_missing = round(np.log(actual_gap / expected_gap + 1) / np.log(FRET_RATIO))
                if 2 <= n_missing <= 4:
                    curr_x = float(run[-1])
                    curr_gap = expected_gap
                    for _ in range(n_missing - 1):
                        curr_x += curr_gap
                        run.append(int(round(curr_x)))
                        curr_gap *= FRET_RATIO
                    if abs(peaks[k] - (curr_x + curr_gap)) < 0.25 * curr_gap:
                        run.append(peaks[k])
        if len(run) > len(best_run):
            best_run = run

    if len(best_run) < 3:
        best_run = peaks

    final_frets = list(best_run)

    while True:
        prev_gap = (final_frets[1] - final_frets[0]) / FRET_RATIO
        next_left = final_frets[0] - prev_gap
        if next_left < 5 or prev_gap < 8:
            break
        snap = [p for p in peaks if abs(p - next_left) < prev_gap * 0.25]
        final_frets.insert(0, snap[0] if snap else int(round(next_left)))

    gaps = np.diff(final_frets[-min(6, len(final_frets)):])
    if len(gaps) >= 2:
        local_ratio = float(np.clip(np.median(gaps[1:] / gaps[:-1]), 1.045, 1.075))
    else:
        local_ratio = FRET_RATIO

    while True:
        next_gap = (final_frets[-1] - final_frets[-2]) * local_ratio
        next_right = final_frets[-1] + next_gap
        if next_right > img_width - (next_gap * 0.6):
            break
        snap = [p for p in peaks if abs(p - next_right) < next_gap * 0.22]
        final_frets.append(snap[0] if snap else int(round(next_right)))

    return sorted({int(x) for x in final_frets})
