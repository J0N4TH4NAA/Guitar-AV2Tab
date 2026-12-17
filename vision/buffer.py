"""One video frame -> which fret each string is held at (the "buffer").

    reader = FrettingReader("models/fretboard_segmentation.pt")
    reader.read(frame) -> {"buffer": {"6": 0, "5": 3, ..., "1": "x"}, "confidence": {...},
                           "unconfident_strings": [...], "reason": "ok", ...}

Strings "6" (low E) to "1" (high E). Each is a fret counted from the nut (a capo is not
seen, so a capo fret is not subtracted here), 0 = open, "x" = unknown.

Steps (the teammate's vision_module, source/v2j.py, rebuilt here):
  1. fretboard.py  find the neck and nut, straighten the neck (nut on the right)
  2. hand.py       hand keypoints, moved onto the straightened neck, and a hand mask
  3. frets.py      fret wires; strings.py: the 6 strings (both with the hand masked out)
  4. _build_buffer each string: a fingertip on it (or a finger lying across it) -> the fret
                   left of that finger; no finger and not hidden by the hand -> open (0);
                   hidden -> "x"
Changed from the original: a frame where no fretting hand is found gives "x" on every
string (reason "no_hands") instead of "all open", and only the per-frame reading is kept
(no JAMS output).
"""
from __future__ import annotations

import bisect
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .fretboard import FretboardRectifier
from .frets import detect_frets
from .hand import create_landmarker, extract_landmarks, synthesize_hand_mask, warp_landmarks
from .strings import detect_strings

DEFAULT_STRINGS = (6, 5, 4, 3, 2, 1)
UNKNOWN = "x"

FINGER_CHAINS: Dict[int, Tuple[int, int, int, int]] = {     # fingertip -> its 4 keypoints
    8: (5, 6, 7, 8),
    12: (9, 10, 11, 12),
    16: (13, 14, 15, 16),
    20: (17, 18, 19, 20),
}


class FrettingReader:
    """Read the fretting state of each string from single frames."""

    def __init__(self, model_path: str, fret_offset: int = 0, tol_frac: float = 0.55,
                 min_conf: float = 0.30, unconf_thresh: float = 0.75, occl_max: float = 0.60,
                 max_fret: int = 24, finger_diam_px: float = 8.0) -> None:
        self.rectifier = FretboardRectifier(model_path=model_path)
        self.string_order = list(DEFAULT_STRINGS)
        self.fret_offset = int(fret_offset)
        self.tol_frac = float(tol_frac)
        self.min_conf = float(min_conf)
        self.unconf_thresh = float(unconf_thresh)
        self.occl_max = float(occl_max)
        self.max_fret = int(max_fret)
        self.finger_diam_px = float(finger_diam_px)
        self._landmarker = None

    def settings(self) -> Dict[str, Any]:
        return {k: getattr(self, k) for k in ("fret_offset", "tol_frac", "min_conf", "unconf_thresh",
                                              "occl_max", "max_fret", "finger_diam_px")}

    def _get_landmarker(self):
        if self._landmarker is None:
            self._landmarker = create_landmarker()
        return self._landmarker

    def read(self, frame: np.ndarray) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "buffer": {str(s): UNKNOWN for s in self.string_order},
            "confidence": {str(s): 0.0 for s in self.string_order},
            "unconfident_strings": [str(s) for s in self.string_order],
            "frets": [],
            "strings": {},
            "occlusion": {},
            "n_hands": 0,
            "reason": "ok",
        }

        try:
            rect = self.rectifier.process(frame)
        except Exception as exc:
            out["reason"] = f"no_fretboard:{type(exc).__name__}:{exc}"
            return out

        warped = rect.warped_fretboard
        h_warp, w_warp = warped.shape[:2]
        if h_warp < 20 or w_warp < 20:
            out["reason"] = "degenerate_warp"
            return out

        # the hand is looked for around the neck: 25% of the frame width, 45% of its height
        h_orig, w_orig = frame.shape[:2]
        pad_x, pad_y = int(0.25 * w_orig), int(0.45 * h_orig)
        roi = (
            int(np.floor(np.min(rect.corners[:, 0]))) - pad_x,
            int(np.floor(np.min(rect.corners[:, 1]))) - pad_y,
            int(np.ceil(np.max(rect.corners[:, 0]))) + pad_x,
            int(np.ceil(np.max(rect.corners[:, 1]))) + pad_y,
        )
        try:
            hands_orig = extract_landmarks(frame, self._get_landmarker(), roi=roi)
        except Exception:
            hands_orig = []

        hands_warped: List[np.ndarray] = []
        for pts in warp_landmarks(hands_orig, rect.homography):
            inside = ((pts[:, 0] >= -0.05 * w_warp) & (pts[:, 0] <= 1.05 * w_warp)
                      & (pts[:, 1] >= -0.15 * h_warp) & (pts[:, 1] <= 1.15 * h_warp))
            if float(inside.mean()) >= 0.30:          # a hand mostly on the neck = the fretting hand
                hands_warped.append(pts)
        out["n_hands"] = len(hands_warped)
        if not hands_warped:
            out["reason"] = "no_hands"
            return out
        hand_mask = synthesize_hand_mask(hands_warped, (h_warp, w_warp), self.finger_diam_px)

        try:
            fret_raw = detect_frets(warped, hand_mask)
        except Exception:
            fret_raw = []
        wires = self._clean_wires(fret_raw)
        out["frets"] = [round(float(x), 1) for x in wires]

        try:
            string_y = detect_strings(warped, hand_mask)
        except Exception:
            string_y = []
        string_to_y = self._map_strings(string_y, h_warp)
        out["strings"] = {k: round(float(v), 1) for k, v in string_to_y.items()}
        if not string_to_y:
            out["reason"] = "no_strings"
            return out

        ys = sorted(string_to_y.values())
        gaps = [ys[i + 1] - ys[i] for i in range(len(ys) - 1)]
        gap = float(np.median(gaps)) if gaps else h_warp / 6.0
        occlusion = self._measure_occlusion(hand_mask, string_to_y, w_warp, h_warp, gap)
        out["occlusion"] = {k: round(float(v), 3) for k, v in occlusion.items()}

        buf, conf, unconf = self._build_buffer(hands_warped, string_to_y, wires, occlusion,
                                               w_warp, h_warp, gap)
        out["buffer"] = {str(s): buf.get(str(s), UNKNOWN) for s in self.string_order}
        out["confidence"] = {str(s): round(float(conf.get(str(s), 0.0)), 3) for s in self.string_order}
        out["unconfident_strings"] = unconf
        if not wires:
            out["reason"] = "no_frets"
        return out

    def _clean_wires(self, coords: Sequence[float]) -> List[float]:
        """Merge nearby fret detections and keep the max_fret wires closest to the nut."""
        vals = sorted(float(x) for x in coords if np.isfinite(x))
        merged: List[float] = []

        for x in vals:
            if merged and abs(x - merged[-1]) <= 10.0:
                merged[-1] = 0.5 * (merged[-1] + x)
            else:
                merged.append(x)

        if len(merged) > self.max_fret:
            merged = merged[-self.max_fret:]
        return merged

    def _fret_at_x(self, x: float, wires: Sequence[float]) -> Optional[int]:
        """Map a warped x-coordinate to a fret number, with the nut on the right."""
        if not wires:
            return None

        asc = sorted(float(w) for w in wires)
        n = len(asc)
        idx = bisect.bisect_left(asc, float(x))
        fret = n - idx + 1 + self.fret_offset
        return int(min(self.max_fret, max(1, fret)))

    def _map_strings(self, string_y: Sequence[float], h_warp: int) -> Dict[str, float]:
        """Assign detected string y positions to string numbers, top to bottom."""
        ys = sorted(float(y) for y in string_y if np.isfinite(y))
        if not ys:
            return {}

        order = list(self.string_order)
        n = len(order)
        if len(ys) == n:
            return {str(s): y for s, y in zip(order, ys)}

        step = max(float(h_warp) / float(n), 1.0)
        assigned: Dict[str, float] = {}
        used_slots = set()

        for y in ys:
            slot = int(min(max(round(y / step - 0.5), 0), n - 1))
            while slot in used_slots and slot + 1 < n:
                slot += 1
            if slot not in used_slots:
                used_slots.add(slot)
                assigned[str(order[slot])] = y

        return assigned

    def _measure_occlusion(
        self,
        hand_mask: Optional[np.ndarray],
        string_to_y: Dict[str, float],
        w: int,
        h: int,
        gap: float,
    ) -> Dict[str, float]:
        """Measure the fraction of each string's horizontal span covered by the hand mask."""
        if hand_mask is None or getattr(hand_mask, "size", 0) == 0:
            return {k: 0.0 for k in string_to_y}

        mask = (np.asarray(hand_mask) > 0).astype(np.uint8)
        if mask.shape[0] < h or mask.shape[1] < w:
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)

        band = max(3, int(round(0.50 * max(gap, 4.0))))
        out: Dict[str, float] = {}

        for k, y in string_to_y.items():
            y0 = max(0, int(round(y)) - band)
            y1 = min(mask.shape[0], int(round(y)) + band + 1)
            if y1 <= y0:
                out[k] = 1.0
                continue
            out[k] = float((mask[y0:y1].max(axis=0) > 0).mean())

        return out

    def _build_buffer(
        self,
        hands_warped: List[np.ndarray],
        string_to_y: Dict[str, float],
        wires: Sequence[float],
        occlusion: Dict[str, float],
        w_warp: int,
        h_warp: int,
        gap: float,
    ) -> Tuple[Dict[str, Any], Dict[str, float], List[str]]:
        """Assign each string to a fret, open string, or unknown state."""
        buffer: Dict[str, Any] = {}
        confidence: Dict[str, float] = {}
        unconfident: List[str] = []

        eff_diam = min(float(self.finger_diam_px), 12.0)
        radius = max(0.0, 0.5 * eff_diam)
        base_tol = max(5.0, self.tol_frac * max(gap, 1.0))

        asc_wires = sorted(float(w) for w in wires)
        avg_fret_w = (
            float(np.median(np.diff(asc_wires))) if len(asc_wires) >= 2 else 35.0
        )

        tips: List[Tuple[int, float, float]] = []
        barre_segments: List[Tuple[int, float, float, float, float]] = []

        for hand in hands_warped:
            for tip_idx, chain in FINGER_CHAINS.items():
                if tip_idx >= len(hand):
                    continue
                tx, ty = float(hand[tip_idx][0]), float(hand[tip_idx][1])
                if not (
                    -0.05 * w_warp <= tx <= 1.05 * w_warp
                    and -0.15 * h_warp <= ty <= 1.15 * h_warp
                ):
                    continue

                tips.append((tip_idx, tx, ty))

                pip_idx = chain[1]
                if pip_idx < len(hand):
                    px, py = float(hand[pip_idx][0]), float(hand[pip_idx][1])
                    # A barre phalanx lies roughly parallel to the fret wires.
                    if abs(tx - px) <= avg_fret_w * 0.55 and abs(ty - py) >= gap * 1.2:
                        barre_segments.append((tip_idx, px, py, tx, ty))

        max_tip_y = max((t[2] for t in tips), default=None)

        for s in self.string_order:
            key = str(s)
            if key not in string_to_y:
                buffer[key] = UNKNOWN
                confidence[key] = 0.0
                unconfident.append(key)
                continue

            sy = float(string_to_y[key])
            cov = float(occlusion.get(key, 0.0))
            tol = base_tol * (0.50 if key == "1" else 0.80 if key == "6" else 1.0)

            best_eff_d: Optional[float] = None
            best_x: Optional[float] = None

            for idx, x, y in tips:
                if (
                    key == "1"
                    and idx == 8
                    and max_tip_y is not None
                    and (y - sy) > 0.4 * max(gap, 1.0)
                ):
                    continue

                eff_d = max(0.0, abs(y - sy) - radius)
                if eff_d <= tol and (best_eff_d is None or eff_d < best_eff_d):
                    best_eff_d = eff_d
                    best_x = x

            if best_eff_d is None:
                for _idx, x1, y1, x2, y2 in barre_segments:
                    y_min, y_max = min(y1, y2), max(y1, y2)
                    if (y_min - tol * 0.5) <= sy <= (y_max + tol * 0.5):
                        t = (sy - y1) / (y2 - y1) if abs(y2 - y1) > 1e-6 else 0.5
                        seg_x = x1 + np.clip(t, 0.0, 1.0) * (x2 - x1)
                        eff_d = tol * 0.35
                        if best_eff_d is None or eff_d < best_eff_d:
                            best_eff_d = eff_d
                            best_x = float(seg_x)

            if best_eff_d is not None and best_x is not None:
                fret = self._fret_at_x(best_x, wires)
                prox = max(0.0, 1.0 - best_eff_d / max(tol, 1e-6))
                vis = max(0.0, 1.0 - 0.5 * max(0.0, cov - 0.4))
                conf = float(prox * vis)

                if fret is not None and conf >= self.min_conf:
                    buffer[key] = fret
                    confidence[key] = conf
                    if (
                        conf < self.unconf_thresh
                        or cov > 0.25
                        or best_eff_d > 0.5 * tol
                    ):
                        unconfident.append(key)
                    continue

            if cov <= self.occl_max:
                buffer[key] = 0
                confidence[key] = float(max(0.0, 1.0 - cov))
                if cov > 0.15:
                    unconfident.append(key)
            else:
                buffer[key] = UNKNOWN
                confidence[key] = 0.0
                unconfident.append(key)

        return buffer, confidence, unconfident
