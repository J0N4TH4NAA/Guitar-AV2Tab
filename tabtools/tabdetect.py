"""Shared detection code for Kenneth Acoustic / Guitar Pro style running-tab videos.

Video anatomy (720p example):
  * upper part  : guitar playing video
  * dark bar    : section name + lyrics (y ~ 480-520)
  * white panel : one row of tab (6 light-gray string lines, dark barlines,
                  small gray measure numbers above each barline), a
                  yellow-green highlight on the current measure and a thin
                  light-blue vertical cursor.
  * chord box   : right of the tab panel (excluded).

The tab is one long horizontal strip rendered by Guitar Pro. It stays still
while the cursor sweeps right, then slides left (~8 frames) to the next
"page". Consecutive pages overlap, so a barline can be seen on two pages.
Everything here works in *strip coordinates*: page p is shown at offset O_p,
so a page-local x becomes X = x + O_p.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import cv2
import numpy as np

DARK = 120            # gray < DARK  -> ink (barlines, digits). strings (~150-185) are NOT ink
BLUE_H = (85, 120)    # OpenCV hue range of the cursor (~101)
BLUE_S_MIN = 30
BLUE_V_MIN = 60


# --------------------------------------------------------------------------- layout
@dataclass
class Layout:
    W: int
    H: int
    strings: list          # y of the 6 string lines (top -> bottom)
    x0: int                # tab panel horizontal extent [x0, x1)
    x1: int
    guitar_h: int          # rows [0, guitar_h) contain the guitar video
    panel_top: int = 0     # first row of the white tab panel (below the lyrics bar)

    @property
    def top(self) -> int:
        return self.strings[0]

    @property
    def bottom(self) -> int:
        return self.strings[-1]

    @property
    def spacing(self) -> float:
        return (self.bottom - self.top) / (len(self.strings) - 1)

    # rows used for ink maps / page signatures: measure numbers + staff
    @property
    def band(self) -> tuple[int, int]:
        return max(0, self.top - int(1.4 * self.spacing)), min(self.H, self.bottom + 4)

    # rows used for cursor detection
    @property
    def cursor_rows(self) -> tuple[int, int]:
        return max(0, self.top - int(2.2 * self.spacing)), min(self.H, self.bottom + 4)

    # rows holding the measure numbers
    @property
    def label_rows(self) -> tuple[int, int]:
        return max(0, self.top - int(1.25 * self.spacing)), self.top - 2

    # rows of the stitched "ink" canvas used for reading the tab: tempo / chord
    # names above the staff down to just below the lowest string
    @property
    def canvas_rows(self) -> tuple[int, int]:
        return (max(self.panel_top, self.top - int(3.6 * self.spacing)),
                min(self.H, self.bottom + int(1.3 * self.spacing)))

    @property
    def guitar_roi(self) -> list:
        return [0, 0, self.W, self.guitar_h]

    @property
    def tab_roi(self) -> list:
        y0, y1 = self.band
        return [self.x0, y0, self.x1 - self.x0, y1 - y0]

    def to_dict(self) -> dict:
        d = asdict(self)
        d.update(guitar_roi=self.guitar_roi, tab_roi=self.tab_roi)
        return d


def find_strings(gray: np.ndarray) -> list | None:
    """Return y of the 6 tab string lines in the lower half of the frame, or None."""
    H, W = gray.shape
    y_off = H // 2
    sub = gray[y_off:, : int(W * 0.8)]
    lineish = (sub < 225).mean(1)
    bright = (sub > 225).mean(1)
    n = len(lineish)
    cand = [y for y in range(4, n - 4)
            if lineish[y] > 0.7 and bright[y - 4] > 0.6 and bright[y + 4] > 0.6]
    if not cand:
        return None
    clusters, cur = [], [cand[0]]
    for y in cand[1:]:
        if y - cur[-1] <= 1:
            cur.append(y)
        else:
            clusters.append(cur)
            cur = [y]
    clusters.append(cur)
    centers = [y_off + int(round(np.mean(c))) for c in clusters if len(c) <= 4]
    best = None
    for i in range(len(centers) - 5):
        ys = centers[i:i + 6]
        d = np.diff(ys)
        if 8 <= d.mean() <= 60 and d.std() / d.mean() < 0.12:
            best = ys
    return best


def find_layout(video: str, n_samples: int = 30) -> Layout:
    cap = cv2.VideoCapture(video)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    found, grays = [], []
    for fi in np.linspace(n * 0.1, n * 0.9, n_samples).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
        ok, fr = cap.read()
        if not ok:
            continue
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        s = find_strings(g)
        if s:
            found.append(tuple(s))
            grays.append(g)
    cap.release()
    if not found:
        raise RuntimeError("could not find the 6 tab string lines in any sampled frame")
    # most common configuration (allow 1px jitter by voting on the top string)
    tops = np.array([f[0] for f in found])
    top_mode = np.bincount(tops).argmax()
    sel = [i for i, f in enumerate(found) if abs(f[0] - top_mode) <= 1]
    strings = [int(round(np.median([found[i][k] for i in sel]))) for k in range(6)]
    g = np.median(np.stack([grays[i] for i in sel]), axis=0).astype(np.uint8)

    # horizontal extent: background between strings is white inside the panel
    gaps = [int((strings[k] + strings[k + 1]) / 2) for k in range(5)]
    bg = np.median(g[gaps, :], axis=0)
    mid = W // 2
    x1 = mid
    while x1 < W and bg[x1] > 150:
        x1 += 1
    x0 = mid
    while x0 > 0 and bg[x0 - 1] > 150:
        x0 -= 1

    # guitar region: above the panel and the dark lyrics bar
    med = np.median(g[:, x0:x1], axis=1)
    r = strings[0] - 1
    while r > 0 and med[r] > 150:        # white panel (chord names etc.)
        r -= 1
    panel_top = r + 1
    while r > 0 and med[r] < 120:        # dark section/lyrics bar
        r -= 1
    guitar_h = r + 1 if panel_top - (r + 1) > 5 else panel_top
    guitar_h -= guitar_h % 2             # even size for x264
    return Layout(W=W, H=H, strings=strings, x0=int(x0), x1=int(x1), guitar_h=int(guitar_h),
                  panel_top=int(panel_top))


# --------------------------------------------------------------------------- per-frame signals
def tab_present(gray: np.ndarray, L: Layout) -> tuple[bool, float]:
    """(tab visible?, panel background brightness). Dim (fading) tabs count as visible."""
    xs = slice(L.x0, L.x1)
    s = gray[L.strings, xs].mean()
    gaps = [int((L.strings[k] + L.strings[k + 1]) / 2) for k in range(5)]
    m = float(np.median(gray[gaps, xs]))
    return bool(m > 60 and m - s > 15), m


def detect_cursor(bgr: np.ndarray, L: Layout) -> tuple[float, int]:
    """Cursor x in panel coordinates (x - x0), NaN if not found, plus blue strength."""
    y0, y1 = L.cursor_rows
    roi = bgr[y0:y1, L.x0:L.x1]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    blue = (h >= BLUE_H[0]) & (h <= BLUE_H[1]) & (s >= BLUE_S_MIN) & (v >= BLUE_V_MIN)
    col = blue.sum(0).astype(np.float32)
    sm = np.convolve(col, np.ones(3, np.float32), mode="same")
    j = int(sm.argmax())
    strength = int(sm[j])
    if strength < 0.45 * (y1 - y0):
        return float("nan"), strength
    lo, hi = max(0, j - 2), min(len(col), j + 3)
    w = col[lo:hi]
    return float((np.arange(lo, hi) * w).sum() / w.sum()), strength


def bgr_ink(bgr: np.ndarray) -> np.ndarray:
    """Darkness 255 - max(B,G,R): print is ~240, paper and the yellow highlight
    are ~10 (yellow and white share their max), the light-blue cursor ~40."""
    return 255 - bgr.max(axis=2)


def ink_map(gray: np.ndarray, L: Layout, scale: int = 1) -> np.ndarray:
    y0, y1 = L.band
    ink = (gray[y0:y1, L.x0:L.x1] < DARK).astype(np.float32)
    if scale > 1:
        ink = cv2.resize(ink, (ink.shape[1] // scale, ink.shape[0] // scale),
                         interpolation=cv2.INTER_AREA)
    return ink


# --------------------------------------------------------------------------- barlines
def detect_barlines(gray_band: np.ndarray, L: Layout, with_extent: bool = False) -> list:
    """Barline x (panel coords) in a clean (cursor-free) gray image of the band rows.

    A barline is a column whose ink forms one continuous vertical run covering
    >= 90% of the staff height. Stacked fret digits do not qualify because the
    light-gray strings between them are not ink. Barlines stop exactly at the
    outer strings, whereas arpeggio squiggles stick out above/below -> rejected.
    """
    by0, _ = L.band
    t, b = L.top - by0, L.bottom - by0
    full_ink = gray_band < DARK
    ink = full_ink[t:b + 1]
    hgt = ink.shape[0]
    # longest vertical run per column
    run = np.zeros(ink.shape[1], np.int32)
    cur = np.zeros(ink.shape[1], np.int32)
    for row in ink:
        cur = np.where(row, cur + 1, 0)
        run = np.maximum(run, cur)
    cols = np.where(run >= 0.9 * hgt)[0]
    if len(cols) == 0:
        return []
    groups, g = [], [cols[0]]
    for c in cols[1:]:
        if c - g[-1] <= 10:          # double / final barlines -> one barline
            g.append(c)
        else:
            groups.append(g)
            g = [c]
    groups.append(g)
    out = []
    outside = list(range(max(0, t - 4), t - 1)) + list(range(b + 2, min(full_ink.shape[0], b + 5)))
    for g in groups:
        if g[-1] - g[0] > 16:
            continue
        if outside and full_ink[np.ix_(outside, g)].any(axis=1).mean() >= 0.5:
            continue                                  # sticks out beyond the staff
        # arpeggio squiggle = straight spine with bumps on BOTH sides along its
        # length; a barline is only touched on one side here and there (ties,
        # slides, anti-aliasing)
        lft = ink[:, max(0, g[0] - 3):g[0]].any(axis=1).mean() if g[0] > 0 else 0.0
        rgt = ink[:, g[-1] + 1:g[-1] + 4].any(axis=1).mean() if g[-1] + 1 < ink.shape[1] else 0.0
        if min(lft, rgt) > 0.35:
            continue
        x = float(np.mean(g))
        out.append((x, int(g[0]), int(g[-1])) if with_extent else x)
    return out


# --------------------------------------------------------------------------- alignment
def align_pages(A: np.ndarray, B: np.ndarray, min_overlap: int) -> tuple[int, float]:
    """Shift S (in map pixels) such that B[:, x] == A[:, x + S]. Returns (S, cost)."""
    W = A.shape[1]
    best = (0, float("inf"))
    for S in range(0, W - min_overlap + 1):
        a, b = A[:, S:], B[:, : W - S]
        den = a.sum() + b.sum()
        if den < 20:
            continue
        cost = float(np.abs(a - b).sum() / den)
        if cost < best[1]:
            best = (S, cost)
    return best


def match_in_composite(frame_ink: np.ndarray, comp: np.ndarray) -> tuple[int, float]:
    """Offset s such that frame == comp[:, s:s+W] (template matching)."""
    if comp.shape[1] == frame_ink.shape[1]:
        return 0, 0.0
    res = cv2.matchTemplate(comp, frame_ink, cv2.TM_SQDIFF)
    s = int(res[0].argmin())
    return s, float(res[0, s])


# --------------------------------------------------------------------------- OCR
class NumberReader:
    """Reads the small gray measure number printed above-left of a barline."""

    def __init__(self):
        try:
            import easyocr
            self.reader = easyocr.Reader(["en"], gpu=False, verbose=False)
        except Exception as e:  # pragma: no cover
            print(f"[warn] easyocr unavailable ({e}); falling back to counting only")
            self.reader = None

    def read(self, gray: np.ndarray, x: float, L: Layout, row_offset: int = 0) -> tuple[int | None, float]:
        """gray: image whose row 0 is frame row `row_offset`; x: column of the barline in `gray`."""
        if self.reader is None:
            return None, 0.0
        y0, y1 = (r - row_offset for r in L.label_rows)
        sp = L.spacing
        if x - 1.6 * sp < 0 or x + 0.8 * sp > gray.shape[1]:
            return None, 0.0                         # number may be cut at the page edge
        xa, xb = int(x - 1.6 * sp), int(x + 0.8 * sp)
        crop = gray[y0:y1, xa:xb]
        if crop.size == 0 or crop.min() > 170:      # nothing printed
            return None, 0.0
        crop = cv2.resize(crop, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
        crop = cv2.copyMakeBorder(crop, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
        res = self.reader.readtext(crop, allowlist="0123456789", detail=1)
        if not res:
            return None, 0.0
        _, txt, conf = max(res, key=lambda r: r[2])
        try:
            return int(txt), float(conf)
        except ValueError:
            return None, 0.0
