"""Step 2: extract the time span of every numbered tab section (measure).

Usage:
    python pipeline/extract_timestamps.py input/<song> [input/<song2> ...] [--debug]
    python pipeline/extract_timestamps.py --all [--debug]

Rule (per section x): start = last frame where the cursor is still before
barline x, end = last frame where the cursor is still before barline x+1.
Sections therefore tile the timeline: end(x) == start(x+1).

Edge cases
  * section 1: the cursor starts *after* the staff's opening line, so start =
    first frame in which the cursor is visible (flag "start=first_cursor_frame").
  * last section: the cursor usually stops before the final barline, so end =
    last frame in which the cursor is visible (flag "end=last_cursor_frame").
  * repeats: if the cursor jumps back, sections are emitted in playing order
    (the same number can occur more than once; see "occurrence").

Outputs input/<song>/timestamps.json and timestamps.csv, plus input/<song>/strip.npz
(the whole tab stitched into one ink canvas + the per-frame cursor position in
the same coordinates; read by extract_labels.py). With --debug also
input/<song>/debug/boundaries_XX.png (overlay at every boundary) and trace.npz.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repo folder (tabtools/, pipeline/, prediction/)

from tabtools.paths import Song, all_songs, resolve
from tabtools.tabdetect import (DARK, Layout, NumberReader, align_pages, bgr_ink, detect_barlines,
                                detect_cursor, find_layout, ink_map, match_in_composite,
                                tab_present)

SIG_SCALE = 4          # downscale of page signatures
STABLE_DIFF = 0.002    # signature change below this -> same page
MIN_PAGE_LEN = 4       # frames
MAX_INTERP_GAP = 15    # frames: interpolate cursor through short dropouts
MERGE_TOL = 6          # px: same barline seen on two pages
MEDIAN_WIN = 5         # frames: median filter on section labels
MIN_OVERLAP = 120       # px: pages must share at least this much to be matched
CURSOR_SHIFT_TOL = 60   # px: the cursor-based shift is good to ~30 px (pages ease in/out);
                        # it only has to pick the right image match, and identical
                        # bars give matches a whole bar (>150 px) apart
SLIDE_MISMATCH = 80     # px: a slide frame this far from the interpolated cursor is a wrong match
SLIDE_GUARD = 3         # frames: a page's first/last frames may already be sliding
BRIGHT_MIN = 200       # panel background must be this bright for a frame to define a page


# --------------------------------------------------------------------------- passes
def pass1(video: str, L: Layout):
    """Cursor position, tab presence and page-change signal for every frame."""
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cx, strength, present, bright, diff = [], [], [], [], []
    prev = None
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        p, bg = tab_present(g, L)
        x, s = detect_cursor(fr, L) if p else (float("nan"), 0)
        sig = ink_map(g, L, SIG_SCALE) > 0.25
        diff.append(1.0 if prev is None else float((sig != prev).mean()))
        prev = sig
        cx.append(x)
        strength.append(s)
        present.append(p)
        bright.append(bg)
    cap.release()
    return (fps, np.array(cx), np.array(strength), np.array(present),
            np.array(bright), np.array(diff))


def find_pages(present: np.ndarray, bright: np.ndarray, diff: np.ndarray) -> list[tuple[int, int]]:
    """Runs of frames in which the tab is fully visible (not fading) and not moving."""
    n = len(present)
    full = present & (bright >= BRIGHT_MIN)
    stable = full & (diff <= STABLE_DIFF)
    stable[1:] &= full[:-1]
    pages, i = [], 0
    while i < n:
        if not stable[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and stable[j + 1]:
            j += 1
        a = i - 1 if i > 0 and full[i - 1] else i        # frame i-1 equals frame i
        if j - a + 1 >= MIN_PAGE_LEN:
            pages.append((a, j))
        i = j + 1
    return pages


def pass2(video: str, L: Layout, pages, present):
    """Clean page images (per-pixel max removes the moving cursor) and ink maps of moving frames."""
    n = len(present)
    page_of = np.full(n, -1)
    for p, (a, b) in enumerate(pages):
        page_of[a:b + 1] = p
    by0, by1 = L.band
    cy0, cy1 = L.canvas_rows
    clean = [None] * len(pages)       # gray band, per-pixel max (cursor removed)
    # ink of the canvas rows, per-pixel MAX: the semi-transparent cursor lightens
    # print it passes over (a min would erase those strokes) and only adds faint
    # ink (~40, below every threshold) on paper; the highlight adds none
    page_ink = [None] * len(pages)
    moving = {}
    cap = cv2.VideoCapture(video)
    for fi in range(n):
        ok, fr = cap.read()
        if not ok:
            break
        p = page_of[fi]
        if p < 0 and not present[fi]:
            continue
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        band = g[by0:by1, L.x0:L.x1]
        if p >= 0:
            ink = bgr_ink(fr[cy0:cy1, L.x0:L.x1])
            if clean[p] is None:
                clean[p], page_ink[p] = band.copy(), ink
            else:
                clean[p] = np.maximum(clean[p], band)
                page_ink[p] = np.maximum(page_ink[p], ink)
        else:
            moving[fi] = (band < DARK).astype(np.float32)
    cap.release()
    return page_of, clean, page_ink, moving


# --------------------------------------------------------------------------- labelling
def label_barlines(G: list[dict]) -> None:
    """Assign a measure number to every global barline (in place).

    Anchors are OCR readings that agree with at least one other reading nearby
    (value difference == index difference). Every other barline is numbered by
    counting from the nearest anchor. Disagreements are flagged.
    """
    n = len(G)
    best = [None] * n
    for i, g in enumerate(G):
        if g["reads"]:
            score = {}
            for v, c in g["reads"]:
                score[v] = score.get(v, 0) + c
            v = max(score, key=score.get)
            best[i] = (v, score[v])
    anchors = []
    for i in range(n):
        if best[i] is None or best[i][1] < 0.3:
            continue
        vi = best[i][0]
        ok = len(G[i]["reads"]) >= 2 and best[i][1] >= 1.2
        for j in range(max(0, i - 4), min(n, i + 5)):
            if j != i and best[j] is not None and best[j][0] - vi == j - i:
                ok = True
                break
        if ok:
            anchors.append(i)
    for g in G:
        g["flags"] = []
    if not anchors:
        print("[warn] no reliable measure numbers read; numbering by counting from 1")
        for i, g in enumerate(G):
            g["label"] = i + 1
            g["flags"].append("counted_only")
        return
    a = np.array(anchors)
    for i, g in enumerate(G):
        k = a[np.abs(a - i).argmin()]
        g["label"] = best[k][0] + (i - k)
    # consistency between consecutive anchors
    for k1, k2 in zip(anchors[:-1], anchors[1:]):
        if best[k2][0] - best[k1][0] != k2 - k1:
            for i in range(k1, k2 + 1):
                G[i]["flags"].append(f"count_mismatch({best[k1][0]}..{best[k2][0]})")
    for i, g in enumerate(G):
        if best[i] is not None and best[i][0] != g["label"]:
            g["flags"].append(f"ocr_read_{best[i][0]}")


def is_final_barline(clean_band: np.ndarray, x: float, L: Layout) -> bool:
    """True if the staff lines stop right after this barline (end of the song)."""
    by0, _ = L.band
    xa, xb = int(x + 8), int(x + 40)
    if xb > clean_band.shape[1]:
        return False
    rows = [s - by0 for s in L.strings]
    return float((clean_band[rows, xa:xb] < 225).mean()) < 0.3



# --------------------------------------------------------------------------- page alignment
def _overlap_cost(A, B, s):
    W = A.shape[1]
    a, b = A[:, s:], B[:, :W - s]
    return float(np.abs(a - b).sum() / (a.sum() + b.sum() + 1e-6))


def _refine(A, B, center, radius):
    """Best shift (and its cost) within center +- radius."""
    W = A.shape[1]
    best = (None, float("inf"))
    for s in range(max(0, int(center) - radius), min(W - MIN_OVERLAP, int(center) + radius) + 1):
        c = _overlap_cost(A, B, s)
        if c < best[1]:
            best = (s, c)
    return best


def _anchors(page_a, page_b, cx):
    """Clean cursor samples either side of the slide between two pages: a page's
    first/last frames can already hold the start/end of the slide, so stay
    SLIDE_GUARD frames away from it. -> (frames of A, frames of B) or None."""
    (a0, a1), (b0, b1) = page_a, page_b
    ta = [i for i in range(max(a0, a1 - SLIDE_GUARD - 12), a1 - SLIDE_GUARD + 1)
          if not np.isnan(cx[i])]
    tb = [i for i in range(b0 + SLIDE_GUARD, min(b1, b0 + SLIDE_GUARD + 12) + 1)
          if not np.isnan(cx[i])]
    if len(ta) < 3 or not tb or tb[0] - ta[-1] > 60:
        return None
    return ta, tb


def _speed(ta, cx):
    """Cursor speed (px/frame) from samples ta: median of the steps."""
    steps = np.diff(cx[ta]) / np.diff(ta)
    return float(np.median(steps))


def _cursor_shift(page_a, page_b, cx):
    """Shift between two consecutive pages from the cursor's continuity: the cursor
    keeps moving through the music while the page slides, so its position on
    page A, advanced by its speed, is where it is on page B. Unlike the image,
    this cannot be fooled by identical bars. None if not measurable."""
    anch = _anchors(page_a, page_b, cx)
    if anch is None:
        return None
    ta, tb = anch
    v = _speed(ta, cx)
    if not 0 <= v <= 40:                       # not a steady forward sweep
        return None
    fa, fb = ta[-1], tb[0]
    return cx[fa] + v * (fb - fa) - cx[fb]


def align_all_pages(pages, inks, page_bars, cx):
    """Strip offset of every page: the shift between consecutive pages comes from
    the cursor's continuity (refined on the images); where that is unavailable or
    the images clearly disagree (a jump back for a repeat), from the best image
    match, cross-checked with the OCR'd bar numbers."""
    W = inks[0].shape[1]
    offsets, page_flags = [0], [[]]
    for p in range(1, len(pages)):
        A, B = inks[p - 1], inks[p]
        S2, _ = align_pages(A[:, ::2], B[:, ::2], min_overlap=MIN_OVERLAP // 2)   # half-res search
        S_img, c_img = _refine(A, B, 2 * S2, 3)
        flags = []
        S_cur = _cursor_shift(pages[p - 1], pages[p], cx)
        s_c, c_c = (None, float("inf"))
        if S_cur is not None and -20 <= S_cur < W - MIN_OVERLAP + 20:
            s_c, c_c = _refine(A, B, S_cur, CURSOR_SHIFT_TOL)
        if s_c is not None and c_c <= c_img + 0.05:
            S, cost = s_c, c_c
            if abs(S - S_img) > 8:
                flags.append(f"shift_img={S_img}_vs_cursor={S}(cursor used)")
        else:
            S, cost = S_img, c_img
            # cross-check with OCR: same number on both pages
            va = {r[0]: b[0] for b, r in page_bars[p - 1] if r[0] is not None and r[1] > 0.5}
            vb = {r[0]: b[0] for b, r in page_bars[p] if r[0] is not None and r[1] > 0.5}
            shared = [va[v] - vb[v] for v in set(va) & set(vb)]
            if shared:
                S_lab = float(np.median(shared))
                if abs(S_lab - S) > 8:
                    flags.append(f"shift_img={S}_vs_ocr={S_lab:.0f}(ocr used)")
                    S = int(round(S_lab))
        if cost > 0.35:
            flags.append(f"weak_alignment(cost={cost:.2f})")
        offsets.append(offsets[-1] + S)
        page_flags.append(flags)
    return offsets, page_flags


# --------------------------------------------------------------------------- main logic
def extract(song: Song, debug: bool = False) -> dict:
    vid = song.name
    video = song.video
    print(f"[{vid}] finding layout ...")
    L = find_layout(video)
    print(f"  strings y={L.strings} panel x=[{L.x0},{L.x1}) guitar rows=[0,{L.guitar_h})")

    print(f"[{vid}] pass 1: cursor + page signals ...")
    fps, cx, strength, present, bright, diff = pass1(video, L)
    n = len(cx)
    pages = find_pages(present, bright, diff)
    print(f"  {n} frames @ {fps:.3f} fps, tab visible in {present.sum()} frames, {len(pages)} pages")
    if not pages:
        raise RuntimeError("no static tab pages found")

    print(f"[{vid}] pass 2: clean page images ...")
    page_of, clean, page_ink, moving = pass2(video, L, pages, present)
    inks = [(c < DARK).astype(np.float32) for c in clean]
    by0, _ = L.band

    # barlines + OCR per page
    reader = NumberReader()
    page_bars = []
    for p, c in enumerate(clean):
        bars = detect_barlines(c, L, with_extent=True)
        reads = [reader.read(c, x, L, row_offset=by0) for x, _, _ in bars]
        page_bars.append(list(zip(bars, reads)))

    # page offsets in strip coordinates
    offsets, page_flags = align_all_pages(pages, inks, page_bars, cx)
    W = inks[0].shape[1]

    # global barlines in strip coordinates
    G: list[dict] = []
    for p, bars in enumerate(page_bars):
        for (x, xa, xb), (v, conf) in bars:
            X = x + offsets[p]
            hit = next((g for g in G if abs(g["X"] - X) <= MERGE_TOL), None)
            if hit is None:
                hit = {"X": X, "xs": [], "reads": [], "pages": [], "w": 0}
                G.append(hit)
            hit["xs"].append(X)
            hit["X"] = float(np.mean(hit["xs"]))
            hit["w"] = max(hit["w"], xb - xa + 1)
            hit["pages"].append(p)
            if v is not None:
                hit["reads"].append((v, conf))
    G.sort(key=lambda g: g["X"])
    label_barlines(G)
    final_X = None
    if G:
        g_last = G[-1]
        p_last = g_last["pages"][-1]
        if is_final_barline(clean[p_last], g_last["X"] - offsets[p_last], L):
            g_last["final"] = True
            final_X = g_last["X"]
    Xs = np.array([g["X"] for g in G])
    labels = np.array([g["label"] for g in G])
    print(f"  {len(G)} barlines, labels {labels.min()}..{labels.max()}"
          + (" (last one is the final barline)" if final_X is not None else ""))

    # per-frame strip offset
    O = np.full(n, np.nan)
    for p, (a, b) in enumerate(pages):
        O[a:b + 1] = offsets[p]
    for fi, ink in moving.items():
        nxt = np.searchsorted([a for a, _ in pages], fi)       # first page starting after fi
        if nxt == 0:
            O[fi] = offsets[0]
            continue
        if nxt >= len(pages):
            O[fi] = offsets[-1]
            continue
        pa, pb = nxt - 1, nxt
        S = offsets[pb] - offsets[pa]
        if S <= 2:
            O[fi] = offsets[pa]
            continue
        comp = np.zeros((inks[pa].shape[0], W + S), np.float32)
        comp[:, :W] = inks[pa]
        comp[:, S:S + W] = np.maximum(comp[:, S:S + W], inks[pb])
        s, _ = match_in_composite(ink, comp)
        O[fi] = offsets[pa] + s

    # cursor in strip coordinates, short dropouts interpolated
    C = cx + O
    interp = np.zeros(n, bool)
    # during a forward slide the cursor's place in the music keeps moving steadily;
    # the per-frame image match can land a whole bar off when neighbouring bars
    # look identical, so such frames take the value interpolated between clean
    # frames either side
    for p in range(1, len(pages)):
        anch = _anchors(pages[p - 1], pages[p], cx)
        if anch is None:
            continue
        fa, fb = anch[0][-1], anch[1][0]
        if np.isnan(C[fa]) or np.isnan(C[fb]) or not 0 <= C[fb] - C[fa] <= 40 * (fb - fa):
            continue                                   # a jump back (repeat): keep the match
        t = np.arange(1, fb - fa) / (fb - fa)
        expect = C[fa] + t * (C[fb] - C[fa])
        seg = C[fa + 1:fb]
        bad = ~np.isnan(seg) & (np.abs(seg - expect) > SLIDE_MISMATCH)   # hidden: filled below
        seg[bad] = expect[bad]                         # keep exact measurements, fix wrong-bar ones
        interp[fa + 1:fb] |= bad
    valid = np.where(~np.isnan(C))[0]
    for i0, i1 in zip(valid[:-1], valid[1:]):
        gap = i1 - i0 - 1
        if 0 < gap <= MAX_INTERP_GAP and present[i0:i1 + 1].all() and C[i1] - C[i0] > -40:
            t = np.arange(1, gap + 1) / (gap + 1)
            C[i0 + 1:i1] = C[i0] + t * (C[i1] - C[i0])
            interp[i0 + 1:i1] = True

    # section label per frame = label of the last barline the cursor has reached
    m = np.full(n, np.nan)
    ok = ~np.isnan(C)
    k = np.searchsorted(Xs, C[ok], side="right") - 1
    m[ok] = np.where(k >= 0, labels[np.clip(k, 0, None)], labels[0] - 1)
    if final_X is not None:
        m[ok & (C >= final_X)] = np.nan                       # past the final barline
    # median filter (removes 1-2 frame jitter at crossings)
    mf = m.copy()
    idx = np.where(~np.isnan(m))[0]
    h = MEDIAN_WIN // 2
    for j, i in enumerate(idx):
        win = idx[max(0, j - h):j + h + 1]
        win = win[np.abs(win - i) <= h]
        mf[i] = np.median(m[win])
    m = np.round(mf)

    # runs of constant label -> sections
    runs = []
    for i in np.where(~np.isnan(m))[0]:
        if runs and runs[-1]["label"] == m[i]:
            runs[-1]["b"] = int(i)
        else:
            runs.append({"label": int(m[i]), "a": int(i), "b": int(i)})
    sections, seen = [], {}
    for r_i, r in enumerate(runs):
        start = runs[r_i - 1]["b"] if r_i > 0 else r["a"]
        end = r["b"]
        flags = []
        if r_i == 0:
            flags.append("start=first_cursor_frame")
        if r_i == len(runs) - 1:
            flags.append("end=last_cursor_frame")
        if r_i > 0:
            step = r["label"] - runs[r_i - 1]["label"]
            if step < 0:
                flags.append("repeat_jump")
            elif step > 1:
                flags.append(f"skipped_{step - 1}_section(s)")
        g = next((g for g in G if g["label"] == r["label"]), None)
        if g is not None and g["flags"]:
            flags += g["flags"]
        seen[r["label"]] = seen.get(r["label"], 0) + 1
        sections.append({
            "section": r["label"], "occurrence": seen[r["label"]],
            "start_frame": int(start), "end_frame": int(end),
            "start_time": round(start / fps, 4), "end_time": round(end / fps, 4),
            "duration": round((end - start) / fps, 4), "flags": flags,
        })
    durs = np.array([s["duration"] for s in sections[1:-1]]) if len(sections) > 2 else np.array([])
    if len(durs):
        med = float(np.median(durs))
        for s in sections[1:-1]:
            if s["duration"] < 0.5 * med or s["duration"] > 2.0 * med:
                s["flags"].append("duration_outlier")

    # stitched ink canvas of the whole tab, in the same strip coordinates as the
    # barlines and the cursor track (read by extract_labels.py)
    width = int(max(offsets)) + W
    canvas = np.zeros((page_ink[0].shape[0], width), np.uint8)
    for p, ink in enumerate(page_ink):
        o = int(offsets[p])
        canvas[:, o:o + W] = np.maximum(canvas[:, o:o + W], ink)
    np.savez_compressed(song.strip, canvas=canvas,
                        canvas_y0=L.canvas_rows[0], cursor=C.astype(np.float32),
                        interp=interp, present=present, fps=fps)

    result = {
        "song": vid, "video": os.path.basename(video), "fps": fps, "n_frames": n,
        "layout": L.to_dict(), "guitar_roi": L.guitar_roi, "tab_roi": L.tab_roi,
        "n_pages": len(pages), "strip_file": os.path.basename(song.strip),
        "page_flags": {str(p): f for p, f in enumerate(page_flags) if f},
        "barlines": [{"label": int(g["label"]), "X": round(g["X"], 1), "width": int(g["w"]),
                      "ocr": [[int(v), round(c, 2)] for v, c in g["reads"]],
                      "final": bool(g.get("final", False)), "flags": g["flags"]} for g in G],
        "sections": sections,
    }
    with open(song.timestamps, "w") as f:
        json.dump(result, f, indent=1)
    with open(song.timestamps_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["section", "occurrence", "start_frame", "end_frame",
                    "start_time", "end_time", "duration", "flags"])
        for s in sections:
            w.writerow([s["section"], s["occurrence"], s["start_frame"], s["end_frame"],
                        s["start_time"], s["end_time"], s["duration"], ";".join(s["flags"])])
    n_flag = sum(1 for s in sections if [f for f in s["flags"] if "cursor_frame" not in f])
    print(f"  {len(sections)} sections -> {os.path.relpath(song.timestamps)}  ({n_flag} with flags)")

    if debug:
        ddir = song.debug_dir
        os.makedirs(ddir, exist_ok=True)
        np.savez(os.path.join(ddir, "trace.npz"), cx=cx, strength=strength, present=present,
                 bright=bright, diff=diff, O=O, C=C, interp=interp, m=m, page_of=page_of)
        draw_boundaries(video, L, sections, Xs, labels, O, C, interp, ddir, fps)
    return result


# --------------------------------------------------------------------------- debug drawing
def draw_boundaries(video, L, sections, Xs, labels, O, C, interp, ddir, fps, per_sheet=6):
    """For every section end b, show frame b (cursor before the line) and b+1 (after)."""
    want = {}
    for s in sections:
        want.setdefault(s["end_frame"], []).append(s)
    frames_needed = set(want) | {b + 1 for b in want}
    y0 = max(0, L.band[0] - 30)
    y1 = min(L.H, L.bottom + 22)
    cap = cv2.VideoCapture(video)
    crops = {}
    fi = 0
    last = max(frames_needed)
    while fi <= last:
        ok, fr = cap.read()
        if not ok:
            break
        if fi in frames_needed:
            crop = fr[y0:y1, L.x0:L.x1].copy()
            if not np.isnan(O[fi]):
                for X, lab in zip(Xs, labels):
                    x = int(round(X - O[fi]))
                    if 0 <= x < crop.shape[1]:
                        cv2.line(crop, (x, 0), (x, crop.shape[0]), (0, 170, 0), 1)
                        cv2.putText(crop, str(lab), (x + 3, 14), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.5, (0, 140, 0), 1)
                if not np.isnan(C[fi]):
                    x = int(round(C[fi] - O[fi]))
                    col = (0, 140, 255) if interp[fi] else (0, 0, 255)
                    cv2.line(crop, (x, 18), (x, crop.shape[0]), col, 2)
            crops[fi] = crop
        fi += 1
    cap.release()

    blocks = []
    for b in sorted(want):
        for s in want[b]:
            rows = []
            for f, tag in ((b, "LAST before line"), (b + 1, "next frame")):
                if f not in crops:
                    continue
                c = crops[f].copy()
                txt = (f"sec {s['section']} end | frame {f} t={f / fps:.3f}s | {tag}"
                       + (" | cursor interpolated" if interp[f] else ""))
                cv2.rectangle(c, (0, c.shape[0] - 18), (c.shape[1], c.shape[0]), (40, 40, 40), -1)
                cv2.putText(c, txt, (4, c.shape[0] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                            (255, 255, 255), 1)
                rows.append(c)
            rows.append(np.full((8, rows[0].shape[1], 3), 255, np.uint8))
            blocks.append(np.vstack(rows))
    for i in range(0, len(blocks), per_sheet):
        sheet = np.vstack(blocks[i:i + per_sheet])
        cv2.imwrite(os.path.join(ddir, f"boundaries_{i // per_sheet + 1:02d}.png"), sheet)
    print(f"  debug overlays -> {os.path.relpath(ddir)}/boundaries_*.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("songs", nargs="*", help="input/<song> folders (or song names)")
    ap.add_argument("--all", action="store_true", help="every song in input/")
    ap.add_argument("--debug", action="store_true")
    a = ap.parse_args()
    songs = all_songs() if a.all else [resolve(s) for s in a.songs]
    if not songs:
        ap.error("give input/<song> folders or --all")
    for s in songs:
        extract(s, a.debug)


if __name__ == "__main__":
    main()
