"""Read the glyphs of a stitched Guitar Pro tab canvas (see extract_timestamps.py).

The canvas is an "ink" image (255 - max(B,G,R)) of the whole tab in strip
coordinates; the barlines (with their measure numbers) come from the
timestamp extractor. This module finds, on that canvas:
  * notes      fret digits on the six strings (template matching; two digits
               side by side = one fret, e.g. 12); small digits are grace notes;
               "/" "\\" slides (between two notes, or into / out of one note)
  * marks      x (dead note, no pitch), (n) (tied note, not re-struck), rests
  * chords     chord names above the staff (OCR, RapidOCR)
  * time sig.  the tall bold block at the start of the tab
and section names (Intro, Verse 1, ...) from the dark bar of a video frame.
(Adapted from kenneth_acoustic/strip_read.py and strip_capture.py.)
"""
from __future__ import annotations

import os
import re

import cv2
import numpy as np

from . import glyphs as G
from .chords import to_harte

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_TEMPLATES = os.path.join(HERE, "templates", "strip.npz")

INK_ON = 110          # ink above this is print (staff lines ~70-90, digits ~240)
GLYPH_ON = 195        # on the staff lines, only ink darker than the line itself
TIME_SIG_H = 1.1      # time-signature digits are taller than this x spacing (fret digits ~0.9)
MIN_SCORE = 0.75      # glyphs matching worse than this are flagged
MIN_MARGIN = 0.05     # ... or this close to a different character
GRACE_H = 0.8         # digits shorter than this x spacing are small (grace) notes
CHORD_GAP = 0.6       # x spacing: wider gaps between chord-name glyphs separate names


# --------------------------------------------------------------------------- segmentation
def _components(mask, min_area=4):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if a >= min_area:
            out.append((x, y, w, h, lab[y:y + h, x:x + w] == i))
    return out


def staff_glyphs(ink, geo, bars, split_lines=True):
    """Glyph components on the staff: dict(x, y, w, h, cx, line, on_line, crop).

    split_lines: cut the mask on the row midway between neighbouring strings.
    A fret digit never crosses it, but at 720p stacked digits (a "2" over a
    "0") nearly touch and would merge into one blob. Off for the time
    signature, a tall block spanning the staff."""
    sp, lines = geo["spacing"], geo["lines"]
    mask = ink > INK_ON
    # drop the staff lines but keep glyph strokes that cross them; a thin stroke
    # lying along a line can drop out and cut a digit in two, so close short
    # vertical gaps (kernel scaled from the 5 px used at 1080p)
    k = max(3, int(round(5 * sp / 26.6)) | 1)
    vclose = np.ones((k, 1), np.uint8)
    for y in lines:
        y = int(round(y))
        mask[y - 2:y + 3] = ink[y - 2:y + 3] > GLYPH_ON
        band = mask[y - 5:y + 6].astype(np.uint8)
        mask[y - 5:y + 6] = cv2.morphologyEx(band, cv2.MORPH_CLOSE, vclose).astype(bool)
    if split_lines:
        for a, b in zip(lines, lines[1:]):
            mask[int(round((a + b) / 2))] = False
    for b in bars:
        mask[:, max(0, b["x0"] - 1):b["x1"] + 2] = False
    top, bottom = int(lines[0] - 0.6 * sp), int(lines[-1] + 0.6 * sp)
    out = []
    for x, y, w, h, m in _components(mask[top:bottom]):
        y += top
        cy = y + h / 2
        s = int(np.argmin([abs(cy - ly) for ly in lines]))
        crop = np.where(m, ink[y:y + h, x:x + w] / 255.0, 0).astype(np.float32)
        out.append({"x": int(x), "y": int(y), "w": int(w), "h": int(h), "cx": x + w / 2,
                    "line": s, "on_line": abs(cy - lines[s]) < 0.4 * sp, "crop": crop})
    return out


def words(glyphs, gap):
    """Group glyphs left to right into words (gap in px)."""
    out = []
    for g in sorted(glyphs, key=lambda g: g["x"]):
        if out and g["x"] - (out[-1][-1]["x"] + out[-1][-1]["w"]) <= gap:
            out[-1].append(g)
        else:
            out.append([g])
    return out


# --------------------------------------------------------------------------- staff
ACCEPT_DIGIT = 0.70   # an uncertain glyph whose best guess is a digit this good is kept (flagged)
SLASHES = {"/": "up", "\\": "down"}     # slide marks and the pitch direction they show


def rest_value(label) -> int | None:
    """Template labels "r4", "r8", "r16" are rests (quarter, eighth, ...)."""
    if label and label[0] == "r" and label[1:].isdigit():
        return int(label[1:])
    return None


def classify(templates, crop, flags, where, uncertain=None):
    """Label of a staff glyph (template labels: digits, x, ( ), / \\, rN rests,
    "-" anything else that is not part of a note).

    Uncertain glyphs are flagged; a fairly good digit guess is still used, a
    slash guess stays a slash, any other non-digit guess becomes "-" (ignored),
    and the rest is None (skipped). note_risk = the glyph may be a note that is
    now missing or misread (an unknown symbol that is not a note does no harm).
    `uncertain` (a list) also collects the crops, for teach_glyphs.py."""
    label, score, margin = templates.classify("fret", G.normalise(crop))
    if label is not None and score >= MIN_SCORE and margin >= MIN_MARGIN:
        return label
    use = None
    if label is not None and label.isdigit() and score >= ACCEPT_DIGIT:
        use = label
    elif label is not None and not label.isdigit() and label not in ("x", "(", ")"):
        use = label if label in SLASHES else "-"
    flag = {"kind": "fret", **where, "label": label, "score": round(score, 3),
            "margin": round(margin, 3), "note_risk": use is None or use.isdigit(),
            "reason": "uncertain glyph" + (f", used as {use!r}" if use else ", skipped")}
    flags.append(flag)
    if uncertain is not None:
        uncertain.append({**flag, "crop": crop})
    return use


def split_digits(g, templates, sp):
    """A two-digit fret (10, 12, ...) whose digits touch and form one blob: cut
    it at one of its thinnest middle columns into two confident digits of the
    same height."""
    crop = g["crop"]
    h, w = crop.shape
    if w < 0.8 * sp or not (0.6 * sp <= h <= 1.05 * sp):
        return None
    col = crop.sum(0)
    for c in sorted(range(int(0.3 * w), int(0.7 * w) + 1), key=lambda c: col[c])[:3]:
        parts = []
        for off, sub in ((0, crop[:, :c]), (c, crop[:, c:])):
            cols, rows = np.where(sub.any(0))[0], np.where(sub.any(1))[0]
            if len(cols) < 2 or len(rows) < 0.85 * h:
                break
            sub = sub[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
            label, score, margin = templates.classify("fret", G.normalise(sub))
            if not (label and label.isdigit() and score >= MIN_SCORE and margin >= MIN_MARGIN):
                break
            x = g["x"] + off + int(cols[0])
            parts.append({**g, "label": label, "x": x, "y": g["y"] + int(rows[0]),
                          "w": sub.shape[1], "h": sub.shape[0], "cx": x + sub.shape[1] / 2,
                          "crop": sub})
        else:
            return parts
    return None


def read_time_sig(glyphs, geo, bars, templates):
    """(numerator, clef_end): the time signature at the start of the tab (its two
    bold digits touch: one tall block spanning the staff; numerator = its top
    half), or None; clef_end = x right of the TAB clef + time signature, where
    the notes begin (glyphs left of it are not notes)."""
    sp = geo["spacing"]
    start = bars[0]["x"] if bars else 0.0
    first = bars[1]["x"] if len(bars) > 1 else float("inf")
    for g in sorted(glyphs, key=lambda g: g["x"]):
        if g["x"] < first and g["h"] > TIME_SIG_H * 2 * sp and 0.6 * sp < g["w"] < 1.6 * sp:
            top = g["crop"][:g["h"] // 2]
            label, score, _ = templates.classify("fret", G.normalise(top))
            if label and label.isdigit() and score > 0.5:
                return int(label), g["x"] + g["w"] + 0.3 * sp
    return None, start + 3.0 * sp


SLIDE_REACH = 1.2     # x spacing: a slash this close to a note belongs to it
DIGIT_GAP = 0.45      # x spacing: digits this close are one fret ("11": ~0.37)


def read_staff(ink, geo, bars, templates, flags, uncertain=None, collect_ignored=False):
    """Notes and marks on the staff.

    notes: dict(x, string, fret, grace, slide, slide_in, slide_out, legato, tie)
           slide     = a "/" or "\\" joins it to the next note on its string
           slide_in  = "up"/"down": "/5" or "\\5", slide into the note from below/above
           slide_out = "up"/"down": "5/" or "5\\", slide out of it with no target note
           legato    = an arc (hammer-on / pull-off / tie) joins it to the next note
           tie       = that next note is a tied "(n)" (held, not struck again)
    marks: dict(kind="dead"|"tied", x, string[, fret]) or dict(kind="rest", x, value)
           (value 4 = quarter rest, 8 = eighth, ...)
    uncertain: optional list collecting the uncertain glyph crops (teach_glyphs.py);
           collect_ignored adds the glyphs confidently read as "-" (not a note)
    """
    sp = geo["spacing"]
    whole = staff_glyphs(ink, geo, bars, split_lines=False)
    time_sig, clef_end = read_time_sig(whole, geo, bars, templates)
    found = [g for g in staff_glyphs(ink, geo, bars)
             if g["on_line"] and g["cx"] > clef_end]     # off-line: bar-number tails
    glyphs = []
    for g in found:
        label, score, margin = templates.classify("fret", G.normalise(g["crop"]))
        confident = score >= MIN_SCORE and margin >= MIN_MARGIN
        if not (label and (label.isdigit() or label in ("(", ")") or rest_value(label))
                and confident) and g["w"] >= 0.8 * sp:
            split = split_digits(g, templates, sp)       # 10, 12, ... as one blob
            if split:
                glyphs += split
                continue
        if not (label and label.isdigit() and score >= MIN_SCORE) and label not in ("(", ")") \
                and g["w"] >= 0.9 * sp and g["h"] >= 0.75 * sp:
            peeled = peel_digit(g, templates, sp)
            if peeled:
                g.update(peeled)
                glyphs.append(g)
                continue
        where = {"x": round(g["cx"]), "string": 5 - g["line"]}
        n_flags = len(flags)
        g["label"] = classify(templates, g["crop"], flags, where, uncertain)
        if collect_ignored and uncertain is not None and g["label"] == "-" \
                and len(flags) == n_flags:                  # confidently "not a note"
            uncertain.append({**where, "label": "-", "score": round(score, 3),
                              "note_risk": False, "reason": "ignored", "crop": g["crop"]})
        glyphs.append(g)
    notes, marks = [], []
    for line in range(6):
        string = 5 - line
        row = [g for g in glyphs if g["line"] == line and g["label"] is not None
               and (g["label"].isdigit() or g["label"] in ("x", "(", ")"))]
        for word in words(row, DIGIT_GAP * sp):
            labels = [g["label"] for g in word]
            tied = "(" in labels or ")" in labels
            run = []
            for g in word + [None]:
                if g is not None and g["label"].isdigit() and (
                        not run or (abs(g["h"] - run[-1]["h"]) <= 2
                                    and g["x"] - run[-1]["x"] - run[-1]["w"] <= DIGIT_GAP * sp)):
                    run.append(g)
                    continue
                if run:
                    x0, x1 = run[0]["x"], run[-1]["x"] + run[-1]["w"]
                    fret = int("".join(r["label"] for r in run))
                    if tied:
                        marks.append({"kind": "tied", "x": (x0 + x1) / 2, "string": string,
                                      "fret": fret})
                    else:
                        h = max(r["h"] for r in run)
                        notes.append({"x": (x0 + x1) / 2, "string": string, "fret": fret,
                                      "grace": bool(h < GRACE_H * sp), "slide": False,
                                      "slide_in": None, "slide_out": None, "_x0": x0, "_x1": x1})
                    run = []
                if g is not None and g["label"].isdigit():     # did not join: a new fret
                    run = [g]
                elif g is not None and g["label"] == "x":
                    marks.append({"kind": "dead", "x": float(g["cx"]), "string": string})
    # slides: a slash between two notes on a string joins them; next to one note
    # only, it slides into (before) or out of (after) that note
    for g in glyphs:
        if g["label"] not in SLASHES:
            continue
        string, gx0, gx1 = 5 - g["line"], g["x"], g["x"] + g["w"]
        on = [n for n in notes if n["string"] == string]
        left = max((n for n in on if n["_x1"] <= gx0 + 2 and gx0 - n["_x1"] <= SLIDE_REACH * sp),
                   key=lambda n: n["_x1"], default=None)
        right = min((n for n in on if n["_x0"] >= gx1 - 2 and n["_x0"] - gx1 <= SLIDE_REACH * sp),
                    key=lambda n: n["_x0"], default=None)
        if left and right:
            left["slide"] = True
        elif left:
            left["slide_out"] = SLASHES[g["label"]]
        elif right:
            right["slide_in"] = SLASHES[g["label"]]
    for n in notes:
        del n["_x0"], n["_x1"]
    # rests: a rest is cut into pieces at the mid-string rows; pieces that
    # overlap in x are one rest
    pieces = sorted((g for g in glyphs if rest_value(g["label"])), key=lambda g: g["x"])
    for g in pieces:
        last = marks[-1] if marks and marks[-1]["kind"] == "rest" else None
        if last and g["x"] <= last["_x1"]:
            last["_x1"] = max(last["_x1"], g["x"] + g["w"])
            continue
        marks.append({"kind": "rest", "x": 0.0, "value": rest_value(g["label"]),
                      "_x0": g["x"], "_x1": g["x"] + g["w"]})
    for k in marks:
        if k["kind"] == "rest":
            k["x"] = (k.pop("_x0") + k.pop("_x1")) / 2
    link_arcs(arc_glyphs(ink, geo, bars), notes, marks, geo, clef_end)
    link_arcs_between(ink, glyphs, notes, marks, geo)
    return notes, marks, time_sig


ARC_INK = 160         # arcs are black; grey bar numbers (~150) are not arcs


def link_arcs_between(ink, glyphs, notes, marks, geo):
    """Arcs that touch a digit (common at 720p) are part of the digit's blob, so
    also test each pair of neighbouring notes on a string: an arc is a dark
    stroke spanning most of the gap just above the string, once the glyphs
    themselves are masked out."""
    sp, lines = geo["spacing"], geo["lines"]
    dark = ink > ARC_INK
    for g in glyphs:                       # mask the digits, x's and brackets
        if g.get("label") not in (None, "-", "/", "\\"):
            dark[g["y"]:g["y"] + g["h"], g["x"]:g["x"] + g["w"]] = False
    tied = [k for k in marks if k["kind"] == "tied"]
    for s in range(6):
        ly = lines[5 - s]
        row = sorted([n for n in notes if n["string"] == s] +
                     [k for k in tied if k["string"] == s], key=lambda n: n["x"])
        for a, b in zip(row, row[1:]):
            if "kind" in a or a["legato"] or not (0.8 * sp <= b["x"] - a["x"] <= 5 * sp):
                continue
            y0, y1 = max(0, int(ly - 1.45 * sp)), int(ly - 0.45 * sp)
            x0, x1 = int(a["x"] + 0.15 * sp), int(b["x"] - 0.15 * sp)
            if x1 - x0 < 4:
                continue
            region = dark[y0:y1, x0:x1]
            if region.any(axis=0).mean() >= 0.75 and region.sum(axis=0).max() <= 0.35 * sp:
                a["legato"] = True
                a["tie"] = "kind" in b


def arc_glyphs(ink, geo, bars):
    """Thin components from ~1.6 spacings above the top string to below the
    bottom one, with the string lines removed (arcs sit above their notes)."""
    sp, lines = geo["spacing"], geo["lines"]
    top, bottom = max(0, int(lines[0] - 1.6 * sp)), int(lines[-1] + 0.8 * sp)
    mask = ink > INK_ON
    for y in lines:
        y = int(round(y))
        mask[y - 1:y + 2] = ink[y - 1:y + 2] > GLYPH_ON
    for b in bars:
        mask[:, max(0, b["x0"] - 1):b["x1"] + 2] = False
    out = []
    for x, y, w, h, m in _components(mask[top:bottom]):
        if w < 0.9 * sp or h > 0.6 * sp:
            continue
        out.append({"x": int(x), "y": int(y + top), "w": int(w), "h": int(h),
                    "cx": x + w / 2, "crop": m.astype(np.float32)})
    return out


def _is_arc(g) -> bool:
    """A thin arch (⌒) or smile (‿): the middle is higher (lower) than both ends."""
    m = g["crop"] > 0
    cols = [c for c in range(m.shape[1]) if m[:, c].any()]
    if len(cols) < 6:
        return False
    tops = np.array([np.argmax(m[:, c]) for c in cols], float)
    bots = np.array([m.shape[0] - 1 - np.argmax(m[::-1, c]) for c in cols], float)
    q = max(1, len(cols) // 5)
    mid = slice(2 * q, len(cols) - 2 * q)
    arch = tops[mid].mean() < min(tops[:q].mean(), tops[-q:].mean()) - 0.8
    smile = bots[mid].mean() > max(bots[:q].mean(), bots[-q:].mean()) + 0.8
    return bool(arch or smile)


def link_arcs(all_glyphs, notes, marks, geo, clef_end):
    """Tie / hammer-on / pull-off arcs: an arc joining two notes on one string
    sets legato=True on the first note (tie=True if the second is a tied note)."""
    sp, lines = geo["spacing"], geo["lines"]
    for n in notes:
        n.setdefault("legato", False)
        n.setdefault("tie", False)
    tied = [k for k in marks if k["kind"] == "tied"]
    for g in all_glyphs:
        if g["cx"] <= clef_end or g["w"] < 0.9 * sp or g["h"] > 0.6 * sp or g["h"] < 2:
            continue
        if not _is_arc(g):
            continue
        cy, x0, x1 = g["y"] + g["h"] / 2, g["x"], g["x"] + g["w"]
        best = None
        for li, ly in enumerate(lines):
            if abs(ly - cy) > 1.6 * sp:
                continue
            s = 5 - li
            for a in (n for n in notes if n["string"] == s and abs(n["x"] - x0) <= 0.8 * sp):
                for b in (o for o in notes + tied if o["string"] == s and o["x"] > a["x"]
                          and abs(o["x"] - x1) <= 0.8 * sp):
                    d = abs(a["x"] - x0) + abs(b["x"] - x1)
                    if best is None or d < best[0]:
                        best = (d, a, b)
        if best:
            _, a, b = best
            a["legato"] = True
            if b in tied:
                a["tie"] = True


def peel_digit(g, templates, sp):
    """A digit merged with a mark touching it (an arpeggio squiggle, a tie arc):
    try a digit-wide window at the right, then the left end of the blob."""
    w = int(round(0.68 * sp))
    crop = g["crop"]
    for x0 in (crop.shape[1] - w, 0):
        sub = crop[:, x0:x0 + w]
        cols = np.where(sub.any(0))[0]
        rows = np.where(sub.any(1))[0]
        if len(cols) == 0 or len(rows) == 0:
            continue
        sub = sub[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
        label, score, margin = templates.classify("fret", G.normalise(sub))
        if label and label.isdigit() and score >= MIN_SCORE and margin >= MIN_MARGIN:
            x = g["x"] + x0 + int(cols[0])
            return {"label": label, "x": x, "w": int(cols[-1] - cols[0] + 1),
                    "h": int(rows[-1] - rows[0] + 1), "cx": x + (cols[-1] - cols[0] + 1) / 2}
    return None


# --------------------------------------------------------------------------- OCR (chords, sections)
_OCR = None


def ocr_line(gray):
    """Text of one line of dark-on-light print (RapidOCR recogniser only)."""
    global _OCR
    if _OCR is None:
        import logging
        from rapidocr_onnxruntime import RapidOCR
        logging.getLogger("RapidOCR").setLevel(logging.ERROR)
        _OCR = RapidOCR()
    img = cv2.copyMakeBorder(gray, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=255)
    img = cv2.resize(img, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    res, _ = _OCR(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), use_det=False, use_cls=False)
    return (res[0][0] if res else "").strip()


CHORD_START = re.compile(r"^[A-G]")


def clean_chord(text):
    """OCR chord text -> chord symbol: flat sign, stray spaces, and a dropped slash
    ("AmD" -> "Am/D": a capital A-G after the root can only be a bass note)."""
    text = text.replace("♭", "b").replace("♯", "#").replace(" ", "")
    if "/" not in text:
        m = re.match(r"^([A-G][#b]?[^A-G]*)([A-G][#b]?)$", text)
        if m and len(text) > len(m.group(2)):
            text = f"{m.group(1)}/{m.group(2)}"
    return text




def chordlike(text: str) -> bool:
    """Could this OCR text be a (misread) chord name? "Eim", "Gmaji7" yes;
    "Capofret3" (the capo note over bar 1) no."""
    if not CHORD_START.match(text) or len(text) > 10:
        return False
    # letters of the chord words (maj min sus add dim aug) + common OCR noise (i j l r)
    return re.sub(r"[A-G#♭♯M0-9/()+,abdgijlmnrsu]", "", text) == ""


def clean_box_text(text: str) -> str:
    """Chord-box OCR -> chord symbol (drops the box border read as | or -)."""
    return clean_chord(re.sub(r"[^A-Za-z0-9#♭♯/()+,]", "", text))


def read_chord_box(frame, L) -> str:
    """The large chord name at the top of the chord diagram box (right of the tab)."""
    sp = L.spacing
    y0, y1 = int(L.guitar_h + 0.5 * sp), int(L.guitar_h + 3.5 * sp)
    x0, x1 = int(L.x1 + 0.6 * sp), int(L.W - 0.6 * sp)
    gray = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    return clean_box_text(ocr_line(gray))


def read_chords(ink, geo, flags):
    """Chord names above the staff: dict(x, cx, text, harte). harte is None for
    a chord-like word whose spelling does not parse (resolved later from the
    chord box)."""
    sp, l0 = geo["spacing"], geo["lines"][0]
    y1 = int(l0 - 1.4 * sp)                  # bar numbers sit lower, near the staff
    comps = []
    for x, y, w, h, m in _components(ink[:y1] > INK_ON):
        comps.append({"x": int(x), "y": int(y), "w": int(w), "h": int(h)})
    out = []
    for word in words(comps, CHORD_GAP * sp):
        x0 = min(g["x"] for g in word)
        x1 = max(g["x"] + g["w"] for g in word)
        y0 = min(g["y"] for g in word)
        yb = max(g["y"] + g["h"] for g in word)
        raw = ocr_line(255 - ink[y0:yb, x0:x1])
        if not CHORD_START.match(raw):
            continue          # rests, ties, the tempo mark: not chord names
        text = clean_chord(raw)
        # chord names are centred over their beat: cx places them in time
        item = {"x": float(x0), "cx": (x0 + x1) / 2, "text": text, "harte": None}
        try:
            item["harte"] = to_harte(text)
        except ValueError:
            if not chordlike(text):
                continue          # "Capo fret 3" sits in the same band over bar 1
        out.append(item)
    return out


def section_label(frame, label_box, right, spacing):
    """Binary crop of the section name: the first cluster of white text in the
    dark bar, separated from the lyrics by a wide gap. None if empty."""
    y0, y1 = label_box
    bar = frame[y0:y1, :right]
    white = (bar.min(axis=2) > 200).astype(np.uint8)
    cols = np.where(white.any(0))[0]
    if len(cols) == 0:
        return None
    gap = int(1.5 * spacing)
    end = cols[0]
    for x in cols[1:]:
        if x - end > gap:
            break
        end = x
    if end - cols[0] < 5:
        return None
    return white[:, max(cols[0] - 2, 0):end + 3]


def read_title(mask):
    """Section name from a label crop (white text on the dark bar, as a mask)."""
    text = ocr_line(np.where(mask, 0, 255).astype(np.uint8))
    return re.sub(r"\s+[Il|]$", " 1", text).strip()     # "Verse I" -> "Verse 1"
