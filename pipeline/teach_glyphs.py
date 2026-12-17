"""Teach the tab reader symbols it does not know yet (tabtools/templates/strip.npz).

The reader matches each glyph on the tab against labelled templates. A song
whose tab uses a symbol the templates have never seen (a rest, a slide-out,
another font) gets "uncertain glyph" flags, and measures where an uncertain
glyph may be a note are flagged in the labels. This tool turns those glyphs
into templates:

    1. python pipeline/teach_glyphs.py input/<song>
         groups the song's uncertain glyphs by shape and writes
         input/<song>/debug/glyphs/sheet.png    one row per group, in context
         input/<song>/debug/glyphs/glyphs.json  one entry per group, "label": null
    2. look at sheet.png and fill in "label" in glyphs.json:
         0-9           a fret digit
         x ( ) / \\     dead note, tied-note brackets, slide (up /, down \\)
         r4 r8 r16     a rest (quarter, eighth, sixteenth)
         -             any other symbol that is not part of a note (arrows, lines)
         null          leave the group out
    3. python pipeline/teach_glyphs.py input/<song> --apply
         adds the labelled groups to the templates; then re-run
         python pipeline/extract_labels.py input/<song>

    --ignored   in step 1, also list the symbols already read confidently as
                "-" (not a note), e.g. to teach which of them are rests. A
                group taught as anything but "-" also relabels the old "-"
                templates of the same shape.

    python pipeline/teach_glyphs.py --font-digits
         (re)adds digits 0-9 drawn in Arial (the tab font) and a "\\" (mirrored
         "/"), so frets the template videos never showed (8, 9, 10-15...) read too.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repo folder (tabtools/, pipeline/, prediction/)

from pipeline.extract_labels import load_canvas
from tabtools import glyphs as G
from tabtools.paths import resolve
from tabtools.tabread import DEFAULT_TEMPLATES, GLYPH_ON, INK_ON, read_staff

PER_GROUP = 6           # templates added per labelled group
FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"
VALID = set("0123456789x()/\\-") | {"r4", "r8", "r16", "r32"}


def glyph_dir(song):
    return os.path.join(song.debug_dir, "glyphs")


# --------------------------------------------------------------------------- 1. collect
def collect(song, templates_path, ignored=False):
    ts, strip, L, canvas, geo, bars = load_canvas(song)
    templates = G.Templates.load(templates_path)
    uncertain = []
    read_staff(canvas, geo, bars, templates, [], uncertain, collect_ignored=ignored)
    if not uncertain:
        print(f"[{song.name}] no uncertain glyphs - nothing to teach")
        return
    crops = [G.normalise(u["crop"]) for u in uncertain]
    groups = sorted(G.cluster(crops, threshold=0.85), key=len, reverse=True)
    out = glyph_dir(song)
    os.makedirs(out, exist_ok=True)
    entries, rows = [], []
    for gid, idx in enumerate(groups):
        u = uncertain[idx[0]]
        entries.append({"group": gid, "count": len(idx), "guess": u["label"],
                        "confident": u["reason"] == "ignored",
                        "score": u["score"], "may_be_note": any(uncertain[i]["note_risk"] for i in idx),
                        "label": None,
                        "where": [{"x": uncertain[i]["x"], "string": uncertain[i]["string"]}
                                  for i in idx[:5]]})
        rows.append(sheet_row(canvas, geo, gid, [uncertain[i] for i in idx], [crops[i] for i in idx]))
    with open(os.path.join(out, "glyphs.json"), "w") as f:
        json.dump({"song": song.name, "labels": "0-9 x ( ) / \\ r4 r8 r16 - or null",
                   "groups": entries}, f, indent=1)
    np.savez_compressed(os.path.join(out, "glyphs.npz"),
                        group=np.array([g for g, idx in enumerate(groups) for _ in idx]),
                        crops=np.stack([crops[i] for idx in groups for i in idx]))
    width = max(r.shape[1] for r in rows)
    sheet = np.vstack([np.pad(r, ((0, 4), (0, width - r.shape[1]), (0, 0)), constant_values=200)
                       for r in rows])
    cv2.imwrite(os.path.join(out, "sheet.png"), sheet)
    print(f"[{song.name}] {len(uncertain)} uncertain glyphs in {len(groups)} groups")
    print(f"  -> {os.path.relpath(out)}/sheet.png and glyphs.json: fill in \"label\" per group, "
          f"then run with --apply")


def sheet_row(canvas, geo, gid, items, crops, n_ctx=3, scale=2):
    """Group id + count, then up to n_ctx examples in context (red circle) and
    the normalised glyph the templates see."""
    sp, lines = geo["spacing"], geo["lines"]
    y0, y1 = max(0, int(lines[0] - 2.2 * sp)), int(lines[-1] + 1.0 * sp)
    half = int(2.5 * sp)
    tiles = []
    for u, c in list(zip(items, crops))[:n_ctx]:
        x0 = max(0, u["x"] - half)
        tile = cv2.cvtColor(255 - canvas[y0:y1, x0:x0 + 2 * half], cv2.COLOR_GRAY2BGR)
        tile = cv2.resize(tile, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        cy = int((lines[5 - u["string"]] - y0) * scale)
        cv2.circle(tile, ((u["x"] - x0) * scale, cy), int(0.6 * sp * scale), (0, 0, 230), 1)
        g = cv2.resize((255 - c * 255).astype(np.uint8), None, fx=3, fy=3,
                       interpolation=cv2.INTER_NEAREST)
        g = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        pad = np.full((tile.shape[0], g.shape[1] + 8, 3), 255, np.uint8)
        pad[:g.shape[0], 4:4 + g.shape[1]] = g[:tile.shape[0]]
        tiles += [tile, pad, np.full((tile.shape[0], 6, 3), 200, np.uint8)]
    head = np.full((tiles[0].shape[0], 190, 3), 255, np.uint8)
    u = items[0]
    guess = "read as '-'" if u["reason"] == "ignored" else f"guess {u['label']!r} {u['score']:.2f}"
    for k, text in enumerate([f"group {gid}", f"{len(items)} glyphs", guess]):
        cv2.putText(head, text, (6, 22 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (0, 0, 0) if k == 0 else (90, 90, 90), 1, cv2.LINE_AA)
    return np.hstack([head] + tiles)


# --------------------------------------------------------------------------- 2. apply
def apply(song, templates_path):
    out = glyph_dir(song)
    with open(os.path.join(out, "glyphs.json")) as f:
        entries = json.load(f)["groups"]
    data = np.load(os.path.join(out, "glyphs.npz"))
    T = G.Templates.load(templates_path)
    added = {}
    for e in entries:
        label = e.get("label")
        if label in (None, ""):
            continue
        if label not in VALID:
            raise SystemExit(f"group {e['group']}: unknown label {label!r} (use {sorted(VALID)})")
        crops = data["crops"][data["group"] == e["group"]]
        pick = np.linspace(0, len(crops) - 1, min(PER_GROUP, len(crops))).round().astype(int)
        for i in sorted(set(pick)):
            add(T, label, crops[i], f"song:{song.name}")
        added[label] = added.get(label, 0) + len(set(pick))
        if label != "-" and not label.isdigit():          # e.g. a rest the old set calls "-"
            n = relabel(T, crops, label)
            if n:
                added[f"'-' relabelled {label}"] = added.get(f"'-' relabelled {label}", 0) + n
    if not added:
        raise SystemExit("no group has a label yet - edit glyphs.json first")
    T.save(templates_path)
    print(f"[{song.name}] templates added: {added} -> {os.path.relpath(templates_path)}")
    print(f"  now re-run: python pipeline/extract_labels.py input/{song.name}")


def add(T, label, img, source):
    T.forget()
    T.data.setdefault("fret", []).append((label, img.astype(np.float32)))
    T.sources.setdefault("fret", [None] * (len(T.data["fret"]) - 1)).append(source)


def relabel(T, crops, label, min_ncc=0.9):
    """Old "-" templates that look like the taught glyphs get the new label."""
    n = 0
    for i, (lab, img) in enumerate(T.data["fret"]):
        if lab == "-" and max(G.ncc(c, img) for c in crops[:20]) >= min_ncc:
            T.data["fret"][i] = (label, img)
            n += 1
    T.forget()
    return n


def drop_source(T, prefix):
    keep = [i for i, s in enumerate(T.sources.get("fret", [])) if not (s or "").startswith(prefix)]
    T.forget()
    T.data["fret"] = [T.data["fret"][i] for i in keep]
    T.sources["fret"] = [T.sources["fret"][i] for i in keep]


# --------------------------------------------------------------------------- font digits
def font_digit(ch, height, dx=0.0, blur=0.0, line=None, cut=0):
    """A digit as it appears on the 720p canvas: Arial, `height` px tall,
    area-averaged like a video frame (dx = sub-pixel shift, blur = sigma of
    the compression blur), then the reader's ink threshold, which is stricter
    on the string line through the digit's middle (line = its offset in px
    from the middle; None = no line). cut = -1/1 drops the top/bottom row, as
    the reader's mid-string cut does to 16 px digits on 17 px string spacing."""
    from PIL import Image, ImageDraw, ImageFont
    f = ImageFont.truetype(FONT, 160)
    im = Image.new("L", (260, 260), 0)
    ImageDraw.Draw(im).text((40, 20), ch, fill=255, font=f)
    a = np.array(im, np.float32)
    ys, xs = np.where(a > 0)
    a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    s = height / a.shape[0]
    a = np.pad(a, ((0, 0), (int(round(dx / s)) + 8, 8)))
    m = cv2.resize(a, (max(1, round(a.shape[1] * s)), height), interpolation=cv2.INTER_AREA)
    if blur:
        m = cv2.GaussianBlur(m, (0, 0), blur)
    mask = m > INK_ON
    if line is not None:
        c = height // 2 + line
        mask[max(0, c - 2):c + 3] = m[max(0, c - 2):c + 3] > GLYPH_ON
    ys, xs = np.where(mask)
    out = np.where(mask, m / 255.0, 0)[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    out = out[1:] if cut < 0 else out[:-1] if cut > 0 else out
    xs = np.where(out.any(0))[0]
    return out[:, xs.min():xs.max() + 1]


def font_digits(templates_path):
    T = G.Templates.load(templates_path)
    for prefix in ("font:", "flip:"):
        drop_source(T, prefix)
    n = 0
    for ch in "0123456789":
        for h in (14, 15, 16, 17):
            for dx, blur, line, cut in ((0.0, 0.0, None, 0), (0.33, 0.0, 0, 0),
                                        (0.67, 0.0, 0, 0), (0.0, 0.6, 0, 0),
                                        (0.5, 0.6, -1, 0), (0.25, 0.9, 1, 0),
                                        (0.0, 0.0, 0, -1), (0.5, 0.6, 0, -1),
                                        (0.33, 0.0, 0, 1)):
                add(T, ch, G.normalise(font_digit(ch, h, dx, blur, line, cut).astype(np.float32)),
                    "font:Arial")
                n += 1
    slashes = [img for lab, img in T.data["fret"] if lab == "/"]
    for img in slashes:
        add(T, "\\", img[:, ::-1].copy(), "flip:/")
    T.save(templates_path)
    print(f"added {n} Arial digit templates (0-9) and {len(slashes)} '\\' (mirrored '/') "
          f"-> {os.path.relpath(templates_path)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("song", nargs="?", help="input/<song> folder (or song name)")
    ap.add_argument("--apply", action="store_true", help="add the labelled groups to the templates")
    ap.add_argument("--ignored", action="store_true",
                    help="also list symbols already read as '-' (not a note)")
    ap.add_argument("--font-digits", action="store_true", help="(re)add Arial digits 0-9 and '\\'")
    ap.add_argument("--templates", default=DEFAULT_TEMPLATES)
    a = ap.parse_args()
    if a.font_digits:
        font_digits(a.templates)
    if a.song:
        if a.apply:
            apply(resolve(a.song), a.templates)
        else:
            collect(resolve(a.song), a.templates, a.ignored)
    elif not a.font_digits:
        ap.error("give input/<song> (or --font-digits)")


if __name__ == "__main__":
    main()
