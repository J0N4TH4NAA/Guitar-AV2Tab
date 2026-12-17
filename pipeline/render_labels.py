"""Step 5: draw output/<song>/labels.json as output/<song>/labels.pdf, looking like
the tab in the video.

Usage:
    python pipeline/render_labels.py output/<song> [-o other.pdf] [--measures 9-20] [--clips] [--play-order]
    python pipeline/render_labels.py --all

Everything is drawn from the data (no screenshots), in the Guitar Pro style the
videos use: grey strings, black barlines (double / final where the video has
them), grey bar numbers, serif chord names, fret digits that break the string
line, small grace notes, x dead notes, (n) tied notes, rests, slides (between
notes, into and out of a note), tie / hammer-on arcs, the TAB clef + time signature, tempo and capo. Notes sit where they were
on screen and measures keep their on-screen widths, so the spacing matches the
video. A dark bar with the section name (Intro, Verse 1, ...) starts each part.

  --measures    only these bar numbers (e.g. 1-8,33)
  --clips       print the clip file name under each measure (input/<song>/clips/...)
  --play-order  draw measures in playing order (repeats drawn again) instead of
                once each in score order (bars played more than once get "xN")
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.patches import Arc, Circle, Rectangle  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repo folder (tabtools/, pipeline/, prediction/)
from tabtools.paths import all_songs, resolve  # noqa: E402

PAGE_W, PAGE_H = 842.0, 595.0          # A4 landscape, points
MARGIN = 36.0
SYSTEM_PX = 1250.0                     # on-screen pixels per line (about 3 bars, like the video)
SP = 10.0                              # string spacing in points
SERIF = ["Times New Roman", "Times", "DejaVu Serif"]
SANS = ["Arial", "Helvetica", "DejaVu Sans"]
INK, GREY, STRING = "#111111", "#8c8c8c", "#9a9a9a"

# vertical layout of one system, in string spacings relative to the top string
CHORD_Y = -2.1      # chord-name baseline
TEMPO_Y = -2.95
CAPO_Y = -1.1
NUMBER_Y = -0.35    # bar-number baseline
ABOVE = 3.6         # room above the top string
SYSTEM_H = 10.2     # total height of a system
HEADER_H = 1.8      # dark section bar

FRET = 1.25 * SP    # fret-digit font size (digit height ~0.9 string spacing, as on screen)
GRACE = 0.85 * SP


def parse_ranges(spec):
    if not spec:
        return None
    out = set()
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return out


def chord_display(text: str) -> str:
    """'Bbsus2' -> 'B♭sus2', 'F#m' -> 'F♯m' (as engraved in the video)."""
    out = []
    for i, ch in enumerate(text):
        prev = text[i - 1] if i else ""
        if ch in "b#" and prev in "ABCDEFG":
            ch = {"b": "♭", "#": "♯"}[ch]
        out.append(ch)
    return "".join(out)


def systems(measures, max_px):
    """Group measures into lines of about max_px on-screen pixels; a new part
    (section name) always starts a new line."""
    lines, cur, width = [], [], 0.0
    for m in measures:
        new_part = cur and m["part"] != cur[-1]["part"]
        if cur and (new_part or width + m["width_px"] > max_px):
            lines.append(cur)
            cur, width = [], 0.0
        cur.append(m)
        width += m["width_px"]
    if cur:
        lines.append(cur)
    return lines


class Page:
    def __init__(self, pdf):
        self.pdf = pdf
        self.fig = plt.figure(figsize=(PAGE_W / 72, PAGE_H / 72))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, PAGE_W)
        self.ax.set_ylim(PAGE_H, 0)
        self.ax.axis("off")

    def text(self, x, y, s, size, family=SANS, color=INK, ha="center", va="baseline",
             weight="normal", z=3):
        self.ax.text(x, y, s, fontsize=size, family=family, color=color, ha=ha, va=va,
                     weight=weight, zorder=z)

    def line(self, x0, y0, x1, y1, lw=0.6, color=INK, z=2):
        self.ax.plot([x0, x1], [y0, y1], color=color, lw=lw, solid_capstyle="butt", zorder=z)

    def knockout(self, x, y, w, h):
        """White box under a digit so it breaks the string line (as Guitar Pro does)."""
        self.ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, color="white", lw=0, zorder=1.5))

    def close(self):
        self.pdf.savefig(self.fig)
        plt.close(self.fig)


def draw_barline(pg, x, top, bottom, kind):
    if kind == "final":
        pg.line(x - 3.0, top, x - 3.0, bottom, lw=0.7)
        pg.line(x, top, x, bottom, lw=2.4)
    elif kind == "double":
        pg.line(x - 1.4, top, x - 1.4, bottom, lw=0.7)
        pg.line(x + 1.4, top, x + 1.4, bottom, lw=0.7)
    elif kind != "none":
        pg.line(x, top, x, bottom, lw=0.75)


def draw_rest(pg, x, y_top, value):
    """A rest in the lower middle of the staff, as Guitar Pro draws it: a
    zigzag for a quarter (or longer) rest, else a slanted stem with one dot
    and hook per flag (eighth = 1, sixteenth = 2, ...)."""
    if value <= 4:
        ys = [1.7, 2.35, 2.95, 3.55, 4.1]
        xs = [0.1, -0.3, 0.25, -0.25, 0.15]
        pg.ax.plot([x + a * SP for a in xs], [y_top + b * SP for b in ys], color=INK, lw=1.4,
                   solid_joinstyle="round", zorder=2)
        return
    n = {8: 1, 16: 2, 32: 3}.get(value, 1)
    top = y_top + (3.0 - 0.75 * (n - 1)) * SP
    pg.line(x + 0.38 * SP, top - 0.05 * SP, x - 0.12 * SP, y_top + 4.35 * SP, lw=1.0)
    for i in range(n):
        cy = top + 0.75 * i * SP
        sx = x + 0.38 * SP - 0.12 * (0.75 * i) * SP          # point on the stem at that height
        pg.ax.add_patch(Circle((x - 0.2 * SP, cy), 0.19 * SP, color=INK, lw=0, zorder=2))
        pg.ax.add_patch(Arc(((x - 0.2 * SP + sx) / 2, cy), sx - x + 0.2 * SP, 0.45 * SP,
                            theta1=0, theta2=180, lw=0.9, color=INK, zorder=2))


def text_w(s, size):
    return 0.56 * size * len(s)


def draw_system(pg, line, y_top, x0, width, meta, clips, first_system):
    """One line of measures; y_top = y of the top string. Returns nothing."""
    total = sum(m["width_px"] for m in line)
    scale = width / SYSTEM_PX
    if total * scale > width or total > 0.72 * SYSTEM_PX:
        scale = width / total                          # justify full lines
    line_w = total * scale
    bottom = y_top + 5 * SP
    for s in range(6):                                   # strings
        pg.line(x0, y_top + s * SP, x0 + line_w, y_top + s * SP, lw=0.45, color=STRING, z=1)
    ys = {s: y_top + (5 - s) * SP for s in range(6)}    # string 5 (high e) on top
    placed = []                                          # (note-or-mark, x, y, size)
    x = x0
    for i, m in enumerate(line):
        w = m["width_px"] * scale
        if i == 0:              # a double bar is shown at the end of the previous line
            draw_barline(pg, x, y_top, bottom, "single")
        draw_barline(pg, x + w, y_top, bottom, m["barline_right"])
        start = m["barline_left"] == "start"
        # bar number: grey, just left of the barline top (bar 1: above its first beat)
        if start:
            pg.text(x + 0.21 * w, y_top + NUMBER_Y * SP, str(m["number"]), 0.8 * SP, SERIF, GREY)
        else:
            pg.text(x - 0.5, y_top + NUMBER_Y * SP, str(m["number"]), 0.8 * SP, SERIF, GREY,
                    ha="right")
        if start:
            cx = x + 0.056 * w                           # TAB clef + time signature
            for k, ch in enumerate("TAB"):
                pg.text(cx, y_top + (0.85 + 1.65 * k) * SP, ch, 1.5 * SP, SANS, INK,
                        va="center", weight="bold")
            ts = meta.get("time_signature") or [4, 4]
            tx = x + 0.15 * w
            pg.text(tx, y_top + 1.25 * SP, str(ts[0]), 2.4 * SP, SERIF, INK, va="center",
                    weight="bold")
            pg.text(tx, y_top + 3.75 * SP, str(ts[1]), 2.4 * SP, SERIF, INK, va="center",
                    weight="bold")
            if first_system and meta.get("tempo_bpm"):
                pg.text(x + 0.27 * w, y_top + TEMPO_Y * SP, f"♩ = {meta['tempo_bpm']:.0f}",
                        1.25 * SP, SERIF + ["DejaVu Sans"], INK, ha="left", weight="bold")
            if first_system and meta.get("capo"):
                pg.text(x + 0.27 * w, y_top + CAPO_Y * SP, f"Capo. fret {meta['capo']}",
                        1.1 * SP, SERIF, INK, ha="left")
        if m.get("plays", 1) > 1:
            pg.text(x + w - 2, y_top + (CHORD_Y - 1.2) * SP, f"×{m['plays']}", 0.8 * SP,
                    SANS, GREY, ha="right")
        for c in m["chords"]:
            pg.text(x + c["x"] * w, y_top + CHORD_Y * SP, chord_display(c["text"]),
                    1.3 * SP, SERIF + ["DejaVu Serif"], INK, ha="left")
        for n in m["notes"]:
            nx, ny = x + n["x"] * w, ys[n["string"]]
            size = GRACE if n["grace"] else FRET
            s = str(n["fret"])
            pg.knockout(nx, ny, text_w(s, size) + 1.2, 0.78 * size)
            pg.text(nx, ny, s, size, SANS, INK, va="center_baseline")
            placed.append((n, nx, ny, size))
        for k in m["marks"]:
            if k["kind"] == "rest":
                draw_rest(pg, x + k["x"] * w, y_top, k.get("value", 8))
                continue
            kx, ky = x + k["x"] * w, ys[k["string"]]
            s = "X" if k["kind"] == "dead" else f"({k['fret']})"
            size = FRET * (0.9 if k["kind"] == "dead" else 1.0)
            pg.knockout(kx, ky, text_w(s, size) + 1.2, 0.78 * size)
            pg.text(kx, ky, s, size, SANS, INK, va="center_baseline")
            placed.append(({**k, "fret": k.get("fret"), "tied_mark": True}, kx, ky, size))
        if clips:
            pg.text(x + 2, bottom + 1.3 * SP, m["clip"], 0.55 * SP, SANS, GREY, ha="left")
        x += w

    # slides and arcs join a note to the next note (or tied mark) on its string,
    # possibly in the next measure of the same line
    placed.sort(key=lambda p: p[1])
    for n, nx, ny, size in placed:                       # slides into / out of one note
        half, h, d = 0.3 * size, 0.25 * SP, 0.9 * SP
        if n.get("slide_in"):                            # "/5" up into it, "\\5" down into it
            sgn = 1 if n["slide_in"] == "up" else -1
            pg.line(nx - half - 0.8 - d, ny + sgn * h, nx - half - 0.8, ny - sgn * h, lw=0.8)
        if n.get("slide_out"):                           # "5/" up out of it, "5\\" down
            sgn = 1 if n["slide_out"] == "up" else -1
            pg.line(nx + half + 0.8, ny + sgn * h, nx + half + 0.8 + d, ny - sgn * h, lw=0.8)
    for i, (n, nx, ny, size) in enumerate(placed):
        if n.get("tied_mark") or not (n.get("slide") or n.get("legato")):
            continue
        nxt = next((p for p in placed[i + 1:] if p[0]["string"] == n["string"]
                    and (n.get("tie") or not p[0].get("tied_mark"))
                    and (p[0].get("kind") != "dead")), None)
        if nxt is None:
            continue
        o, ox, oy, osz = nxt
        if n.get("slide"):
            half = 0.3 * size
            up = (o.get("fret") or 0) > n["fret"]
            a, b = nx + half + 0.8, ox - 0.3 * osz - 0.8
            if b > a:
                h = 0.25 * SP
                pg.line(a, ny + (h if up else -h), b, ny + (-h if up else h), lw=0.8)
        if n.get("legato"):
            w = ox - nx
            if w > 2:
                pg.ax.add_patch(Arc(((nx + ox) / 2, ny - 0.55 * SP), w, 0.9 * SP, theta1=180,
                                     theta2=360, lw=0.7, color=INK, zorder=2))


def render(label: dict, out_pdf: str, measures_sel=None, clips=False, play_order=False):
    meta = label["meta"]
    ms = label["measures"]
    if not play_order:            # each bar once, in score order (repeats noted as ×n)
        plays = {}
        for m in ms:
            plays[m["number"]] = plays.get(m["number"], 0) + 1
        ms = sorted((m for m in ms if m["occurrence"] == 1), key=lambda m: m["number"])
        ms = [{**m, "plays": plays[m["number"]]} for m in ms]
    if measures_sel:
        ms = [m for m in ms if m["number"] in measures_sel]
    if not ms:
        raise SystemExit("no measures to draw")
    width = PAGE_W - 2 * MARGIN
    lines = systems(ms, SYSTEM_PX)
    os.makedirs(os.path.dirname(os.path.abspath(out_pdf)), exist_ok=True)
    with PdfPages(out_pdf) as pdf:
        pg = Page(pdf)
        y = MARGIN
        pg.text(PAGE_W / 2, y + 14, meta.get("title", ""), 17, SERIF, INK, weight="bold")
        tuning = " ".join(n[:-1] for n in meta["tuning"])
        tuning = "Standard" if tuning == "E A D G B E" else tuning
        pg.text(PAGE_W - MARGIN, y + 34, f"Tuning: {tuning}", 9.5, SANS, INK, ha="right",
                weight="bold")
        if meta.get("capo"):
            pg.text(PAGE_W - MARGIN, y + 46, f"Capo: Fret {meta['capo']}", 9.5, SANS, INK,
                    ha="right", weight="bold")
        y += 50
        prev_part = None
        for i, line in enumerate(lines):
            part = line[0]["part"]
            need = SYSTEM_H * SP + (HEADER_H * SP + 4 if part != prev_part else 0)
            if y + need > PAGE_H - MARGIN:
                pg.close()
                pg = Page(pdf)
                y = MARGIN
            if part and part != prev_part:
                h = HEADER_H * SP
                pg.ax.add_patch(Rectangle((MARGIN, y), width, h, color="#262626", lw=0, zorder=1))
                pg.text(MARGIN + 7, y + h / 2, part, 1.2 * SP, SANS, "white", ha="left",
                        va="center", weight="bold")
                y += h + 2
            prev_part = part
            draw_system(pg, line, y + ABOVE * SP, MARGIN, width, meta, clips, i == 0)
            y += SYSTEM_H * SP
        pg.close()
    return len(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("songs", nargs="*", help="output/<song> folders (or song names)")
    ap.add_argument("--all", action="store_true", help="every song with labels in output/")
    ap.add_argument("-o", "--output", help="PDF path (one song only; default output/<song>/labels.pdf)")
    ap.add_argument("--measures", help="bar numbers, e.g. 1-8,33")
    ap.add_argument("--clips", action="store_true", help="print clip names under the measures")
    ap.add_argument("--play-order", action="store_true")
    a = ap.parse_args()
    songs = ([s for s in all_songs() if os.path.exists(s.labels)] if a.all
             else [resolve(s) for s in a.songs])
    if not songs:
        ap.error("give output/<song> folders or --all")
    for song in songs:
        with open(song.labels) as f:
            label = json.load(f)
        out = a.output or song.labels_pdf
        n = render(label, out, parse_ranges(a.measures), a.clips, a.play_order)
        print(f"{n} lines -> {os.path.relpath(out)}")


if __name__ == "__main__":
    main()
