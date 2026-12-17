"""Step 4: extract the tab shown in the video as labels, one file per song.

Usage:
    python pipeline/extract_labels.py input/<song> [--tuning standard] [--capo 3] [--debug]
    python pipeline/extract_labels.py --all

Needs input/<song>/timestamps.json + strip.npz (extract_timestamps.py).
Writes output/<song>/labels.json (+ labels.jams): every clip in
input/<song>/clips/ gets an entry in "measures" with the notes played in it
(see tabtools/labelio.py for the format). With --debug also
input/<song>/debug/labels_overlay.png.

How it works
  * the timestamp extractor stitched the whole tab into one canvas and
    tracked the cursor across it, in the same coordinates as the numbered
    barlines; the glyphs on that canvas are read with templates + OCR
    (tabtools/tabread.py, from kenneth_acoustic/strip_read.py)
  * a note belongs to the measure between the barlines around it (by
    position, so it always matches the clip of that measure number)
  * its onset is the moment the cursor crosses its centre; on a repeat the
    cursor crosses it again and the note is added to that occurrence too
  * a note lasts until the next onset (the tab shows no rhythm)
  * tuning/capo come from the video description (input/<song>/info.json)
  * a glyph the templates do not know that may be a note flags its measure
    ("uncertain_glyph"); teach_glyphs.py adds such symbols to the templates
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repo folder (tabtools/, pipeline/, prediction/)

from tabtools import labelio
from tabtools.glyphs import Templates
from tabtools.guitar import parse_description, resolve_tuning
from tabtools.paths import Song, all_songs, clip_name, resolve
from tabtools.tabdetect import Layout
from tabtools.chords import to_harte
from tabtools.tabread import (DEFAULT_TEMPLATES, read_chord_box, read_chords, read_staff,
                              read_title, section_label)

PASS_BACK = 20          # px: cursor moving back further than this starts a new pass
WARN_FLAG_RATIO = 0.05  # more glyphs that may be misread notes than this -> warning
MAX_FLAG_RATIO = 0.25   # ... than this: the tab style is unknown, labels refused


def load_layout(d: dict) -> Layout:
    fields = Layout.__dataclass_fields__
    return Layout(**{k: v for k, v in d.items() if k in fields})


def load_canvas(song: Song):
    """(timestamps, strip, layout, canvas, geo, bars) of a song: the stitched tab
    (ink) with its string rows and numbered barlines (extract_timestamps.py)."""
    with open(song.timestamps) as f:
        ts = json.load(f)
    strip = np.load(song.strip)
    L = load_layout(ts["layout"])
    canvas, cy0 = strip["canvas"], int(strip["canvas_y0"])
    geo = {"lines": [s - cy0 for s in L.strings], "spacing": L.spacing}
    bars = []
    for i, b in enumerate(ts["barlines"]):
        half = b["width"] / 2
        bars.append({**b, "x": b["X"], "x0": int(round(b["X"] - half)),
                     "x1": int(round(b["X"] + half)), "kind": barline_kind(b, i == 0)})
    return ts, strip, L, canvas, geo, bars


def passes(track):
    """Split the cursor track [(t, x)] into forward passes [(xs, ts)]."""
    out, xs, ts = [], [], []
    for t, x in track:
        if xs and x < xs[-1] - PASS_BACK:
            out.append((np.array(xs), np.array(ts)))
            xs, ts = [], []
        xs.append(max(x, xs[-1]) if xs else x)         # tiny jitter backwards
        ts.append(t)
    if xs:
        out.append((np.array(xs), np.array(ts)))
    return out


def crossings(x, pss, tol):
    """Times the cursor crosses column x, one per pass covering it."""
    return [float(np.interp(x, xs, ts)) for xs, ts in pss if xs[0] - tol <= x <= xs[-1] + tol]


def barline_kind(b: dict, first: bool) -> str:
    if first:
        return "start"
    if b.get("final"):
        return "final"
    return "double" if b["width"] >= 5 else "single"


def resolve_chords(video, events, L, fps, flags):
    """Name every chord placed on the canvas from the large chord diagram box,
    read just after the cursor reaches it; the small canvas text (often
    misread at 720p: "Em" -> "Bm", "Gmaj7" -> "Gmaji7") is the fallback.
    Sets c["label"] (Harte) and c["final_text"] on each event's chord dict
    (a chord played twice in a repeat is read once per play, last one wins)."""
    cap = cv2.VideoCapture(video)
    times = sorted(t for _, t, _ in events)
    for _, t, c in sorted(events, key=lambda e: e[1]):
        later = [u for u in times if u > t + 1e-6]
        when = min(t + 0.25, (t + later[0]) / 2) if later else t + 0.25
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(when * fps)))
        ok, fr = cap.read()
        box = read_chord_box(fr, L) if ok else ""
        try:
            harte = to_harte(box)
        except ValueError:
            harte = None
        if harte is not None:
            if c["harte"] is not None and c["harte"] != harte:
                flags.append({"kind": "chord_text", "x": round(c["x"]), "canvas": c["text"],
                              "box": box, "reason": "canvas and chord box differ; box used"})
            c["label"], c["final_text"] = harte, box
        elif c["harte"] is not None:
            c["label"], c["final_text"] = c["harte"], c["text"]
        else:
            c["label"] = None
            flags.append({"kind": "chord_text", "x": round(c["x"]), "canvas": c["text"],
                          "box": box, "reason": "unreadable chord name; left out"})
    cap.release()


def read_parts(video, measures, L, fps):
    """Section name (Intro, Verse 1, ...) shown while each measure plays."""
    cap = cv2.VideoCapture(video)
    cache, names = [], []
    for m in measures:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int((m["start_frame"] + m["end_frame"]) / 2))
        ok, fr = cap.read()
        mask = section_label(fr, (L.guitar_h, L.panel_top), L.x1, L.spacing) if ok else None
        name = ""
        if mask is not None:
            for prev, prev_name in cache:
                if prev.shape == mask.shape and (prev != mask).mean() < 0.02:
                    name = prev_name
                    break
            else:
                name = read_title(mask)
                cache.append((mask, name))
        names.append(name)
    cap.release()
    # a measure without a readable label keeps the previous one
    for i in range(1, len(names)):
        names[i] = names[i] or names[i - 1]
    return names


def extract(song: Song, tuning=None, capo=None, templates_path=DEFAULT_TEMPLATES,
            debug=False) -> dict:
    vid, video = song.name, song.video
    ts, strip, L, canvas, geo, bars = load_canvas(song)
    fps = float(ts["fps"])

    # tuning / capo / title from the description saved by download.py
    info = {}
    if os.path.exists(song.info):
        with open(song.info) as f:
            info = json.load(f)
    d_tuning, d_capo = parse_description(info.get("description"))
    tuning = tuning or d_tuning or "standard"
    capo = capo if capo is not None else (d_capo if d_capo is not None else 0)
    names, open_midi = resolve_tuning(tuning)
    title = (info.get("title") or vid).split("|")[0].strip()
    print(f"[{vid}] {title}: tuning {' '.join(names)}, capo {capo}")

    # --- read the canvas
    Xs = np.array([b["x"] for b in bars])
    flags = []
    templates = Templates.load(templates_path)
    notes_x, marks_x, time_sig = read_staff(canvas, geo, bars, templates, flags)
    chords_x = read_chords(canvas, geo, flags)
    per_bar = time_sig or 4
    fret_flags = [f for f in flags if f["kind"] == "fret"]
    risky = [f for f in fret_flags if f["note_risk"]]
    count = {k: sum(m["kind"] == k for m in marks_x) for k in ("dead", "tied", "rest")}
    print(f"  canvas: {len(notes_x)} notes, {count['dead']} dead, {count['tied']} tied, "
          f"{count['rest']} rests, {len(chords_x)} chords, "
          f"time signature {per_bar}/4{'' if time_sig else ' (assumed)'}, "
          f"{len(fret_flags)} uncertain glyphs ({len(risky)} may be notes)")

    # --- measures = section clips, in playing order
    measures = []
    for i, s in enumerate(ts["sections"]):
        k = next(j for j, b in enumerate(bars) if b["label"] == s["section"])
        right = bars[k + 1] if k + 1 < len(bars) else None
        measures.append({
            "index": i, "number": s["section"], "occurrence": s["occurrence"],
            "clip": clip_name(s["section"], s["occurrence"]),
            "start_frame": s["start_frame"], "end_frame": s["end_frame"],
            "start_s": round(s["start_frame"] / fps, 4), "end_s": round(s["end_frame"] / fps, 4),
            "part": "", "barline_left": bars[k]["kind"],
            "barline_right": right["kind"] if right else "none",
            "width_px": round((right["x"] if right else canvas.shape[1]) - bars[k]["x"], 1),
            "notes": [], "marks": [], "chords": [], "flags": list(s.get("flags", [])),
            "_k": k,
        })
    by_number = {}
    for m in measures:
        by_number.setdefault(m["number"], []).append(m)

    # --- timing: cursor crossings, per pass
    C = strip["cursor"]
    valid = np.where(~np.isnan(C))[0]
    pss = passes([(i / fps, float(C[i])) for i in valid])
    tol = 0.5 * L.spacing

    def place(x, kind):
        """[(measure, t_abs)] for an object at canvas column x."""
        k = int(np.searchsorted(Xs, x, side="right")) - 1
        if k < 0 or (bars[k]["kind"] == "final"):
            return []
        number = bars[k]["label"]
        out = []
        for t in crossings(x, pss, tol):
            cands = by_number.get(number, [])
            if not cands:
                continue
            inside = [m for m in cands if m["start_s"] <= t < m["end_s"] + 1e-6]
            m = inside[0] if inside else min(cands, key=lambda m: min(abs(t - m["start_s"]),
                                                                     abs(t - m["end_s"])))
            if not inside:
                m["flags"].append(f"{kind}_onset_outside_clip({t:.3f}s)")
            out.append((m, t))
        if not out and by_number.get(number):
            flags.append({"kind": "never_played", "what": kind, "x": round(x), "measure": number})
        return out

    def rel_x(m, x):
        return round((x - bars[m["_k"]]["x"]) / m["width_px"], 4)

    onsets = []
    for n in notes_x:
        for m, t in place(n["x"], "note"):
            onsets.append((m, t, n))
    for m, t, n in onsets:
        m["notes"].append({"string": n["string"], "fret": n["fret"],
                           "midi": open_midi[n["string"]] + capo + n["fret"],
                           "t": t, "dur": None, **{k: n[k] for k in labelio.NOTE_FLAGS},
                           "x": rel_x(m, n["x"])})
    for k in marks_x:
        for m, t in place(k["x"], k["kind"]):
            m["marks"].append({**{a: v for a, v in k.items() if a != "x"}, "t": t,
                               "x": rel_x(m, k["x"])})
    chord_events = []
    for c in chords_x:
        for m, t in place(c["cx"], "chord"):
            chord_events.append((m, t, c))
    resolve_chords(video, chord_events, L, fps, flags)
    # a glyph that may be a missing / misread note marks its measure (every play of it)
    for f in risky:
        k = int(np.searchsorted(Xs, f["x"], side="right")) - 1
        for m in by_number.get(bars[k]["label"], []) if k >= 0 else []:
            m["flags"].append(f"uncertain_glyph(string {f['string']}, guess {f['label']!r})")
    for m, t, c in chord_events:
        if c["label"] is not None:
            m["chords"].append({"label": c["label"], "text": c["final_text"], "t": t,
                                "x": rel_x(m, c["x"])})

    # durations: until the next onset (any string); the last one to its measure end
    all_t = sorted({round(t, 4) for _, t, _ in onsets})
    nxt = dict(zip(all_t, all_t[1:]))
    for m in measures:
        for n in m["notes"]:
            end = nxt.get(round(n["t"], 4), m["end_s"])
            n["dur"] = round(max(end - n["t"], 0.01), 4)

    # beats: downbeat where the cursor crosses the measure's left barline
    starts = []
    for m in measures:
        tc = [t for t in crossings(bars[m["_k"]]["x"], pss, tol)
              if m["start_s"] - 0.1 <= t <= m["end_s"]]
        starts.append(tc[0] if tc else None)
    periods = [(b - a) / per_bar for a, b in zip(starts, starts[1:]) if a and b and b > a]
    beat = float(np.median(periods)) if periods else None
    if starts and starts[0] is None and len(starts) > 1 and starts[1] and beat:
        starts[0] = starts[1] - per_bar * beat         # first bar: the cursor starts inside it
    beats = []
    for i, m in enumerate(measures):
        a = starts[i] if starts[i] is not None else m["start_s"]
        b = starts[i + 1] if i + 1 < len(starts) and starts[i + 1] else m["end_s"]
        beats += [{"time_s": round(a + j * (b - a) / per_bar, 4), "position": j + 1}
                  for j in range(per_bar)
                  if a + j * (b - a) / per_bar >= 0]      # bar 1 extrapolated back past 0 s
    tempo = round(60.0 / beat, 1) if beat else None

    # song parts (section names)
    parts = read_parts(video, measures, L, fps)
    for m, p in zip(measures, parts):
        m["part"] = p
    sections = []
    for m in measures:
        if m["part"] and (not sections or sections[-1]["name"] != m["part"]):
            sections.append({"time_s": m["start_s"], "name": m["part"]})
    for i, s in enumerate(sections):
        end = sections[i + 1]["time_s"] if i + 1 < len(sections) else measures[-1]["end_s"]
        s["dur_s"] = round(end - s["time_s"], 4)

    # clip-relative times, tidy order
    for m in measures:
        del m["_k"]
        t0 = m["start_s"]
        for key in ("notes", "marks", "chords"):
            m[key].sort(key=lambda e: (e["t"], e.get("string", 0)))
            for e in m[key]:
                e["t"] = round(e["t"] - t0, 4)

    meta = {"title": title, "song": vid, "video_id": info.get("id"), "fps": fps,
            "duration_s": round(ts["n_frames"] / fps, 4), "tuning": names,
            "open_midi": open_midi, "capo": capo, "tempo_bpm": tempo,
            "time_signature": [per_bar, 4], "time_signature_read": time_sig is not None,
            "clips": {"full": f"input/{vid}/clips", "guitar": f"input/{vid}/clips_guitar",
                      "audio": f"input/{vid}/clips_audio"},     # same names, .wav
            "source": {"video": f"input/{vid}/video.mp4", "url": info.get("webpage_url"),
                       "reader": "extract_labels.py (templates: "
                                 f"{os.path.basename(templates_path)})"},
            "flags": flags}
    label = {"format": labelio.FORMAT, "version": labelio.VERSION, "meta": meta,
             "measures": measures, "beats": beats, "sections": sections}
    label.update(labelio.song_view(label))
    label = labelio.order_keys(label)

    n_glyph = len(notes_x) + len(marks_x)
    if n_glyph == 0 or len(risky) > MAX_FLAG_RATIO * n_glyph:
        raise SystemExit(f"error: {len(risky)} of ~{n_glyph} tab glyphs unreadable - this tab "
                         "style is new to the templates. Teach them first: python pipeline/teach_glyphs.py "
                         f"input/{vid}. Nothing written.")
    if len(risky) > WARN_FLAG_RATIO * n_glyph:
        print(f"  WARNING: {len(risky)} glyphs may be misread notes (their measures are flagged "
              f"'uncertain_glyph'); teach them with: python pipeline/teach_glyphs.py input/{vid}")
    jam = labelio.to_jams(label)          # validates: nothing is written if this fails
    os.makedirs(song.output_dir, exist_ok=True)
    with open(song.labels, "w") as f:
        json.dump(label, f, indent=1, ensure_ascii=False)
    jam.save(song.labels_jams)
    n_notes = sum(len(m["notes"]) for m in measures)
    print(f"  {len(measures)} measures, {n_notes} notes played, tempo {tempo} bpm, "
          f"parts: {', '.join(s['name'] for s in sections) or '-'}")
    print(f"  -> {os.path.relpath(song.labels)} (+ .jams), {len(flags)} flags")
    if debug:
        draw_overlay(canvas, geo, bars, notes_x, marks_x, chords_x, flags,
                     os.path.join(song.debug_dir, "labels_overlay.png"))
    return label


def draw_overlay(canvas, geo, bars, notes, marks, chords, flags, path, width=1400):
    """The canvas with what was read on top: green = fret, teal = grace, red = dead,
    purple = tied, grey = rest, orange = barline + number, blue = chord,
    red circle = uncertain glyph that may be a note, grey circle = other uncertain."""
    img = cv2.cvtColor(255 - canvas, cv2.COLOR_GRAY2BGR)
    lines, sp = geo["lines"], geo["spacing"]
    for b in bars:
        cv2.line(img, (int(b["x"]), int(lines[0]) - 4), (int(b["x"]), int(lines[-1]) + 4),
                 (0, 140, 255), 1)
        cv2.putText(img, str(b["label"]), (int(b["x"]) + 2, int(lines[-1] + 1.2 * sp)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 140, 255), 1, cv2.LINE_AA)
    for n in notes:
        y = int(lines[5 - n["string"]] + 0.55 * sp)
        tag = ("/" if n["slide"] else "") + ("~" if n["legato"] else "") + \
            ({"up": "/", "down": "\\"}.get(n["slide_out"], ""))
        tag = {"up": "/", "down": "\\"}.get(n["slide_in"], "") + str(n["fret"]) + tag
        cv2.putText(img, tag, (int(n["x"]) - 3, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0, 160, 160) if n["grace"] else (0, 150, 0),
                    1, cv2.LINE_AA)
    for k in marks:
        if k["kind"] == "rest":
            y, text, color = int(lines[2] + 0.55 * sp), f"r{k['value']}", (120, 120, 120)
        else:
            y = int(lines[5 - k["string"]] + 0.55 * sp)
            text = "x" if k["kind"] == "dead" else f"({k['fret']})"
            color = (0, 0, 220) if k["kind"] == "dead" else (160, 0, 160)
        cv2.putText(img, text, (int(k["x"]) - 3, y), cv2.FONT_HERSHEY_SIMPLEX, 0.32, color, 1,
                    cv2.LINE_AA)
    for c in chords:
        cv2.putText(img, c["text"], (int(c["x"]), int(lines[0] - 1.6 * sp)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 90, 0), 1, cv2.LINE_AA)
    for f in flags:
        if f.get("kind") == "fret":
            cv2.circle(img, (int(f["x"]), int(lines[5 - f["string"]])), 9,
                       (0, 0, 230) if f["note_risk"] else (150, 150, 150), 1)
    slices = [img[:, x:x + width] for x in range(0, img.shape[1], width)]
    slices[-1] = np.pad(slices[-1], ((0, 0), (0, width - slices[-1].shape[1]), (0, 0)),
                        constant_values=255)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, np.vstack([np.pad(s, ((0, 6), (0, 0), (0, 0)), constant_values=160)
                                 for s in slices]))
    print(f"  overlay -> {os.path.relpath(path)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("songs", nargs="*", help="input/<song> folders (or song names)")
    ap.add_argument("--all", action="store_true", help="every song in input/")
    ap.add_argument("--tuning", help="preset (standard, drop_d, ...) or six notes low->high, "
                                     "comma separated (default: from the description)")
    ap.add_argument("--capo", type=int, help="capo fret (default: from the description)")
    ap.add_argument("--templates", default=DEFAULT_TEMPLATES)
    ap.add_argument("--debug", action="store_true")
    a = ap.parse_args()
    songs = all_songs() if a.all else [resolve(s) for s in a.songs]
    if not songs:
        ap.error("give input/<song> folders or --all")
    for s in songs:
        extract(s, a.tuning, a.capo, a.templates, a.debug)


if __name__ == "__main__":
    main()
