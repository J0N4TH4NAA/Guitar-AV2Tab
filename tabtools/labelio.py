"""Label file (JSON, one per video) <-> JAMS, lossless in both directions.

JSON layout (output/<song>/labels.json, format "kenneth-tab", version 1):

  meta      title, video_id, fps, duration_s, tuning (low->high), open_midi,
            capo, tempo_bpm, time_signature, source, flags
  measures  one entry per section clip, in playing order:
              index, number (bar number printed in the video), occurrence,
              clip (input/<song>/clips[_guitar]/<clip>), start_frame/end_frame, start_s/end_s,
              part (Intro, Verse 1, ...), barline_left/right, width_px,
              notes  [{string, fret, midi, t, dur, grace, slide, slide_in,
                       slide_out, legato, tie, x}]
              marks  [{kind: dead|tied, string, (fret), t, x}] and
                     [{kind: rest, value (4 quarter, 8 eighth, ...), t, x}]
              chords [{label (Harte), text, t, x}]
            t  = seconds from the clip start; x = position across the
            measure on screen (0 = left barline, 1 = right barline);
            string 0 = low E ... 5 = high e; fret is relative to the capo.
            grace = small (grace) note; slide = "/" or "\\" to the next note on
            the string; slide_in / slide_out = "up"|"down"|null, a slide into
            the note ("/5", "\\5") or out of it ("5/", "5\\") with no other note;
            legato = arc (hammer-on/pull-off/tie) to the next note;
            tie = that next note is a tied (n), held rather than struck.
  notes / marks / chords / beats / sections
            the same events on the song timeline (video seconds), for
            whole-song use; notes carry "measure" = index into measures.

JAMS layout follows GuitarSet (and kenneth_acoustic/jams_io.py): six
`note_midi` annotations (data_source "0".."5"), `beat`, `tempo`, `chord`,
`segment_open`. What JAMS has no field for (tuning, capo, the measure table,
per-note grace/slide/legato/tie/x/measure, dead/tied/rest marks) lives in sandboxes.
"""
from __future__ import annotations

import copy

NOTE_FLAGS = ("grace", "slide", "slide_in", "slide_out", "legato", "tie")


def note_flags(n: dict) -> dict:
    """The NOTE_FLAGS of a note (files written before slide_in/out existed lack them)."""
    return {k: n.get(k) for k in NOTE_FLAGS}

FORMAT = "kenneth-tab"
VERSION = 1


def song_view(label: dict) -> dict:
    """Song-timeline lists (notes, marks, chords) rebuilt from the measures."""
    notes, marks, chords = [], [], []
    for m in label["measures"]:
        t0 = m["start_s"]
        for n in m["notes"]:
            notes.append({"string": n["string"], "fret": n["fret"], "midi": n["midi"],
                          "start_s": round(t0 + n["t"], 4), "dur_s": n["dur"],
                          **note_flags(n), "measure": m["index"]})
        for k in m["marks"]:
            marks.append({**{key: v for key, v in k.items() if key not in ("t", "x")},
                          "start_s": round(t0 + k["t"], 4), "measure": m["index"]})
        for c in m["chords"]:
            chords.append({"time_s": round(t0 + c["t"], 4), "label": c["label"],
                           "measure": m["index"]})
    notes.sort(key=lambda n: (n["start_s"], n["string"]))
    marks.sort(key=lambda n: (n["start_s"], n.get("string", -1)))
    chords.sort(key=lambda c: c["time_s"])
    end = label["meta"]["duration_s"]
    for i, c in enumerate(chords):
        c["dur_s"] = round((chords[i + 1]["time_s"] if i + 1 < len(chords) else end) - c["time_s"], 4)
    return {"notes": notes, "marks": marks, "chords": chords}


def to_jams(label: dict):
    import jams
    meta = label["meta"]
    dur = float(meta["duration_s"])
    jam = jams.JAMS()
    jam.file_metadata.duration = dur
    jam.file_metadata.title = meta.get("title", "")
    measures = []
    for m in label["measures"]:
        measures.append({k: v for k, v in m.items() if k not in ("notes", "marks", "chords")}
                        | {"chords": [{"text": c["text"], "x": c["x"]} for c in m["chords"]],
                           "note_x": [n["x"] for n in m["notes"]],
                           "marks": m["marks"]})
    jam.sandbox.gtab = {"format": FORMAT, "version": VERSION,
                        "meta": {k: v for k, v in meta.items() if k not in ("title", "duration_s")},
                        "measures": measures}
    # notes: one note_midi annotation per string, in measure order
    per_string = {s: [] for s in range(6)}
    for m in label["measures"]:
        for i, n in enumerate(m["notes"]):
            per_string[n["string"]].append((m, i, n))
    for s in range(6):
        ann = jams.Annotation(namespace="note_midi", duration=dur)
        ann.annotation_metadata.data_source = str(s)
        extra = []
        for m, i, n in sorted(per_string[s], key=lambda e: e[0]["start_s"] + e[2]["t"]):
            ann.append(time=m["start_s"] + n["t"], duration=n["dur"], value=float(n["midi"]),
                       confidence=None)
            extra.append({"measure": m["index"], "i": i, "fret": n["fret"], "t": n["t"],
                          **note_flags(n)})
        ann.sandbox.notes = extra
        jam.annotations.append(ann)
    for namespace, items in (("beat", label["beats"]), ("chord", label["chords"]),
                             ("segment_open", label["sections"])):
        if not items:
            continue
        ann = jams.Annotation(namespace=namespace, duration=dur)
        for it in items:
            if namespace == "beat":
                ann.append(time=it["time_s"], duration=0.0, value=int(it["position"]), confidence=None)
            elif namespace == "chord":
                ann.append(time=it["time_s"], duration=it["dur_s"], value=it["label"], confidence=None)
            else:
                ann.append(time=it["time_s"], duration=it["dur_s"], value=it["name"], confidence=None)
        jam.annotations.append(ann)
    if meta.get("tempo_bpm"):
        ann = jams.Annotation(namespace="tempo", duration=dur)
        ann.append(time=0.0, duration=dur, value=float(meta["tempo_bpm"]), confidence=1.0)
        jam.annotations.append(ann)
    jam.validate()
    return jam


def from_jams(jam) -> dict:
    gt = jam.sandbox.gtab
    meta = {"title": jam.file_metadata.title, "duration_s": jam.file_metadata.duration,
            **copy.deepcopy(gt["meta"])}
    measures = []
    for mt in gt["measures"]:
        m = {k: copy.deepcopy(v) for k, v in mt.items() if k not in ("chords", "note_x", "marks")}
        m["notes"] = [None] * len(mt["note_x"])
        m["marks"] = copy.deepcopy(mt["marks"])
        m["chords"] = []
        measures.append((m, mt))
    by_index = {m["index"]: (m, mt) for m, mt in measures}
    for ann in jam.search(namespace="note_midi"):
        s = int(ann.annotation_metadata.data_source)
        for obs, ex in zip(ann.data, ann.sandbox.notes):
            m, mt = by_index[ex["measure"]]
            m["notes"][ex["i"]] = {"string": s, "fret": ex["fret"], "midi": int(round(obs.value)),
                                   "t": ex["t"], "dur": obs.duration,
                                   **note_flags(ex),
                                   "x": mt["note_x"][ex["i"]]}
    chord_ann = jam.search(namespace="chord")
    chord_obs = list(chord_ann[0].data) if chord_ann else []
    # the chord annotation is in time order: measures by start, chords by t within
    pairs = [(m, c) for m, mt in sorted(measures, key=lambda e: e[0]["start_s"])
             for c in mt["chords"]]
    for (m, c), obs in zip(pairs, chord_obs):
        m["chords"].append({"label": obs.value, "text": c["text"],
                            "t": round(obs.time - m["start_s"], 4), "x": c["x"]})
    label = {"format": FORMAT, "version": VERSION, "meta": meta,
             "measures": [m for m, _ in measures]}
    beats = jam.search(namespace="beat")
    label["beats"] = [{"time_s": o.time, "position": int(o.value)} for o in beats[0].data] if beats else []
    sec = jam.search(namespace="segment_open")
    label["sections"] = [{"time_s": o.time, "dur_s": o.duration, "name": o.value}
                         for o in sec[0].data] if sec else []
    label.update(song_view(label))
    return order_keys(label)


def order_keys(label: dict) -> dict:
    keys = ["format", "version", "meta", "measures", "notes", "marks", "chords", "beats", "sections"]
    return {k: label[k] for k in keys if k in label}
