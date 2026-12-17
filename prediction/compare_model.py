"""Compare a prediction with the labels: output/<song>/labels.json vs predicted/<result>/<song>/labels.json.

Usage (model.py runs this itself):
    python prediction/compare_model.py <result> <song> [<song> ...]      e.g. guitar_gaps_dp attention_charlie_puth
    python prediction/compare_model.py <result> --all

-> predicted/<result>/<song>/compare.html   numbers, both tabs side by side, bar by bar
   predicted/<result>/<song>/summary.json
   predicted/compare_<song>.html            the labels vs every prediction for the song
   predicted/index.html                     every result x song in one table

Both files have the same bars (the predicted notes are put into the labels' bars), so they
are compared note for note: a predicted note matches a label note when the pitch is the
same and the onsets are at most 100 ms apart; each note matches at most once.
"""
from __future__ import annotations

import argparse
import html
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repo folder (tabtools/, pipeline/, prediction/)

from tabtools.from_midi import VISION_MAX_DT, _tab_fret
from tabtools.paths import PREDICTED, ROOT, Song, all_songs, resolve

TOL = 0.1


# --------------------------------------------------------------------------- matching
def match(labels: list[dict], pred: list[dict], tol: float = TOL) -> list[tuple[int, int]]:
    """One-to-one pairs (i in labels, j in pred): same pitch, onsets within tol, closest first."""
    cands = []
    by_pitch: dict[int, list[int]] = {}
    for j, n in enumerate(pred):
        by_pitch.setdefault(n["midi"], []).append(j)
    for i, n in enumerate(labels):
        for j in by_pitch.get(n["midi"], []):
            d = abs(pred[j]["start_s"] - n["start_s"])
            if d <= tol:
                cands.append((d, i, j))
    used_i, used_j, pairs = set(), set(), []
    for _, i, j in sorted(cands):
        if i not in used_i and j not in used_j:
            used_i.add(i)
            used_j.add(j)
            pairs.append((i, j))
    return pairs


def octave_errors(labels, pred, pairs, tol=TOL) -> int:
    """Label notes not heard, for which the prediction has the same note one octave off."""
    li = {i for i, _ in pairs}
    pj = {j for _, j in pairs}
    left = [pred[j] for j in range(len(pred)) if j not in pj]
    k = 0
    for i, n in enumerate(labels):
        if i in li:
            continue
        hit = next((t for t in left if abs(t["midi"] - n["midi"]) == 12
                    and abs(t["start_s"] - n["start_s"]) <= tol), None)
        if hit is not None:
            left.remove(hit)
            k += 1
    return k


def best_shift(labels, pred) -> tuple[float, int]:
    """(shift s, matches) of the constant time shift of the prediction that matches most (±0.5 s)."""
    best = (0.0, len(match(labels, pred)))
    for s in np.arange(-0.5, 0.5001, 0.01):
        k = len(match(labels, [dict(n, start_s=n["start_s"] + s) for n in pred]))
        if k > best[1] or (k == best[1] and abs(s) < abs(best[0])):
            best = (round(float(s), 3), k)
    return best


def pct(a: int, b: int) -> str:
    return f"{a / b:.0%}" if b else "—"


def checks(labels, pred, pairs) -> dict:
    """The two checks, both out of all label notes."""
    heard = {i for i, _ in pairs}
    placed = {i for i, j in pairs
              if labels[i]["string"] == pred[j]["string"] and labels[i]["fret"] == pred[j]["fret"]}
    k = len(pairs)
    p, r = (k / len(pred) if pred else 0.0), (k / len(labels) if labels else 0.0)
    return {"labels": len(labels), "predicted": len(pred), "heard": heard, "placed": placed,
            "extra": len(pred) - k, "precision": p, "f1": 2 * p * r / (p + r) if p + r else 0.0}


# --------------------------------------------------------------------------- techniques
TECHNIQUES = ("hammer-on", "pull-off", "slide", "grace", "dead")


def _next_on_string(notes: list[dict], i: int) -> int | None:
    """The next note on the same string (where a tab's arc or slide from note i ends)."""
    return next((k for k in range(i + 1, len(notes)) if notes[k]["string"] == notes[i]["string"]
                 and notes[k]["start_s"] > notes[i]["start_s"] + 0.001), None)


def _events(notes: list[dict]) -> dict:
    """technique -> [(note, the note it leads to)] in one label file."""
    ev = {t: [] for t in TECHNIQUES[:4]}
    for i, n in enumerate(notes):
        b = _next_on_string(notes, i)
        if b is None:
            continue
        if n.get("grace") and notes[b]["midi"] != n["midi"]:   # (same pitch: a label misread)
            ev["grace"].append((i, b))
        if n.get("slide"):
            ev["slide"].append((i, b))
        elif n.get("legato") and not n.get("tie") and notes[b]["midi"] != n["midi"]:
            ev["hammer-on" if notes[b]["midi"] > n["midi"] else "pull-off"].append((i, b))
    return ev


def _dead_hits(marks: list[dict]) -> list[float]:
    """Dead-note times; marks within 30 ms of each other are one hit."""
    out = []
    for t in sorted(m["start_s"] for m in marks if m["kind"] == "dead"):
        if not out or t - out[-1] > 0.03:
            out.append(t)
    return out


def _near(pred: list[dict], midi: int, lo: float, hi: float, used: set, at: float) -> int | None:
    """The predicted note of this pitch starting between lo and hi (closest to at), not used yet."""
    c = [j for j, p in enumerate(pred) if p["midi"] == midi and lo <= p["start_s"] <= hi and j not in used]
    return min(c, key=lambda j: abs(pred[j]["start_s"] - at)) if c else None


def technique_scores(lab: dict, pred_lab: dict) -> dict:
    """technique -> {labels, heard, found, false}, comparing the label file with the prediction.

    Techniques are matched by pitch within the time span of their note pair, not to the exact
    100 ms: in the labels a grace note sits ~150 ms before its main note, while in the audio it
    sounds at the main note's time and the main note follows ~130 ms later.
    hammer-on / pull-off / slide / grace (a note A leading to a note B):
      heard = the prediction has A's pitch between A's start - 0.1 s and B's start + 0.1 s,
              and B's pitch within B's start - 0.1 s ... + 0.3 s
      found = that predicted A carries the same mark
    dead: compared by time only (within 100 ms), since the prediction always uses the 6th string.
    false = marks in the prediction that are not found ones."""
    labels, pred = lab["notes"], pred_lab["notes"]
    le, pe = _events(labels), _events(pred)
    out = {}
    for t in ("hammer-on", "pull-off", "slide", "grace"):
        marked = {i for i, _ in pe[t]}
        used, heard, found = set(), 0, 0
        for i, b in le[t]:
            a, nb = labels[i], labels[b]
            j = _near(pred, a["midi"], a["start_s"] - 0.1, nb["start_s"] + 0.1, used, a["start_s"])
            jb = _near(pred, nb["midi"], nb["start_s"] - 0.1, nb["start_s"] + 0.3, set(), nb["start_s"])
            if j is None or jb is None:
                continue
            heard += 1
            if j in marked:
                used.add(j)
                found += 1
        out[t] = {"labels": len(le[t]), "heard": heard, "found": found, "false": len(marked) - found}
    lh, ph = _dead_hits(lab.get("marks", [])), _dead_hits(pred_lab.get("marks", []))
    left, found = list(ph), 0
    for t in lh:
        hit = min(left, key=lambda p: abs(p - t), default=None)
        if hit is not None and abs(hit - t) <= TOL:
            left.remove(hit)
            found += 1
    out["dead"] = {"labels": len(lh), "heard": None, "found": found, "false": len(ph) - found}
    return out


# --------------------------------------------------------------------------- html
CSS = """body{font:14px -apple-system,Helvetica,Arial,sans-serif;margin:24px;color:#191919;max-width:1500px}
h1{font-size:21px;margin-bottom:4px}h2{font-size:18px;margin-top:34px;border-bottom:1px solid #ccc}
h3{font-size:15px;margin:18px 0 4px}
table{border-collapse:collapse;margin:8px 0}td,th{border:1px solid #ddd;padding:4px 10px;text-align:left;vertical-align:top}
th{background:#f3f3f3}td.n{text-align:right;font-variant-numeric:tabular-nums}
td.hit{background:#e6f4ea}td.miss{background:#fbe9e7}
.small{font-size:12px;color:#666}.warn{color:#a40000}iframe{width:49.5%;height:760px;border:1px solid #ccc}
.explain{background:#f5f8fc;border-left:3px solid #257de0;padding:8px 14px;margin:8px 0 12px;max-width:1050px;line-height:1.5}
.explain p{margin:4px 0}"""

NOTE_RULE = ("A predicted note <b>matches</b> a label note when it has the same pitch and starts within 100 ms "
             "of it; each note matches at most once. <b>Precision</b> = matched ÷ predicted notes (how much of "
             "the prediction is right). <b>Recall</b> = matched ÷ label notes (how much of the labels is "
             "found). Checked twice: on <b>pitch + time</b> only (what the model hears), and also on "
             "<b>string + fret</b> (the model predicts pitches only; strings and frets are chosen afterwards: "
             "the fret closest to the previous note).")
TECH_RULE = ("<b>Correct</b> = the prediction marks the same technique on the same note (dead notes: a mark "
             "within 100 ms, by time only). <b>Missed</b> = in the labels, not marked. <b>False</b> = marked, "
             "not in the labels. <b>Precision</b> = correct ÷ predicted; <b>recall</b> = correct ÷ in labels. "
             "<b>Both notes heard</b>: a hammer-on, pull-off, slide or grace note joins two notes, and can "
             "only be found when the model heard both; this is the most recall can reach. Matched by pitch "
             "within the time span of the two notes, since grace-note times in the labels are ~150 ms early.")
RULE_KEY = {"hammer-on": "legato", "pull-off": "legato", "slide": "slide", "grace": "grace", "dead": "dead"}


def frac(a: int, b: int) -> str:
    """'685 / 880 = 78%'"""
    return f"{a} / {b} = {pct(a, b)}" if b else "—"


def tech_on(pred_lab: dict) -> dict | None:
    """technique -> on/off in this prediction, or None when it has no techniques at all."""
    tech = pred_lab["meta"].get("source", {}).get("techniques")
    if not tech:
        return None
    on = tech.get("settings", {}).get("on", {})
    return {t: on.get(RULE_KEY[t], True) for t in TECHNIQUES}


def reference(song: Song, pred_lab: dict) -> tuple[dict, str]:
    """The label file a prediction was built on and is scored against, and a short description."""
    rel = pred_lab["meta"].get("source", {}).get("labels") or os.path.relpath(song.labels, ROOT)
    with open(os.path.join(ROOT, rel)) as f:
        lab = json.load(f)
    lag = lab["meta"].get("audio_lag_s")
    return lab, os.path.basename(rel) + (f" (times moved {lag * 1000:+.0f} ms onto the audio)"
                                         if lag is not None else " (times from the video cursor)")


def explain(*paragraphs: str) -> str:
    return "<div class=explain>" + "".join(f"<p>{p}</p>" for p in paragraphs) + "</div>"


def _e(v) -> str:
    return "—" if v is None else html.escape(str(v))


def table(header, rows, num_cols=(), cls=None) -> str:
    """cls: {(row, col): css class} for single cells."""
    cls = cls or {}
    out = ["<table>" + ("<tr>" + "".join(f"<th>{_e(h)}</th>" for h in header) + "</tr>" if header else "")]
    for i, r in enumerate(rows):
        cells = []
        for k, c in enumerate(r):
            css = " ".join(x for x in ("n" if k in num_cols else "", cls.get((i, k), "")) if x)
            body = c if isinstance(c, str) and c.startswith("<") else _e(c)
            cells.append(f"<td{f' class={chr(34)}{css}{chr(34)}' if css else ''}>{body}</td>")
        out.append("<tr>" + "".join(cells) + "</tr>")
    return "\n".join(out) + "</table>"


def _page(title: str, body: list[str]) -> str:
    return (f"<!DOCTYPE html><html><head><meta charset=utf-8><title>{_e(title)}</title>"
            f"<style>{CSS}</style></head><body>" + "\n".join(body) + "</body></html>")


def _content_rows(song: Song, result: str, pred_lab: dict, ref_name: str) -> list[list]:
    """What is in the prediction and where it comes from."""
    src = pred_lab["meta"].get("source", {})
    model = re.sub(r"(_midi)?(_tech)?(_vision)?$", "", result)
    on = tech_on(pred_lab)
    tech = "not predicted (model.py without --techniques)"
    if on is not None:
        tr = src["techniques"].get("trained_on")
        tech = ("from the same audio: " + ", ".join(f"{t} {'on' if v else 'off'}" for t, v in on.items())
                + (". Hammer-ons, pull-offs, slides, grace notes: classifiers trained on the labels of "
                   + ", ".join(_e(x) for x in tr) + " (not this song); dead notes: a rule" if tr else ""))
    return [
        ["notes (pitch, start, end)", f"predicted by models/{_e(model)}.py from input/{_e(song.name)}/audio_full.wav",
         f"{len(pred_lab['notes'])} notes"],
        ["strings and frets", "chosen afterwards: the fret closest to the previous note"
         + (f", then corrected with the fretting hand in {src['vision']['per_clip']} frames per clip of the "
            f"video (section 3)" if src.get("vision") else ""), ""],
        ["techniques", tech, ""],
        ["bars, beats, sections, tempo, capo", f"copied from the labels: output/{_e(song.name)}/{_e(ref_name)}",
         f"{len(pred_lab['measures'])} bars"],
        ["chords, ties, rests", "not predicted", ""]]


def vision_section(lab: dict, pred_lab: dict, s: dict, result: str, song: Song) -> str:
    """How vision changed the strings and frets: why, every note step by step, result."""
    src = pred_lab["meta"]["source"]
    frames = json.load(open(os.path.join(ROOT, src["vision"]["file"])))["frames"]
    per_clip = src["vision"]["per_clip"]
    meta = lab["meta"]
    capo = meta.get("capo") or 0
    labels, pred = lab["notes"], pred_lab["notes"]
    P, n = len(pred), len(labels)
    vn = src.get("vision_notes") or {}
    ok = [f for f in frames if f["reason"] == "ok"]
    no_hand = sum(f["reason"] == "no_hands" for f in frames)
    ts = np.array([f["t"] for f in ok])

    def near(t):
        k = int(np.argmin(np.abs(ts - t))) if len(ts) else None
        return ok[k] if k is not None and abs(ts[k] - t) <= VISION_MAX_DT else None

    def seen(frame, string):                      # what the frame shows on one string, as a tab fret
        v = frame["buffer"].get(str(6 - string))
        tf = _tab_fret(v, capo)
        return "x (unknown)" if tf is None else "open" if tf == 0 else f"fret {tf}"

    # the same notes without vision
    base = result[: -len("_vision")]
    before_path = os.path.join(song.predicted_dir(base), "labels.json")
    before, right_before_all = {}, None
    if os.path.exists(before_path):
        bl = json.load(open(before_path))
        before = {(round(x["start_s"], 3), x["midi"]): (x["string"], x["fret"]) for x in bl["notes"]}
        right_before_all = note_scores(labels, bl["notes"])["placed_n"]
    moved = right_now = right_before = 0
    for i, j in s["pairs"]:
        x = pred[j]
        old = before.get((round(x["start_s"], 3), x["midi"]))
        if old is None or old == (x["string"], x["fret"]):
            continue
        moved += 1
        truth = (labels[i]["string"], labels[i]["fret"])
        right_now += (x["string"], x["fret"]) == truth
        right_before += old == truth

    out = [explain(
        "<b>Why.</b> The audio model gives only pitches. Most pitches can be played in 2–3 places on the "
        "neck, so a string and fret has to be chosen. Without vision this is a guess: the fret closest to "
        "the previous note.",
        f"<b>What vision adds.</b> In {per_clip} frames per clip (bar), <code>vision/</code> looks at the "
        "fretting hand and reads which fret each string is held at. A note moves only when the nearest frame "
        f"(at most {VISION_MAX_DT} s away) shows one of the note's possible places held. Pitch and timing never "
        "change.")]

    steps = [
        ["predicted notes", P, ""],
        [f"no frame read within {VISION_MAX_DT} s", vn.get("no_frame", 0),
         f"kept (in {no_hand} of {len(frames)} frames no fretting hand was found)"],
        ["the frame agrees with none of the note's places", vn.get("no_match", 0), "kept"],
        ["the frame agrees with the place it already had", vn.get("kept", 0), "kept: vision confirms the guess"],
        ["the frame agrees with another place", vn.get("moved", 0), "moved there"]]
    out += ["<h3>All predicted notes, step by step</h3>",
            table(["", "notes", "what happens"], steps, num_cols=(1,), cls={(4, 1): "hit"})]

    res = [["notes on the labels' string and fret (recall)",
            frac(right_before_all, n) if right_before_all is not None else "—", frac(s["placed_n"], n)]]
    if before:
        res.append(["of the moved notes that are in the labels: on the right string and fret",
                    frac(right_before, moved), frac(right_now, moved)])
    out += ["<h3>Result</h3>",
            table(["", f"without vision ({_e(base)})", "with vision"], res, num_cols=(1, 2),
                  cls={(0, 2): "hit"} if right_before_all is None or s["placed_n"] >= right_before_all else {})]

    agree = total = 0
    for x in labels:
        fr = near(x["start_s"])
        if fr is None:
            continue
        total += 1
        agree += seen(fr, x["string"]) == ("open" if x["fret"] == 0 else f"fret {x['fret']}")
    out.append(f"<p class=small>Why a note moves only when the frame agrees with one of its places: a frame "
               f"on its own is often off by a string or a fret. At the label notes, the nearest frame shows the "
               f"labels' fret on that string {frac(agree, total)} of the time. Together with the pitch, a "
               f"misreading rarely fits one of the note's few places.</p>")
    return "\n".join(out)


def note_scores(labels: list[dict], pred: list[dict]) -> dict:
    pairs = match(labels, pred)
    c = checks(labels, pred, pairs)
    return dict(c, pairs=pairs, matched=len(pairs), placed_n=len(c["placed"]), missed=len(labels) - len(pairs))


def note_matrix(s: dict) -> str:
    """matched / missed / extra as a 2 x 2 table."""
    return table(["", "predicted", "not predicted", "total"], [
        ["in the labels", f"{s['matched']} matched", f"{s['missed']} missed", f"{s['labels']} label notes"],
        ["not in the labels", f"{s['extra']} extra", "", ""],
        ["total", f"{s['predicted']} predicted notes", "", ""]],
        cls={(0, 1): "hit", (0, 2): "miss", (1, 1): "miss"})


def string_matrix(labels: list[dict], pred: list[dict], pairs, tuning: list[str]) -> str:
    """For matched notes: label string (rows) vs predicted string (columns)."""
    m = np.zeros((6, 6), int)
    for i, j in pairs:
        m[labels[i]["string"], pred[j]["string"]] += 1
    name = lambda s: f"{6 - s} ({tuning[s] if s < len(tuning) else '?'})"          # noqa: E731
    order = range(5, -1, -1)                                                     # 1st (high) string first
    rows, cls = [], {}
    for r, a in enumerate(order):
        rows.append([f"labels: string {name(a)}"] + [m[a, b] or "" for b in order] + [m[a].sum()])
        for k, b in enumerate(order):
            if m[a, b]:
                cls[(r, k + 1)] = "hit" if a == b else "miss"
    return table([""] + [f"prediction: {name(b)}" for b in order] + ["total"], rows,
                 num_cols=tuple(range(1, 8)), cls=cls)


def tech_table(ref: dict, pred_lab: dict) -> str:
    on = tech_on(pred_lab)
    sc = technique_scores(ref, pred_lab)
    rows = []
    for t in TECHNIQUES:
        s = sc[t]
        predicted = s["found"] + s["false"]
        both = "—" if s["heard"] is None else frac(s["heard"], s["labels"])
        if not on[t]:
            rows.append([t, s["labels"], "off", "", "", "", "", "", both])
            continue
        rows.append([t, s["labels"], predicted, s["found"], s["labels"] - s["found"], s["false"],
                     frac(s["found"], predicted), frac(s["found"], s["labels"]), both])
    return table(["technique", "in labels", "predicted", "correct", "missed", "false", "precision", "recall",
                  "both notes heard"], rows, num_cols=tuple(range(1, 9)))


# --------------------------------------------------------------------------- one result
def compare(song: Song, result: str) -> str:
    """predicted/<result>/<song>/compare.html: the labels vs this one prediction."""
    out_dir = song.predicted_dir(result)
    pred_lab = json.load(open(os.path.join(out_dir, "labels.json")))
    lab, ref_name = reference(song, pred_lab)
    labels, pred = lab["notes"], pred_lab["notes"]
    s = note_scores(labels, pred)
    octv = octave_errors(labels, pred, s["pairs"])
    shift, k_shift = best_shift(labels, pred)
    n, P = s["labels"], s["predicted"]

    by_bar = {}
    for i, x in enumerate(labels):
        b = by_bar.setdefault(x["measure"], [0, 0, 0, 0])
        b[0] += 1
        b[2] += i in s["heard"]
        b[3] += i in s["placed"]
    for x in pred:
        by_bar.setdefault(x["measure"], [0, 0, 0, 0])[1] += 1
    bar_rows = []
    for m in lab["measures"]:
        a, b, h, p = by_bar.get(m["index"], [0, 0, 0, 0])
        bar_rows.append([m["number"], m.get("part") or "", m["clip"], a, b, h, p])

    notes_extra = [f"Of the {s['missed']} missed label notes, {octv} were predicted one octave off."]
    if k_shift - s["matched"] >= 0.02 * max(n, 1):
        notes_extra.append(f"Moving every predicted note {shift * 1000:+.0f} ms would match {k_shift} instead "
                           f"of {s['matched']}: the label times may be off.")
    flags = [f["reason"] for f in pred_lab["meta"].get("flags", [])]
    on = tech_on(pred_lab)
    vis = int(bool(pred_lab["meta"].get("source", {}).get("vision")))
    body = [
        f"<h1>{_e(lab['meta']['title'])}</h1><div class=small>labels: output/{_e(song.name)}/{_e(ref_name)}"
        f" &nbsp;·&nbsp; prediction: predicted/{_e(result)}/{_e(song.name)}/</div>",
        "<h2>1. The prediction</h2>",
        table(["", "how", "count"], _content_rows(song, result, pred_lab, ref_name)),
        ("<p class=warn>" + "<br>".join(_e(x) for x in flags) + "</p>") if flags else "",

        "<h2>2. Notes</h2>",
        explain(NOTE_RULE),
        "<h3>Pitch + time</h3>",
        note_matrix(s),
        table(None, [["precision = matched ÷ predicted", frac(s["matched"], P)],
                         ["recall = matched ÷ label notes", frac(s["matched"], n)],
                         ["F1 (precision and recall in one number, 0–1)", f"{s['f1']:.2f}"]], num_cols=(1,)),
        "<p class=small>" + " ".join(notes_extra) + "</p>",
        "<h3>Pitch + time + string + fret</h3>",
        table(None, [
            ["matched notes on the same string and fret", frac(s["placed_n"], s["matched"])],
            ["precision = right string and fret ÷ predicted", frac(s["placed_n"], P)],
            ["recall = right string and fret ÷ label notes", frac(s["placed_n"], n)]], num_cols=(1,)),
        "<p class=small>The string of each matched note, labels (rows) vs prediction (columns). A matched "
        "note has the same pitch, so the same string means the same fret: green = right place, red = the "
        "same note played on another string.</p>",
        string_matrix(labels, pred, s["pairs"], lab["meta"].get("tuning", [])),
        *(["<h2>3. Strings and frets from the video</h2>", vision_section(lab, pred_lab, s, result, song)]
          if vis else []),

        f"<h2>{3 + vis}. Techniques</h2>",
        (explain(TECH_RULE) + tech_table(lab, pred_lab)) if on is not None else
        f"<p>Not predicted. Label counts: " + ", ".join(
            f"{t} {v['labels']}" for t, v in technique_scores(lab, pred_lab).items()) + ".</p>",

        f"<h2>{4 + vis}. Tabs side by side</h2>",
        "<p class=small>Left: labels. Right: prediction. Same bars, same layout.</p>",
        f'<iframe src="{_e(os.path.relpath(song.labels_pdf, out_dir))}"></iframe> '
        '<iframe src="labels.pdf"></iframe>',
        f"<h2>{5 + vis}. Bar by bar</h2>",
        table(["bar", "part", "clip", "label notes", "predicted notes", "matched (pitch + time)",
               "+ right string and fret"], bar_rows, num_cols=(3, 4, 5, 6))]
    path = os.path.join(out_dir, "compare.html")
    with open(path, "w") as f:
        f.write(_page(f"{song.name} · labels vs {result}", body))
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump({"labels": n, "predicted": P, "matched": s["matched"], "right_place": s["placed_n"],
                   "extra": s["extra"], "precision": s["precision"], "recall": s["matched"] / n if n else 0.0,
                   "f1": s["f1"], "octave_errors": octv, "best_shift_s": shift,
                   "matched_with_shift": k_shift}, f, indent=2)
    print(f"[{song.name}] {result}: precision {pct(s['matched'], P)}, recall {pct(s['matched'], n)}, "
          f"right string+fret {pct(s['placed_n'], n)} -> {os.path.relpath(path)}")
    return path


# --------------------------------------------------------------------------- every result of a song
def compare_song(song: Song) -> str:
    """predicted/compare_<song>.html: the labels vs every prediction for the song."""
    lab = json.load(open(song.labels))
    labels = lab["notes"]                   # the same notes in labels.json and labels_synced.json
    results = sorted(r for r in song.models() if os.path.exists(os.path.join(song.predicted_dir(r), "labels.json")))
    if not results:
        return ""
    info = []
    for r in results:
        pl = json.load(open(os.path.join(song.predicted_dir(r), "labels.json")))
        ref, ref_name = reference(song, pl)
        info.append({"r": r, "pl": pl, "ref": ref, "ref_name": ref_name, "s": note_scores(ref["notes"], pl["notes"])})
    link = lambda x: f'<a href="{x["r"]}/{song.name}/compare.html">{_e(x["r"])}</a>'     # noqa: E731

    content = []
    for x in info:
        on = tech_on(x["pl"])
        content.append([link(x), x["ref_name"], len(x["pl"]["notes"]),
                        "—" if on is None else ", ".join(t for t, v in on.items() if v) or "none on"])
    note_rows = []
    for x in info:
        s = x["s"]
        note_rows.append([link(x), s["labels"], s["predicted"], s["matched"], s["missed"], s["extra"],
                          frac(s["matched"], s["predicted"]), frac(s["matched"], s["labels"]),
                          frac(s["placed_n"], s["labels"])])
    tech = [f"<h3>{link(x)}</h3>" + tech_table(x["ref"], x["pl"]) for x in info if tech_on(x["pl"]) is not None]

    bar_rows = []
    for m in lab["measures"]:
        idx = [i for i, x in enumerate(labels) if x["measure"] == m["index"]]
        bar_rows.append([m["number"], m.get("part") or "", len(idx)]
                        + [f"{sum(i in x['s']['heard'] for i in idx)} / {sum(i in x['s']['placed'] for i in idx)}"
                           for x in info])
    body = [
        f"<h1>{_e(lab['meta']['title'])}</h1><div class=small>output/{_e(song.name)}/ vs every prediction "
        "in predicted/ (each name opens its own report)</div>",
        "<h2>1. The predictions</h2>",
        table(["prediction", "scored against", "predicted notes", "techniques on"], content, num_cols=(2,)),
        explain("All predictions use the same model output (notes.json). <b>labels.json</b> times each note by "
                "when the video's cursor reaches it; <b>labels_synced.json</b> is the same tab with every time "
                "moved by the measured lag between the cursor and the sound (sync_labels.py). Every "
                "prediction is scored against it."),
        "<h2>2. Notes</h2>",
        explain(NOTE_RULE),
        table(["prediction", "label notes", "predicted notes", "matched", "missed", "extra",
               "precision (pitch + time)", "recall (pitch + time)", "recall (+ string and fret)"],
              note_rows, num_cols=tuple(range(1, 9))),
        "<h2>3. Techniques</h2>",
        (explain(TECH_RULE) + "\n".join(tech)) if tech else "<p>No prediction with techniques.</p>",
        "<h2>4. Bar by bar</h2>",
        "<p class=small>Per prediction: matched (pitch + time) / also on the right string and fret.</p>",
        table(["bar", "part", "label notes"] + [x["r"] for x in info], bar_rows,
              num_cols=tuple(range(2, 3 + len(info))))]
    path = os.path.join(PREDICTED, f"compare_{song.name}.html")
    with open(path, "w") as f:
        f.write(_page(f"{song.name}: every prediction", body))
    print(f"[{song.name}] every prediction -> {os.path.relpath(path)}")
    return path


def write_index() -> str:
    rows = []
    for result in sorted(os.listdir(PREDICTED)) if os.path.isdir(PREDICTED) else []:
        rdir = os.path.join(PREDICTED, result)
        if not os.path.isdir(rdir):
            continue
        for song in sorted(os.listdir(rdir)):
            sp = os.path.join(rdir, song, "summary.json")
            if not os.path.exists(sp):
                continue
            s = json.load(open(sp))
            if "matched" not in s:                            # written by an older version
                continue
            rows.append([result, f'<a href="{result}/{song}/compare.html">{_e(song)}</a> '
                         f'(<a href="compare_{song}.html">every prediction</a>)',
                         s["labels"], s["predicted"], s["matched"], pct(s["matched"], s["predicted"]),
                         pct(s["matched"], s["labels"]), pct(s["right_place"], s["labels"])])
    os.makedirs(PREDICTED, exist_ok=True)
    path = os.path.join(PREDICTED, "index.html")
    with open(path, "w") as f:
        f.write(_page("Predictions vs labels", [
            "<h1>Predictions vs labels</h1>",
            explain(NOTE_RULE),
            table(["prediction", "song", "label notes", "predicted notes", "matched", "precision", "recall",
                   "recall (+ string and fret)"], rows, num_cols=(2, 3, 4, 5, 6, 7))]))
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("result", help="a folder in predicted/, e.g. guitar_gaps_dp")
    ap.add_argument("songs", nargs="*")
    ap.add_argument("--all", action="store_true", help="every song this result has")
    a = ap.parse_args()
    songs = [s for s in all_songs() if os.path.exists(os.path.join(s.predicted_dir(a.result), "labels.json"))] \
        if a.all else [resolve(x) for x in a.songs]
    for s in songs:
        compare(s, a.result)
        compare_song(s)
    print(f"overview -> {os.path.relpath(write_index())}")


if __name__ == "__main__":
    main()
