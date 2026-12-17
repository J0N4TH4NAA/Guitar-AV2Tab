"""A model's notes (MIDI pitch + time) -> a label file in the same format as
output/<song>/labels.json, on the same bars.

    to_labels(notes, mine, model=..., fingering="default"|"lowest"|"dp") -> label dict

* notes      [{"start", "end", "midi"}] in video seconds (what the model played)
* mine       output/<song>/labels.json (dict): its bars, clips, beats, sections,
             tuning and capo are reused, so the result lines up bar for bar with it
* fingering  how strings/frets are chosen (the model gives only pitches):
               default  each note on the playable string whose fret is closest to the
                        previous note's fret (drifts up the neck once it climbs)
             Notes sounding together (onsets within 30 ms) use different strings.
             Two more methods are implemented but switched off (not in FINGERINGS):
               lowest   each note at its lowest playable fret
               dp       the cheapest positions over the whole song (dynamic programming /
                        Viterbi): high frets, wide stretches and hand moves cost
* techniques flags set on the notes by tabtools/techniques.py (grace, legato, slide)
             and dead-note times; see docs/TECHNIQUES.md
* vision     frames of the fretting hand (vision/run_vision.py, docs/VISION.md): after the
             fingering above, a note moves to the string and fret the nearest frame shows
             held (see _vision)

Kept from mine (not predicted): bars, beats, sections, tempo, time signature,
tuning, capo. Predicted: notes (string, fret, midi, t, dur, x). Notes outside every
bar or not playable in this tuning/capo are left out and counted in meta.flags.
x (position across the bar) follows the cursor of my bar where it has notes, so the
PDF puts a note where the video shows it.
"""
from __future__ import annotations

import copy
from itertools import product

import numpy as np

from . import labelio

MAX_FRET = 19
CHORD_TOL = 0.03                 # s: onsets this close are played together
FINGERINGS = ("default",)        # usable now; "lowest" and "dp" are kept below but switched off


def _x_map(m: dict):
    """time in the bar -> x across it, from my notes in that bar (cursor), else linear."""
    dur = max(m["end_s"] - m["start_s"], 1e-6)
    pts = {}
    for n in m.get("notes", []) + m.get("marks", []):
        if n.get("x") is not None and n.get("t") is not None:
            pts.setdefault(round(n["t"], 3), []).append(n["x"])
    ts = [0.0] + sorted(pts) + [dur]
    xs = [0.04] + [float(np.mean(pts[t])) for t in sorted(pts)] + [0.97]
    xs = list(np.maximum.accumulate(xs))
    return lambda t: float(np.clip(np.interp(t, ts, xs), 0.03, 0.97))


def _groups(notes: list[dict]) -> list[list[int]]:
    """Indices of notes sounding together (onsets within CHORD_TOL of the group's first)."""
    out, cur = [], []
    for i, n in enumerate(notes):
        if cur and n["start"] - notes[cur[0]]["start"] > CHORD_TOL:
            out.append(cur)
            cur = []
        cur.append(i)
    return out + ([cur] if cur else [])


def _options(midi: int, open_midi, capo) -> list[tuple[int, int]]:
    return [(s, midi - o - capo) for s, o in enumerate(open_midi) if 0 <= midi - o - capo <= MAX_FRET]


# --------------------------------------------------------------------------- the three methods
def _default(notes, groups, open_midi, capo):
    prev, out = 2, [None] * len(notes)
    for g in groups:
        taken = set()
        for i in g:
            opts = [o for o in _options(notes[i]["midi"], open_midi, capo) if o[0] not in taken]
            if opts:
                s, f = min(opts, key=lambda sf: (abs(sf[1] - prev) if sf[1] else 0, sf[1]))
                prev = f or prev
                out[i] = (s, f)
                taken.add(s)
    return out


def _lowest(notes, groups, open_midi, capo):
    out = [None] * len(notes)
    for g in groups:
        taken = set()
        for i in g:
            opts = [o for o in _options(notes[i]["midi"], open_midi, capo) if o[0] not in taken]
            if opts:
                out[i] = min(opts, key=lambda sf: (sf[1], -sf[0]))   # lowest fret, then higher string
                taken.add(out[i][0])
    return out


def _hand(state) -> tuple[int, int] | None:
    """(lowest, highest) fretted position of a chord state; open strings need no finger."""
    fs = [sf[1] for sf in state if sf and sf[1]]
    return (min(fs), max(fs)) if fs else None


def _state_cost(state) -> float:
    missing = sum(sf is None for sf in state)
    h = _hand(state)
    span = h[1] - h[0] if h else 0
    return 0.3 * sum(sf[1] for sf in state if sf) + 5.0 * max(0, span - 3) + 50.0 * missing


def _move_cost(a, b) -> float:
    ha, hb = _hand(a), _hand(b)
    return float(abs(ha[0] - hb[0])) if ha and hb else 0.0


def _chord_states(midis, open_midi, capo, keep: int = 60) -> list[tuple]:
    """Ways to put a group of notes on different strings (a note may stay unplaced, at a cost)."""
    per = [_options(m, open_midi, capo) + [None] for m in midis]
    states = []
    for combo in product(*per) if np.prod([len(p) for p in per]) <= 20000 else []:
        strings = [sf[0] for sf in combo if sf]
        if len(strings) == len(set(strings)):
            states.append(combo)
    if not states:                                        # too many notes: lowest, greedily
        taken, combo = set(), []
        for p in per:
            sf = next((o for o in sorted((o for o in p if o), key=lambda o: o[1]) if o[0] not in taken), None)
            combo.append(sf)
            if sf:
                taken.add(sf[0])
        states = [tuple(combo)]
    return sorted(states, key=_state_cost)[:keep]


def _dp(notes, groups, open_midi, capo):
    states = [_chord_states([notes[i]["midi"] for i in g], open_midi, capo) for g in groups]
    cost = [_state_cost(s) for s in states[0]]
    back = []
    for k in range(1, len(groups)):
        new, bk = [], []
        for s in states[k]:
            c = [cost[j] + _move_cost(p, s) for j, p in enumerate(states[k - 1])]
            j = int(np.argmin(c))
            new.append(c[j] + _state_cost(s))
            bk.append(j)
        cost, back = new, back + [bk]
    j = int(np.argmin(cost))
    path = [j]
    for bk in reversed(back):
        j = bk[j]
        path.append(j)
    path.reverse()
    out = [None] * len(notes)
    for g, s, j in zip(groups, states, path):
        for i, sf in zip(g, s[j]):
            out[i] = sf
    return out


METHODS = {"default": _default, "lowest": _lowest, "dp": _dp}

VISION_MAX_DT = 0.4              # s: a frame further than this from a note is not used for it


def _tab_fret(v, capo: int):
    """A fret seen by vision (counted from the nut) -> a tab fret (counted from the capo)."""
    if v is None or v == "x":
        return None
    v = int(v)
    if v == 0:
        return 0
    return v - capo if v > capo else None          # a finger at or below the capo: a misreading


def _vision(plain, positions, groups, open_midi, capo, frames) -> tuple[set, dict]:
    """Move each note to the place the nearest frame shows held, in place.

    For a note, its playable places (string, fret) are compared with the frame's buffer: a place
    agrees when the buffer holds that fret on that string. Exactly one agreeing place: the note
    goes there. Several: a fretted one wins over open strings (a finger seen there is stronger
    evidence than "no finger"), then the place it already had. None, or no frame within
    VISION_MAX_DT, or a frame vision could not read: the note keeps its place.
    Returns the notes placed by vision and counts."""
    ok = [f for f in frames if f.get("reason") == "ok"]
    ts = np.array([f["t"] for f in ok])
    group_of = {i: g for g in groups for i in g}
    placed, counts = set(), {"no_frame": 0, "no_match": 0, "kept": 0, "moved": 0}
    for i, n in enumerate(plain):
        if positions[i] is None:
            continue
        k = int(np.argmin(np.abs(ts - n["start"]))) if len(ts) else None
        if k is None or abs(ts[k] - n["start"]) > VISION_MAX_DT:
            counts["no_frame"] += 1
            continue
        buf = ok[k]["buffer"]
        taken = {positions[j][0] for j in group_of[i] if j != i and positions[j]}
        agree = [o for o in _options(n["midi"], open_midi, capo)
                 if o[0] not in taken and _tab_fret(buf.get(str(6 - o[0])), capo) == o[1]]
        if not agree:
            counts["no_match"] += 1
            continue
        best = min(agree, key=lambda o: (o[1] == 0, o != positions[i]))
        counts["kept" if best == positions[i] else "moved"] += 1
        positions[i] = best
        placed.add(i)
    return placed, counts


# --------------------------------------------------------------------------- conversion
def _same_string(plain, positions, groups, open_midi, capo, keep=frozenset()) -> None:
    """A note tagged grace/legato/slide and the note it leads to ("to") go on one string,
    because a tab draws the arc or slide between them along that string. Notes in keep
    (placed by vision) are not moved."""
    index = {(n["start"], n["midi"]): k for k, n in enumerate(plain)}
    group_of = {i: g for g in groups for i in g}
    for a, n in enumerate(plain):
        to = n.get("to")
        b = index.get((to[0], to[1])) if to else None
        if b is None or b in keep or positions[a] is None or positions[b] is None:
            continue
        s = positions[a][0]
        fret = plain[b]["midi"] - open_midi[s] - capo
        taken = {positions[i][0] for i in group_of[b] if i != b and positions[i]}
        if positions[b][0] != s and 0 <= fret <= MAX_FRET and s not in taken:
            positions[b] = (s, fret)


def to_labels(notes: list[dict], mine: dict, model: str, source: dict | None = None,
              fingering: str = "default", dead: list[float] | None = None,
              vision: list[dict] | None = None) -> dict:
    """notes may carry technique flags (grace, legato, slide, and "to" = [start, midi] of the
    note they lead to); dead = times of dead notes, written as marks on the 6th string;
    vision = the frames of vision.json, to correct strings and frets."""
    if fingering not in FINGERINGS:
        raise ValueError(f"fingering must be one of {FINGERINGS}")
    meta_m = mine["meta"]
    open_midi, capo = meta_m["open_midi"], meta_m.get("capo") or 0

    measures = []
    for m in mine["measures"]:
        nm = {k: copy.deepcopy(v) for k, v in m.items() if k not in ("notes", "marks", "chords", "flags")}
        nm.update(notes=[], marks=[], chords=[], flags=[], _x=_x_map(m))
        measures.append(nm)
    starts = np.array([m["start_s"] for m in measures])

    def bar_of(t: float):
        i = int(np.searchsorted(starts, t, side="right")) - 1
        return measures[i] if i >= 0 and t < measures[i]["end_s"] else None

    notes = sorted(notes, key=lambda n: (n["start"], n["midi"]))
    inside = [(n, bar_of(n["start"])) for n in notes]
    outside = sum(m is None for _, m in inside)
    inside = [(n, m) for n, m in inside if m is not None]
    plain = [n for n, _ in inside]
    groups = _groups(plain)
    positions = METHODS[fingering](plain, groups, open_midi, capo)
    placed, vision_counts = (_vision(plain, positions, groups, open_midi, capo, vision)
                             if vision is not None else (set(), None))
    _same_string(plain, positions, groups, open_midi, capo, keep=placed)

    unplayable = 0
    for (n, m), sf in zip(inside, positions):
        if sf is None:
            unplayable += 1
            continue
        t = n["start"] - m["start_s"]
        m["notes"].append({"string": sf[0], "fret": sf[1], "midi": n["midi"], "t": round(t, 4),
                           "dur": round(max(n["end"] - n["start"], 0.0), 4), "grace": bool(n.get("grace")),
                           "slide": bool(n.get("slide")), "slide_in": None, "slide_out": None,
                           "legato": bool(n.get("legato")), "tie": False, "x": round(m["_x"](t), 4)})
    for t_dead in dead or []:                                 # dead notes: always the 6th string (low E)
        m = bar_of(t_dead)
        if m is not None:
            t = t_dead - m["start_s"]
            m["marks"].append({"kind": "dead", "string": 0, "t": round(t, 4), "x": round(m["_x"](t), 4)})
    for m in measures:
        del m["_x"]
        m["notes"].sort(key=lambda e: (e["t"], e["string"]))
        m["marks"].sort(key=lambda e: e["t"])

    flags = [{"kind": "model", "reason": r} for r, k in (
        (f"{outside} predicted notes fall outside every bar (before bar 1 or after the last) - left out", outside),
        (f"{unplayable} predicted notes could not be placed on a free string (frets 0-{MAX_FRET}) - left out", unplayable),
    ) if k]
    meta = {**copy.deepcopy(meta_m), "flags": flags,
            "source": {"model": model, **(source or {}),
                       "bars_beats_sections_tempo_capo": "copied from output/<song>/labels.json (not predicted)",
                       "fingering": fingering,
                       "fingering_note": {"default": "closest fret to the previous note",
                                          "lowest": "lowest playable fret",
                                          "dp": "cheapest positions over the whole song (Viterbi)"}[fingering]
                       + " (tabtools/from_midi.py); the model gives no strings",
                       **({"vision_notes": vision_counts} if vision_counts is not None else {})}}
    label = {"format": labelio.FORMAT, "version": labelio.VERSION, "meta": meta,
             "measures": measures, "beats": copy.deepcopy(mine.get("beats", [])),
             "sections": copy.deepcopy(mine.get("sections", []))}
    label.update(labelio.song_view(label))
    return labelio.order_keys(label)
