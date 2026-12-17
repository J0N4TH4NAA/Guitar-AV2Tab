"""Playing techniques on a model's prediction, found by listening to the same audio again.

    notes, dead, found = detect(notes, short_notes, "input/<song>/audio_full.wav")

Works outside the model: it only reads the model's notes (notes.json) and the audio the model
heard. See docs/TECHNIQUES.md for the plan in plain words.

Dead notes are found by the rule below. Hammer-ons, pull-offs, slides and grace notes are
marked by the classifiers trained from the labels (technique_model.py, models/techniques.pkl,
made by train_techniques.py); the rules below are used for them only when no classifier has
been trained, or with learned=False.

    in   notes        the predicted notes [{start, end, midi, ...}] (notes.json "notes")
         short_notes  notes the model run set aside as too short (notes.json "short_notes")
    out  notes        the same notes, some marked:  grace / legato / slide = True,
                      "to" = [start, midi] of the note they lead to (kept on the same string)
         dead         times (s) of dead notes; written on the 6th string by from_midi.to_labels
         found        how many of each were marked

Three things are measured in the audio, 100 times a second:
    loudness  a pluck adds energy, so the sound gets louder at the note's start; a hammer-on
              or pull-off keeps the string already ringing, so it barely does (in Attention:
              +4.4 dB for plucked notes, +0.8 dB for hammer-ons and pull-offs, medians).
    attack    how suddenly the sound changes (spectral flux): very high for a dead-note slap.
    pitch     how loud each semitone is (with its 2nd and 3rd harmonics). In a slide the
              semitones between the two notes sound briefly; in a hammer-on the pitch jumps.
"""
from __future__ import annotations

import numpy as np

from . import technique_model
from .audio import FPS, Audio

# --------------------------------------------------------------------------- settings
# Tuned by tune_techniques.py on Attention and Castle on the Hill, the two songs whose label times
# line up with the audio (each song scored with values tuned on the other).
SETTINGS = {
    "pluck_db": 2.0,         # hammer-on / pull-off: the sound gets louder by less than this at B (no pluck)
    "legato_gap": 0.03,      # s: B starts at most this long after A ends
    "legato_max": 5,         # hammer-on / pull-off: at most this many semitones apart
    "slide_max": 12,         # slide: at most this many semitones apart
    "slide_pluck_db": 1.0,   # slide: the sound gets louder by less than this at B
    "slide_db": 0.0,         # slide: a semitone in between counts when within this many dB of A and B
    "grace_max": 0.2,        # s: a grace note lasts at most this long
    "grace_gap": 0.16,       # s: the next note (1-3 semitones away) starts at most this long after it
    "dead_attack": 1.0,      # dead note: attack > this x the song's typical attack
    "dead_clear": 0.1,       # s: and no predicted note starts within this
    "dead_decay_db": 1.0,    # and the sound drops this many dB within 150 ms (muted strings don't ring)
}
# Tuned on all 5 songs (tune_techniques.py, each song scored with settings chosen on the other 4).
# A rule stays off when, on the left-out songs, it marks more wrong than right:
#   dead 337 of 371 found, 28 false (on); grace 30 of 107, 44 false; hammer-on/pull-off 107 of 231,
#   189 false; slide 26 of 68, 45 false.
ON = {"legato": False, "slide": False, "grace": False, "dead": True}

def settings() -> dict:
    learned = technique_model.load()
    if learned is None:
        return {**SETTINGS, "on": dict(ON)}
    return {"dead": {k: v for k, v in SETTINGS.items() if k.startswith("dead")},
            "pairs": "classifiers in models/techniques.pkl (train_techniques.py)",
            "thresholds": {k: m["threshold"] for k, m in learned["kinds"].items()},
            "on": {**learned["on"], "dead": ON["dead"]}}


# --------------------------------------------------------------------------- the rules
def detect(notes: list[dict], short_notes: list[dict], audio, s: dict | None = None,
           on: dict | None = None, learned="auto"):
    """Mark grace notes, hammer-ons/pull-offs and slides on the notes, and find dead notes.
    audio is the path of the audio the model heard (or an Audio already made from it).
    learned: the trained classifiers ("auto" = models/techniques.pkl if there, best given as
    technique_model.for_song(technique_model.load(), song)), or False for the rules."""
    s, on = {**SETTINGS, **(s or {})}, {**ON, **(on or {})}
    audio = audio if isinstance(audio, Audio) else Audio(audio)
    learned = technique_model.load() if learned == "auto" else learned
    if learned:
        notes, found = technique_model.mark(notes, short_notes, audio, learned, learned["on"])
        dead, f = _dead(notes, audio, s) if on["dead"] else ([], {})
        return notes, dead, {**found, "dead": len(dead)}
    notes = sorted(({k: v for k, v in n.items() if k not in ("grace", "legato", "slide", "to")}
                    for n in notes), key=lambda n: (n["start"], n["midi"]))
    typical = float(np.median([audio.attack_at(n["start"]) for n in notes])) if notes else 1.0
    found = {"grace": 0, "hammer-on": 0, "pull-off": 0, "slide": 0, "dead": 0}
    starts = np.array([n["start"] for n in notes])

    def alone(t: float, me=None) -> bool:                # no other predicted note starts within 30 ms
        near = np.flatnonzero(np.abs(starts - t) <= 0.03)
        return all(notes[i] is me for i in near)

    # 1. grace notes: a short note quickly followed by one 1-3 semitones away, which takes over
    #    as it stops (in these videos a grace note lasts ~140 ms and sounds on the beat)
    if on["grace"]:
        added = []
        for a in sorted(notes + [dict(n, short=True) for n in short_notes], key=lambda n: n["start"]):
            if a["end"] - a["start"] > s["grace_max"] or not alone(a["start"], a):
                continue
            i = int(np.searchsorted(starts, a["start"] + 0.02, side="right"))
            b = next((notes[j] for j in range(i, len(notes))
                      if notes[j]["start"] <= a["start"] + s["grace_gap"]
                      and 1 <= abs(notes[j]["midi"] - a["midi"]) <= 3
                      and a["end"] <= notes[j]["start"] + 0.06), None)
            if b is None or b.get("grace"):
                continue
            a.update(grace=True, to=[b["start"], b["midi"]])
            if a.pop("short", False):
                added.append(a)
            found["grace"] += 1
        notes = sorted(notes + added, key=lambda n: (n["start"], n["midi"]))
        starts = np.array([n["start"] for n in notes])

    # 2. hammer-on / pull-off / slide: B follows A closely and B is not plucked
    if on["legato"] or on["slide"]:
        for b in notes:
            jump = audio.jump(b["start"])
            if b.get("grace") or jump >= max(s["pluck_db"], s["slide_pluck_db"]):
                continue
            cands = [a for a in notes
                     if b["start"] - 1.0 <= a["start"] < b["start"] - 0.03
                     and a["end"] >= b["start"] - s["legato_gap"]
                     and 1 <= abs(a["midi"] - b["midi"]) <= s["slide_max"]
                     and not (a.get("legato") or a.get("slide"))]
            if not cands:
                continue
            a = min(cands, key=lambda n: (abs(n["midi"] - b["midi"]), -n["start"]))
            step = abs(a["midi"] - b["midi"])
            if (on["slide"] and step >= 2 and jump < s["slide_pluck_db"]
                    and audio.glides(a["midi"], b["midi"], b["start"], s["slide_db"])):
                a.update(slide=True, to=[b["start"], b["midi"]])
                found["slide"] += 1
            elif on["legato"] and step <= s["legato_max"] and jump < s["pluck_db"]:
                a.update(legato=True, to=[b["start"], b["midi"]])
                found["hammer-on" if b["midi"] > a["midi"] else "pull-off"] += 1

    # 3. dead notes
    dead = _dead(notes, audio, s)[0] if on["dead"] else []
    found["dead"] = len(dead)
    return notes, dead, found


def _dead(notes: list[dict], audio: Audio, s: dict) -> tuple[list[float], dict]:
    """Dead notes: a sharp attack with no predicted note, and the sound stops at once."""
    starts = np.array([n["start"] for n in notes])
    typical = float(np.median([audio.attack_at(n["start"]) for n in notes])) if notes else 1.0
    dead, att = [], audio.attack
    for k in range(5, len(att) - 5):
        if att[k] < s["dead_attack"] * typical or att[k] < att[k - 5:k + 6].max():
            continue
        t = k / FPS
        if len(starts) and np.min(np.abs(starts - t)) <= s["dead_clear"]:
            continue
        if (not dead or t - dead[-1] > 0.1) and audio.decays(t, s["dead_decay_db"]):
            dead.append(round(t, 3))
    return dead, {}
