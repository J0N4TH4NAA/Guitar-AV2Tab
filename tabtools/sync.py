"""Put the labels on the audio's clock.

The labels are read from the picture: each note is timed by when the video's cursor reaches it.
In some videos the cursor runs ahead of the sound, so every label time is early by the same
amount (the lag). This measures that lag from the labels and the song's audio only, and shifts
every label time by it.

    lag, how = measure_lag(labels, "input/<song>/audio_full.wav")
    synced = shift_labels(labels, lag)

How the lag is measured (no model involved):
  1. In the audio, a note being played makes the sound at its pitch jump. For every lag from
     -300 to +300 ms (10 ms steps), all label notes are moved by that lag and the jump at each
     note's own pitch is averaged. The lag with the largest average is the rough answer.
     Using each note's pitch keeps a steady rhythm from matching one beat too early or late.
  2. The pitch measure is ~10-20 ms late (its window is 85 ms long), so the answer is refined
     with the plain attack curve (21 ms window): the best lag within 40 ms of the rough one.
"""
from __future__ import annotations

import copy

import numpy as np

from .audio import FPS, PITCHES, Audio

SEARCH = 0.3       # s: lags tried, -SEARCH .. +SEARCH
REFINE = 0.04      # s: the attack curve refines within this of the pitch answer


def _best(curve_at, lags) -> int:
    return int(lags[int(np.argmax([curve_at(l) for l in lags]))])


def measure_lag(labels: dict, audio) -> tuple[float, dict]:
    """Seconds the sound comes after the label times (positive = the cursor is ahead)."""
    a = audio if isinstance(audio, Audio) else Audio(audio)
    notes = [n for n in labels["notes"] if PITCHES[0] <= n["midi"] <= PITCHES[-1]]
    if not notes:
        raise ValueError("no notes in the labels to measure the lag with")
    k = np.array([round(n["start_s"] * FPS) for n in notes])
    col = np.array([n["midi"] - PITCHES[0] for n in notes])
    rise = np.vstack([np.zeros((3, a.pitch.shape[1])), a.pitch[3:] - a.pitch[:-3]])   # dB rise over 30 ms
    last = len(rise) - 1
    steps = round(SEARCH * FPS)
    rough = _best(lambda l: rise[np.clip(k + l, 0, last), col].mean(), np.arange(-steps, steps + 1))
    attack = a.attack - np.median(a.attack)
    r = round(REFINE * FPS)
    fine = _best(lambda l: attack[np.clip(k + l, 0, last)].mean(), np.arange(rough - r, rough + r + 1))
    return fine / FPS, {"pitch_rise_s": rough / FPS, "attack_s": fine / FPS, "notes_used": len(notes)}


def shift_labels(labels: dict, lag: float) -> dict:
    """A copy of the labels with every time moved by lag seconds (times inside a bar are
    relative to the bar's start, so they stay as they are)."""
    out = copy.deepcopy(labels)
    sh = lambda t: round(t + lag, 4)                                         # noqa: E731
    for m in out["measures"]:
        m["start_s"], m["end_s"] = sh(m["start_s"]), sh(m["end_s"])
    for key in ("notes", "marks"):
        for e in out.get(key, []):
            e["start_s"] = sh(e["start_s"])
    for key in ("chords", "beats", "sections"):
        for e in out.get(key, []):
            e["time_s"] = sh(e["time_s"])
    out["meta"]["audio_lag_s"] = round(lag, 3)
    out["meta"]["clock"] = (f"audio: every time is the cursor time + {lag * 1000:+.0f} ms, the lag between "
                            "the video's cursor and the sound (sync_labels.py)")
    return out
