"""Hammer-ons, pull-offs, slides and grace notes, learned from the labels (docs/TECHNIQUES.md).

Works outside the model, like techniques.py: it reads the model's notes (notes.json) and the
audio the model heard.

    pairs = candidate_pairs(notes, short_notes)          # every pair of notes that could be one
    X = features(pairs, audio, notes)                    # 14 numbers per pair
    y, _ = pair_labels(pairs, labels)                    # the answers, from the labels (training only)
    clf, threshold = train(X, y[:, k], song_of_each_pair)
    notes, found = mark(notes, short_notes, audio, load(), on)      # use the trained models

A pair is two predicted notes, A then B, close in time and 1-12 semitones apart. Each
technique has its own classifier (gradient boosting: a few hundred small yes/no questions on
the 14 numbers, added up) that gives the chance that A leads into B with that technique.
Trained by train_techniques.py -> models/techniques.pkl.
"""
from __future__ import annotations

import os
import pickle

import numpy as np

from .audio import PITCHES, Audio

KINDS = ("legato", "slide", "grace")         # legato = hammer-on (B higher) or pull-off (B lower)
MAX_AFTER = 0.6                              # s: B starts at most this long after A starts
MAX_STEP = 12                                # semitones

FEATURES = {
    "gap":         "B's start minus A's end (s): negative = A still sounds when B starts",
    "ioi":         "B's start minus A's start (s)",
    "dur_a":       "how long A lasts (s)",
    "dur_b":       "how long B lasts (s)",
    "step":        "semitones between A and B",
    "up":          "1 if B is higher than A, else 0",
    "vel_drop":    "how much softer the model thinks B is played than A (velocity)",
    "jump":        "how much louder the whole sound gets at B (dB)",
    "pitch_jump":  "how much louder B's own pitch gets at B's start (dB)",
    "a_stops":     "how much A's pitch drops as B starts (dB): A and B on one string",
    "attack":      "how sudden the sound change at B is, relative to the song's typical note",
    "noise":       "how much the high frequencies (4-10 kHz) jump at B: the click of a pluck (dB)",
    "glide":       "the loudest semitone between A and B just before B, vs A and B (dB)",
    "crowd":       "other predicted notes starting within 30 ms of B (another string plucked)",
}


# --------------------------------------------------------------------------- collecting pairs
def candidate_pairs(notes: list[dict], short_notes: list[dict]) -> list[tuple[dict, dict]]:
    """(A, B): B starts 20-600 ms after A, while A sounds or up to 100 ms after it stops,
    1-12 semitones away. A may be a note the model set aside as too short (a grace note)."""
    bs = sorted(notes, key=lambda n: n["start"])
    starts = np.array([n["start"] for n in bs])
    out = []
    for a in sorted(notes + [dict(n, short=True) for n in short_notes], key=lambda n: n["start"]):
        lo = int(np.searchsorted(starts, a["start"] + 0.02, side="right"))
        hi = int(np.searchsorted(starts, a["start"] + MAX_AFTER, side="right"))
        for b in bs[lo:hi]:
            if 1 <= abs(b["midi"] - a["midi"]) <= MAX_STEP and b["start"] <= a["end"] + 0.1:
                out.append((a, b))
    return out


# --------------------------------------------------------------------------- the 14 numbers
def _col(m: int) -> int | None:
    return m - PITCHES[0] if PITCHES[0] <= m <= PITCHES[-1] else None


def features(pairs, audio: Audio, notes: list[dict]) -> np.ndarray:
    starts = np.array(sorted(n["start"] for n in notes))
    typical = float(np.median([audio.attack_at(n["start"]) for n in notes])) if notes else 1.0
    P, last = audio.pitch, len(audio.pitch) - 1
    rows = []
    for a, b in pairs:
        k = audio.k(b["start"])
        ca, cb = _col(a["midi"]), _col(b["midi"])
        before, after = slice(max(k - 5, 0), max(k - 1, 1)), slice(k + 1, min(k + 6, last))
        pitch_jump = float(P[after, cb].max() - P[before, cb].mean()) if cb is not None else 0.0
        a_stops = float(P[before, ca].mean() - P[after, ca].mean()) if ca is not None else 0.0
        glide = -30.0
        lo, hi = sorted((a["midi"], b["midi"]))
        between = [_col(m) for m in range(lo + 1, hi) if _col(m) is not None]
        if between and ca is not None and cb is not None:
            w = P[max(k - 12, 0):k + 2]
            ref = np.maximum(w[:, ca], w[:, cb])
            glide = float(max((w[:, c] - ref).max() for c in between))
        crowd = int(np.sum(np.abs(starts - b["start"]) <= 0.03)) - 1
        rows.append([
            b["start"] - a["end"], b["start"] - a["start"], a["end"] - a["start"], b["end"] - b["start"],
            abs(b["midi"] - a["midi"]), float(b["midi"] > a["midi"]),
            a.get("velocity", 64) - b.get("velocity", 64),
            audio.jump(b["start"]), pitch_jump, a_stops,
            audio.attack_at(b["start"]) / max(typical, 1e-9), audio.noise_jump(b["start"]),
            glide, max(crowd, 0)])
    return np.array(rows, dtype=float).reshape(-1, len(FEATURES))


# --------------------------------------------------------------------------- answers from the labels
def _label_events(labels: list[dict]) -> dict:
    """kind -> [(A, B)] label notes, B = the next note on A's string (where the arc or slide ends)."""
    ev = {k: [] for k in KINDS}
    for i, n in enumerate(labels):
        b = next((labels[k] for k in range(i + 1, len(labels)) if labels[k]["string"] == n["string"]
                  and labels[k]["start_s"] > n["start_s"] + 0.001), None)
        if b is None:
            continue
        if n.get("grace") and b["midi"] != n["midi"]:   # same pitch: a chord's bass misread as grace
            ev["grace"].append((n, b))
        if n.get("slide"):
            ev["slide"].append((n, b))
        elif n.get("legato") and not n.get("tie") and b["midi"] != n["midi"]:
            ev["legato"].append((n, b))
    return ev


def pair_labels(pairs, labels: list[dict]) -> tuple[np.ndarray, dict]:
    """y[i, k] = 1 when pair i is technique KINDS[k] in the labels; and how many label events
    have a pair at all. A label pair (A, B) is matched by pitch within its time span, as in
    compare_model.technique_scores: the predicted A has A's pitch between A's start - 0.1 s and
    B's start + 0.1 s, the predicted B has B's pitch within B's start - 0.1 ... + 0.3 s."""
    y = np.zeros((len(pairs), len(KINDS)), int)
    covered = {}
    for k, kind in enumerate(KINDS):
        events = _label_events(labels)[kind]
        hit = 0
        for la, lb in events:
            idx = [i for i, (a, b) in enumerate(pairs)
                   if a["midi"] == la["midi"] and b["midi"] == lb["midi"]
                   and la["start_s"] - 0.1 <= a["start"] <= lb["start_s"] + 0.1
                   and lb["start_s"] - 0.1 <= b["start"] <= lb["start_s"] + 0.3]
            if idx:
                i = min(idx, key=lambda i: abs(pairs[i][1]["start"] - lb["start_s"]))
                y[i, k] = 1
                hit += 1
        covered[kind] = (hit, len(events))
    return y, covered


# --------------------------------------------------------------------------- the classifier
MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "models", "techniques.pkl")
SETTINGS = {"max_depth": 3, "max_iter": 150, "learning_rate": 0.05, "min_samples_leaf": 20}


def _fit(X: np.ndarray, y: np.ndarray):
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(random_state=0, **SETTINGS).fit(X, y)


def best_threshold(p: np.ndarray, y: np.ndarray) -> float:
    """The chance above which a pair is marked: the one with most right and fewest wrong marks
    (highest F1 = 2·right / (in labels + marked))."""
    best = (0.5, -1.0)
    for t in np.arange(0.05, 0.96, 0.05):
        right, marked = int(((p >= t) & (y == 1)).sum()), int((p >= t).sum())
        f1 = 2 * right / max(int(y.sum()) + marked, 1)
        if f1 > best[1]:
            best = (round(float(t), 2), f1)
    return best[0]


def train(X: np.ndarray, y: np.ndarray, groups: np.ndarray):
    """(classifier, threshold). The threshold is chosen on chances for songs the classifier
    was not trained on (each song in turn left out), so it is not set too high."""
    if y.sum() == 0:
        return None, 1.0
    p = np.zeros(len(y))
    for g in np.unique(groups):
        tr = groups != g
        p[~tr] = _fit(X[tr], y[tr]).predict_proba(X[~tr])[:, 1] if y[tr].sum() else 0.0
    return _fit(X, y), best_threshold(p, y)


def save(model: dict, path: str = MODEL_PATH) -> None:
    with open(path, "wb") as f:
        pickle.dump(model, f)


def load(path: str = MODEL_PATH) -> dict | None:
    """{"kinds": {kind: {"clf", "threshold"}}, "on": {kind: bool}, ...} or None if not trained."""
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def for_song(model: dict | None, song: str) -> dict | None:
    """The classifiers to use on a song: for a song they were trained on, the ones trained
    without it (so the song's report is a fair test)."""
    if model is None:
        return None
    return model.get("without", {}).get(song, model)


def mark(notes: list[dict], short_notes: list[dict], audio, model: dict, on: dict) -> tuple[list[dict], dict]:
    """Mark legato / slide / grace (with "to" = [start, midi] of B) on the notes where the
    classifier's chance is above its threshold; for each A only its most likely B. A grace
    note the model run had set aside as too short is added back. Returns (notes, found)."""
    audio = audio if isinstance(audio, Audio) else Audio(audio)
    notes = [dict(n) for n in notes]
    pairs = candidate_pairs(notes, short_notes)
    found = {"grace": 0, "hammer-on": 0, "pull-off": 0, "slide": 0}
    if not pairs:
        return notes, found
    X = features(pairs, audio, notes)
    best = {}                                            # (id(A), kind) -> (chance, B)
    for kind in KINDS:
        m = model["kinds"].get(kind)
        if not on.get(kind) or not m or m["clf"] is None:
            continue
        for (a, b), p in zip(pairs, m["clf"].predict_proba(X)[:, 1]):
            if p >= m["threshold"] and p > best.get((id(a), kind), (0, None))[0]:
                best[(id(a), kind)] = (p, b)
    added = []
    for a, _ in pairs:
        for kind in KINDS:
            hit = best.get((id(a), kind))
            if not hit or a.get(kind):
                continue
            if kind in ("legato", "slide"):              # one or the other: the more likely
                other = "slide" if kind == "legato" else "legato"
                if a.get(other) or best.get((id(a), other), (0, None))[0] > hit[0]:
                    continue
            b = hit[1]
            a[kind] = True
            a["to"] = [b["start"], b["midi"]]
            if a.get("short") and not any(x is a for x in added):
                added.append(a)
            found["hammer-on" if kind == "legato" and b["midi"] > a["midi"] else
                  "pull-off" if kind == "legato" else kind] += 1
    for a in added:
        a.pop("short", None)
    return sorted(notes + added, key=lambda n: (n["start"], n["midi"])), found
