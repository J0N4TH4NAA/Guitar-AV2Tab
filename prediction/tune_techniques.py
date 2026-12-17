"""Tune the technique rules (tabtools/techniques.py) on the labelled songs, leaving one song out.

    python prediction/tune_techniques.py guitar_gaps        # songs with predicted/guitar_gaps/<song>/notes.json
    python prediction/tune_techniques.py guitar_gaps --songs attention_charlie_puth castle_on_the_hill_ed_sheeran

Scored against output/<song>/labels_synced.json (the labels moved onto the audio's clock by
sync_labels.py), falling back to labels.json for a song that has not been synced.

For each rule, a few values of its settings are tried. For every song in turn, the values that
score best on the OTHER songs are used on it, so each song is scored by settings that never saw
it. Prints, per rule: the left-out scores per song, the total, and the values chosen most often.

Score per technique: found (marked on the right note) vs false (marked where the labels have
none), as F1 = 2·found / (in labels + found + false). A rule is worth keeping when, on the
left-out songs, it finds more than it marks wrongly. Copy the printed values into
SETTINGS / ON at the top of tabtools/techniques.py.
"""
from __future__ import annotations

import argparse
import collections
import itertools
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repo folder (tabtools/, pipeline/, prediction/)

from prediction import compare_model
from tabtools import techniques
from tabtools.from_midi import to_labels
from tabtools.paths import all_songs

GRID = {      # rule -> (techniques it marks, {setting: values to try})
    "legato": (("hammer-on", "pull-off"), {"pluck_db": [0.25, 0.5, 1.0, 2.0, 3.0],
                                           "legato_gap": [0.015, 0.03, 0.06, 0.1]}),
    "slide": (("slide",), {"slide_pluck_db": [1.0, 2.0, 3.0, 6.0], "slide_db": [0.0, 1.5, 3.0, 6.0]}),
    "grace": (("grace",), {"grace_max": [0.1, 0.15, 0.2, 0.3], "grace_gap": [0.13, 0.16, 0.2, 0.25]}),
    "dead": (("dead",), {"dead_attack": [0.5, 0.75, 1.0, 2.0], "dead_decay_db": [1.0, 2.0, 4.0, 6.0],
                         "dead_clear": [0.05, 0.1]}),
}


def f1(c: dict) -> float:
    return 2 * c["found"] / max(c["labels"] + c["found"] + c["false"], 1)


def load(model: str, only: list[str] | None = None) -> list[dict]:
    songs = []
    for song in all_songs():
        if only and song.name not in only:
            continue
        nj = os.path.join(song.predicted_dir(model), "notes.json")
        lab_path = song.labels_synced if os.path.exists(song.labels_synced) else song.labels
        if os.path.exists(nj) and os.path.exists(lab_path) and os.path.exists(song.audio_full):
            pred = json.load(open(nj))
            print(f"[{song.name}] measuring the audio ...")
            songs.append({"name": song.name, "lab": json.load(open(lab_path)), "notes": pred["notes"],
                          "short": pred.get("short_notes", []), "audio": techniques.Audio(song.audio_full)})
    return songs


def score(song: dict, rule: str, values: dict) -> dict:
    """{found, false, labels} of one rule with these settings on one song."""
    kinds = GRID[rule][0]
    on = {r: r == rule for r in techniques.ON}
    notes, dead, _ = techniques.detect(song["notes"], song["short"], song["audio"], values, on, learned=False)
    pred_lab = to_labels(notes, song["lab"], "tune", dead=dead)
    sc = compare_model.technique_scores(song["lab"], pred_lab)
    return {k: sum(sc[t][k] for t in kinds) for k in ("found", "false", "labels")}


def tune(songs: list[dict], rule: str) -> dict:
    names, values = zip(*GRID[rule][1].items())
    combos = [dict(zip(names, v)) for v in itertools.product(*values)]
    table = [[score(s, rule, c) for c in combos] for s in songs]        # table[song][combo]
    chosen, total = [], {"found": 0, "false": 0, "labels": 0}
    print(f"\n== {rule} ({', '.join(GRID[rule][0])}): {len(combos)} settings tried")
    for i, s in enumerate(songs):
        def others(k):
            return {key: sum(table[j][k][key] for j in range(len(songs)) if j != i)
                    for key in ("found", "false", "labels")}
        k = max(range(len(combos)), key=lambda k: f1(others(k)))
        got = table[i][k]
        chosen.append(tuple(sorted(combos[k].items())))
        for key in total:
            total[key] += got[key]
        print(f"  {s['name'][:34]:34}  in labels {got['labels']:4}  found {got['found']:4}  "
              f"false {got['false']:4}   with {combos[k]}")
    keep = total["found"] > total["false"]
    best = dict(collections.Counter(chosen).most_common(1)[0][0])
    print(f"  left-out total: in labels {total['labels']}, found {total['found']}, false {total['false']} "
          f"-> {'keep ON' if keep else 'turn OFF'};  settings: {best}")
    return {"on": keep, "settings": best, **total}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="a model with notes in predicted/<model>/<song>/notes.json")
    ap.add_argument("--rules", nargs="*", default=list(GRID), choices=list(GRID))
    ap.add_argument("--songs", nargs="*", help="only these songs (default: every song with notes.json)")
    a = ap.parse_args()
    songs = load(a.model, a.songs)
    if len(songs) < 2:
        raise SystemExit("needs at least 2 songs with notes.json, labels.json and audio_full.wav")
    out = {r: tune(songs, r) for r in a.rules}
    print("\nfor tabtools/techniques.py:")
    print("  ON =", {r: v["on"] for r, v in out.items()})
    print("  SETTINGS:", {k: v for r in out.values() for k, v in r["settings"].items()})


if __name__ == "__main__":
    main()
