"""Train the technique classifiers (hammer-on/pull-off, slide, grace note) from the labels.

    python prediction/train_techniques.py                  # model guitar_gaps, every song with labels
    python prediction/train_techniques.py --test somethin_stupid_frank_sinatra_nancy_sinatra thriller_michael_jackson
    python prediction/train_techniques.py guitar_gaps --songs attention_charlie_puth paradise_coldplay

For every song: the model's notes (predicted/<model>/<song>/notes.json), the audio it heard
(input/<song>/audio_full.wav) and the labels on the audio's clock (output/<song>/labels_synced.json).

  1. Collect: every pair of predicted notes that could be a technique, 14 numbers each, and
     the answer from the labels (tabtools/technique_model.py).
  2. Test, leaving one song out: train on the other songs, mark the left-out song, and score
     it exactly as the reports do (compare_model.technique_scores). A technique is switched on
     only if, on the left-out songs, it marks more right than wrong.
  3. Train on every song and save -> models/techniques.pkl (used by model.py --techniques).
     It also keeps, for each training song, the classifiers trained without it: model.py uses
     those on that song, so its report is a fair test too.
  4. With --test: those songs are kept out of steps 1-3 (no training, no choice of threshold
     or on/off) and scored once at the end by the classifiers of step 3.

The model is not run again: notes.json is reused.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repo folder (tabtools/, pipeline/, prediction/)

from prediction import compare_model
from tabtools import technique_model as tm
from tabtools import techniques
from tabtools.audio import Audio
from tabtools.from_midi import to_labels
from tabtools.paths import all_songs

import json

SCORED = {"legato": ("hammer-on", "pull-off"), "slide": ("slide",), "grace": ("grace",)}


def collect(model: str, names: list[str] | None) -> list[dict]:
    songs = []
    for song in all_songs():
        nj = os.path.join(song.predicted_dir(model), "notes.json")
        if (names and song.name not in names) or not all(os.path.exists(p) for p in
                                                         (nj, song.labels_synced, song.audio_full)):
            continue
        pred = json.load(open(nj))
        lab = json.load(open(song.labels_synced))
        audio = Audio(song.audio_full)
        pairs = tm.candidate_pairs(pred["notes"], pred.get("short_notes", []))
        X = tm.features(pairs, audio, pred["notes"])
        y, covered = tm.pair_labels(pairs, lab["notes"])
        print(f"[{song.name}] {len(pairs)} pairs; label pairs with a predicted pair: "
              + ", ".join(f"{k} {a}/{b}" for k, (a, b) in covered.items()))
        songs.append({"name": song.name, "pred": pred, "lab": lab, "audio": audio, "X": X, "y": y})
    return songs


def fit_all(songs: list[dict]) -> dict:
    X = np.vstack([s["X"] for s in songs])
    y = np.vstack([s["y"] for s in songs])
    g = np.concatenate([[i] * len(s["X"]) for i, s in enumerate(songs)])
    kinds = {}
    for k, kind in enumerate(tm.KINDS):
        clf, thr = tm.train(X, y[:, k], g)
        kinds[kind] = {"clf": clf, "threshold": thr}
    return {"kinds": kinds, "on": {k: True for k in tm.KINDS}}


def score(song: dict, model: dict) -> dict:
    notes, dead, _ = techniques.detect(song["pred"]["notes"], song["pred"].get("short_notes", []),
                                       song["audio"], learned=model)
    pred_lab = to_labels(notes, song["lab"], "train", dead=dead)
    return compare_model.technique_scores(song["lab"], pred_lab)


def importance(songs: list[dict], model: dict) -> dict:
    """kind -> [(number, how much the score drops when it is shuffled)], most useful first."""
    from sklearn.inspection import permutation_importance
    X = np.vstack([s["X"] for s in songs])
    y = np.vstack([s["y"] for s in songs])
    out = {}
    for k, kind in enumerate(tm.KINDS):
        clf = model["kinds"][kind]["clf"]
        r = permutation_importance(clf, X, y[:, k], scoring="average_precision", n_repeats=5, random_state=0)
        out[kind] = sorted(zip(tm.FEATURES, r.importances_mean.round(3)), key=lambda x: -x[1])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", nargs="?", default="guitar_gaps", help="whose notes.json to use")
    ap.add_argument("--songs", nargs="*", help="only these songs (default: every song)")
    ap.add_argument("--test", nargs="*", default=[], help="test songs: never trained on, scored once at the end")
    a = ap.parse_args()
    collected = collect(a.model, a.songs)
    missing = set(a.test) - {s["name"] for s in collected}
    if missing:
        raise SystemExit(f"test songs not found (or without notes.json): {', '.join(sorted(missing))}")
    tests = [s for s in collected if s["name"] in a.test]
    songs = [s for s in collected if s["name"] not in a.test]
    if len(songs) < 2:
        raise SystemExit("need at least 2 training songs")
    print(f"\ntraining songs: {len(songs)}; test songs: {', '.join(s['name'] for s in tests) or 'none'}")

    print("\nleaving one song out (trained on the others):")
    total = {t: {"labels": 0, "found": 0, "false": 0} for t in compare_model.TECHNIQUES}
    per_song, without = {}, {}
    for i, s in enumerate(songs):
        without[s["name"]] = fit_all([o for j, o in enumerate(songs) if j != i])
        sc = score(s, without[s["name"]])
        per_song[s["name"]] = sc
        print(f"  {s['name'][:34]:34} " + "  ".join(
            f"{t} {v['found']}/{v['labels']} f{v['false']}" for t, v in sc.items()))
        for t, v in sc.items():
            for key in total[t]:
                total[t][key] += v[key]

    final = fit_all(songs)
    on = {}
    print("\nleft-out total:")
    for kind, ts in SCORED.items():
        f = sum(total[t]["found"] for t in ts)
        w = sum(total[t]["false"] for t in ts)
        n = sum(total[t]["labels"] for t in ts)
        on[kind] = f > w
        print(f"  {kind:7} in labels {n:4}  found {f:4}  false {w:4}  -> {'ON' if on[kind] else 'off'}"
              f"  (threshold {final['kinds'][kind]['threshold']})")
    final["on"] = on
    for m in without.values():
        m["on"] = on
    final["without"] = without            # for a training song: the classifiers that never saw it
    final["left_out"] = {"total": total, "per_song": per_song}
    final["importance"] = importance(songs, final)
    final["features"] = dict(tm.FEATURES)
    final["songs"] = [s["name"] for s in songs]
    if tests:
        test = {"total": {t: {"labels": 0, "found": 0, "false": 0} for t in compare_model.TECHNIQUES},
                "per_song": {}}
        print("\ntest songs (trained on all training songs, scored once):")
        for s in tests:
            sc = score(s, final)
            test["per_song"][s["name"]] = sc
            print(f"  {s['name'][:34]:34} " + "  ".join(
                f"{t} {v['found']}/{v['labels']} f{v['false']}" for t, v in sc.items()))
            for t, v in sc.items():
                for key in test["total"][t]:
                    test["total"][t][key] += v[key]
        print("test total:")
        for kind, ts in list(SCORED.items()) + [("dead", ("dead",))]:
            f = sum(test["total"][t]["found"] for t in ts)
            w = sum(test["total"][t]["false"] for t in ts)
            n = sum(test["total"][t]["labels"] for t in ts)
            print(f"  {kind:7} in labels {n:4}  found {f:4}  false {w:4}")
        final["test"] = test
        final["test_songs"] = [s["name"] for s in tests]
    print("\nmost useful numbers:")
    for kind, imp in final["importance"].items():
        print(f"  {kind:7} " + ", ".join(f"{n} {v}" for n, v in imp[:5]))
    tm.save(final)
    print(f"\n-> {os.path.relpath(tm.MODEL_PATH)}")


if __name__ == "__main__":
    main()
