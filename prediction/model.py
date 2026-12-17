"""Run a model on a song's audio and write its prediction in the same format as output/<song>/.

Usage:
    python prediction/model.py <model> <song> [<song> ...]
    python prediction/model.py guitar_gaps attention_charlie_puth
    python prediction/model.py guitar_gaps attention_charlie_puth --techniques   # + playing techniques
    python prediction/model.py guitar_gaps attention_charlie_puth --techniques --vision  # + strings/frets from the video
    python prediction/model.py <model> --all                      # every song in input/
    python prediction/model.py <model> <song> --midi notes.mid    # no model run: use a MIDI file someone sent
    other options: --force (run the network again), --device cpu|cuda|mps, --min-duration 0.05,
                   --per-clip 8 (vision frames per clip)

The model hears the whole song at once: input/<song>/audio_full.wav (synced, sample 0 =
video time 0; written first if missing), so note times are video times. Strings/frets are
chosen afterwards (tabtools/from_midi.py, fingering "default": the fret closest to the
previous note).

The prediction is built on and scored against output/<song>/labels_synced.json: the labels
with every time moved by the lag between the video's cursor and the sound (sync_labels.py,
run first if missing).

With --techniques, tabtools/techniques.py listens to the same audio again and marks hammer-ons,
pull-offs, slides, grace notes and dead notes on the predicted notes. The model is not changed;
the network runs once and both predictions use its notes.json.

With --vision, vision/run_vision.py (in .venv-vision) reads the fretting hand in a few frames
per clip of the video (predicted/<result>/<song>/vision.json), and each note moves to the
string and fret the nearest frame shows held (tabtools/from_midi.py, docs/VISION.md).

Models are the scripts in models/ (models/<model>.py, run with .venv-models/bin/python;
setup in models/README.md).

-> predicted/<model>/<song>/                e.g. predicted/guitar_gaps/attention_charlie_puth/
   predicted/<model>_tech/<song>/           with --techniques
   predicted/<model>[_tech]_vision/<song>/  with --vision (+ vision.json)
     labels.json  labels.jams  labels.pdf   same format and same bars as output/<song>/
     compare.html                           labels vs this prediction, side by side
     notes.json  notes.mid                  what the model itself returned (pitch + time, no strings)
   predicted/compare_<song>.html            labels vs every prediction for that song
   predicted/index.html                     every prediction x song in one table

Bars, beats, sections, tempo, tuning and capo are copied from the labels;
the model only predicts the notes.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repo folder (tabtools/, pipeline/, prediction/)

from pipeline import cut_sections, render_labels, sync_labels
from prediction import compare_model
from tabtools import labelio, technique_model, techniques
from tabtools.from_midi import to_labels
from tabtools.midi import read_notes
from tabtools.paths import ROOT, all_songs, resolve

MODELS_DIR = os.path.join(ROOT, "models")
MODEL_PYTHON = os.path.join(ROOT, ".venv-models", "bin", "python")
VISION_PYTHON = os.path.join(ROOT, ".venv-vision", "bin", "python")


def available_models() -> list[str]:
    return sorted(f[:-3] for f in os.listdir(MODELS_DIR)
                  if f.endswith(".py") and not f.startswith("_"))


def run_model(model: str, song, out_dir: str, device: str, min_duration: float) -> None:
    if not os.path.exists(MODEL_PYTHON):
        raise SystemExit(f"{os.path.relpath(MODEL_PYTHON)} not found - set it up first (models/README.md)")
    if not os.path.exists(song.audio_full):
        cut_sections.write_full_audio(song)
    cmd = [MODEL_PYTHON, os.path.join(MODELS_DIR, f"{model}.py"), "--audio", song.audio_full,
           "--out", out_dir, "--device", device, "--min-duration", str(min_duration)]
    print(f"[{song.name}] {model}: transcribing {os.path.relpath(song.audio_full)} ...")
    if subprocess.run(cmd).returncode != 0:
        raise SystemExit(f"[{song.name}] {model} failed")


def vision_frames(song, out_dir: str, per_clip: int) -> dict:
    """out_dir/vision.json with per_clip frames per clip: copied from another *_vision result of
    this song, or read now."""
    path = os.path.join(out_dir, "vision.json")
    if os.path.exists(path) and json.load(open(path)).get("per_clip") != per_clip:
        os.remove(path)                          # read with another number of frames per clip
    if not os.path.exists(path):
        for d in sorted(os.listdir(compare_model.PREDICTED)):
            other = os.path.join(song.predicted_dir(d), "vision.json")
            if d.endswith("_vision") and os.path.exists(other) \
                    and json.load(open(other)).get("per_clip") == per_clip:
                print(f"[{song.name}] vision: reusing {os.path.relpath(other)}")
                shutil.copy2(other, path)
                break
    if not os.path.exists(path):
        if not os.path.exists(VISION_PYTHON):
            raise SystemExit(f"{os.path.relpath(VISION_PYTHON)} not found - set it up first (vision/requirements.txt)")
        cmd = [VISION_PYTHON, os.path.join(ROOT, "vision", "run_vision.py"), song.name,
               "--out", path, "--per-clip", str(per_clip)]
        print(f"[{song.name}] vision: reading {per_clip} frames per clip ...")
        if subprocess.run(cmd).returncode != 0:
            raise SystemExit(f"[{song.name}] vision failed")
    with open(path) as f:
        return json.load(f)


def notes_from_midi(midi: str, out_dir: str, model: str) -> None:
    shutil.copy2(midi, os.path.join(out_dir, "notes.mid"))
    notes = [{"start": n["start_s"], "end": n["end_s"], "midi": n["midi"], "velocity": n["velocity"]}
             for n in read_notes(midi)]
    with open(os.path.join(out_dir, "notes.json"), "w") as f:
        json.dump({"model": model, "weights": None, "audio": None,
                   "settings": {"from_midi_file": os.path.abspath(midi)}, "notes": notes}, f, indent=1)


def write_labels(song, result: str, with_techniques: bool = False, with_vision: bool = False,
                 per_clip: int = 8) -> dict:
    """predicted/<result>/<song>/notes.json (+ techniques) -> labels.json + labels.jams + labels.pdf,
    on the bars of output/<song>/labels_synced.json."""
    out_dir = song.predicted_dir(result)
    with open(os.path.join(out_dir, "notes.json")) as f:
        pred = json.load(f)
    base = song.labels_synced
    if not os.path.exists(base):
        sync_labels.sync(song)
    with open(base) as f:
        lab = json.load(f)
    notes, dead, found = pred["notes"], None, None
    if with_techniques:
        if not os.path.exists(song.audio_full):
            cut_sections.write_full_audio(song)
        learned = technique_model.for_song(technique_model.load(), song.name)
        notes, dead, found = techniques.detect(pred["notes"], pred.get("short_notes", []), song.audio_full,
                                               learned=learned if learned else False)
    vis = vision_frames(song, out_dir, per_clip) if with_vision else None
    label = to_labels(notes, lab, result, dead=dead, vision=vis["frames"] if vis else None,
                      source={"notes": f"predicted/{result}/{song.name}/notes.json",
                              "labels": os.path.relpath(base, ROOT),
                              "weights": pred.get("weights"), "audio": pred.get("audio"),
                              "settings": pred.get("settings"),
                              **({"techniques": {"rules": "tabtools/techniques.py (docs/TECHNIQUES.md)",
                                                 "settings": techniques.settings(), "found": found,
                                                 "trained_on": [s for s in (technique_model.load() or {})
                                                                .get("songs", []) if s != song.name]}}
                                 if with_techniques else {}),
                              **({"vision": {"file": f"predicted/{result}/{song.name}/vision.json",
                                             "model": vis["model"], "per_clip": vis["per_clip"],
                                             "frames": len(vis["frames"]),
                                             "read": sum(f["reason"] == "ok" for f in vis["frames"])}}
                                 if vis else {})})
    label["meta"]["title"] = f"{lab['meta']['title']}  [predicted: {result}]"
    jam = labelio.to_jams(label)
    with open(os.path.join(out_dir, "labels.json"), "w") as f:
        json.dump(label, f, indent=1, ensure_ascii=False)
    jam.save(os.path.join(out_dir, "labels.jams"))
    render_labels.render(label, os.path.join(out_dir, "labels.pdf"))
    n = sum(len(m["notes"]) for m in label["measures"])
    print(f"[{song.name}] {result}: {n} notes in {len(label['measures'])} bars"
          + (f", techniques {found}" if found else "")
          + f" -> {os.path.relpath(out_dir)}/labels.json, .jams, .pdf")
    return label


def same_notes(song, model: str, out_dir: str) -> str | None:
    """notes.json of another result of the same model (the network's output is the same)."""
    for r in (model, f"{model}_tech", f"{model}_vision", f"{model}_tech_vision"):
        d = os.path.join(song.predicted_dir(r), "notes.json")
        if os.path.dirname(d) != out_dir and os.path.exists(d):
            return d
    return None


def predict(model: str, song, midi: str | None = None, force: bool = False, device: str = "cpu",
            min_duration: float = 0.05, with_techniques: bool = False, with_vision: bool = False,
            per_clip: int = 8, compare_all: bool = True) -> str:
    if not os.path.exists(song.labels):
        raise SystemExit(f"[{song.name}] no output/{song.name}/labels.json - run the pipeline first")
    result = (f"{model}_midi" if midi else model) + ("_tech" if with_techniques else "") \
        + ("_vision" if with_vision else "")
    out_dir = song.predicted_dir(result)
    os.makedirs(out_dir, exist_ok=True)
    notes = os.path.join(out_dir, "notes.json")
    if midi:
        notes_from_midi(midi, out_dir, result)
    elif force or not os.path.exists(notes):
        other = None if force else same_notes(song, model, out_dir)
        if other:
            print(f"[{song.name}] {result}: reusing the network output of {os.path.relpath(os.path.dirname(other))}")
            for f in ("notes.json", "notes.mid"):
                if os.path.exists(os.path.join(os.path.dirname(other), f)):
                    shutil.copy2(os.path.join(os.path.dirname(other), f), os.path.join(out_dir, f))
        else:
            run_model(model, song, out_dir, device, min_duration)
    write_labels(song, result, with_techniques, with_vision, per_clip)
    path = compare_model.compare(song, result)
    if compare_all:
        compare_model.compare_song(song)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="a script in models/: " + ", ".join(available_models()))
    ap.add_argument("songs", nargs="*", help="song names or input/<song> folders")
    ap.add_argument("--all", action="store_true", help="every song in input/")
    ap.add_argument("--techniques", action="store_true",
                    help="also mark playing techniques -> predicted/<model>_tech/ (docs/TECHNIQUES.md)")
    ap.add_argument("--vision", action="store_true",
                    help="correct strings/frets with the fretting hand in the video "
                         "-> predicted/<model>[_tech]_vision/ (docs/VISION.md)")
    ap.add_argument("--per-clip", type=int, default=8, help="vision: frames read per clip (bar)")
    ap.add_argument("--midi", help="use this MIDI file as the model's notes (one song only) "
                                   "-> predicted/<model>_midi/<song>/")
    ap.add_argument("--force", action="store_true", help="run the model again even if notes.json exists")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    ap.add_argument("--min-duration", type=float, default=0.05, help="drop notes shorter than this (s)")
    a = ap.parse_args()
    if a.model not in available_models():
        ap.error(f"unknown model {a.model!r}; models: {', '.join(available_models())}")
    songs = [s for s in all_songs() if os.path.exists(s.labels)] if a.all else [resolve(s) for s in a.songs]
    if not songs:
        ap.error("give a song or --all")
    if a.midi and len(songs) != 1:
        ap.error("--midi goes with exactly one song")
    for s in songs:
        try:
            predict(a.model, s, a.midi, a.force, a.device, a.min_duration, a.techniques,
                    a.vision, a.per_clip, compare_all=False)
            compare_model.compare_song(s)
        except SystemExit as e:
            print(e, file=sys.stderr)
    print(f"overview -> {os.path.relpath(compare_model.write_index())}")


if __name__ == "__main__":
    main()
