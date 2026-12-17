"""Put a song's labels on the audio's clock: output/<song>/labels_synced.json (+ .jams).

The labels are timed by when the video's cursor reaches each note; in some videos the cursor
runs ahead of the sound. This measures that lag from the labels and the song's audio only
(no model; how: tabtools/sync.py) and writes a copy of the labels with every time moved by it.
labels.json itself is not changed.

Usage:
    python pipeline/sync_labels.py input/<song> [input/<song> ...]
    python pipeline/sync_labels.py --all
-> output/<song>/labels_synced.json + labels_synced.jams   meta.audio_lag_s = the lag (s)
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repo folder (tabtools/, pipeline/, prediction/)

from pipeline import cut_sections
from tabtools import labelio
from tabtools.paths import all_songs, resolve
from tabtools.sync import measure_lag, shift_labels


def sync(song) -> float:
    if not os.path.exists(song.labels):
        raise SystemExit(f"[{song.name}] no output/{song.name}/labels.json - run the pipeline first")
    if not os.path.exists(song.audio_full):
        cut_sections.write_full_audio(song)
    with open(song.labels) as f:
        labels = json.load(f)
    lag, how = measure_lag(labels, song.audio_full)
    synced = shift_labels(labels, lag)
    synced["meta"]["audio_lag_measured"] = how
    with open(song.labels_synced, "w") as f:
        json.dump(synced, f, indent=1, ensure_ascii=False)
    labelio.to_jams(synced).save(song.labels_synced_jams)
    print(f"[{song.name}] the sound comes {lag * 1000:+.0f} ms after the cursor "
          f"(rough {how['pitch_rise_s'] * 1000:+.0f} ms from {how['notes_used']} notes) "
          f"-> output/{song.name}/labels_synced.json, .jams")
    return lag


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("songs", nargs="*", help="input/<song> folders")
    ap.add_argument("--all", action="store_true", help="every song with output/<song>/labels.json")
    a = ap.parse_args()
    songs = [s for s in all_songs() if os.path.exists(s.labels)] if a.all else [resolve(s) for s in a.songs]
    if not songs:
        ap.error("give a song or --all")
    for s in songs:
        sync(s)


if __name__ == "__main__":
    main()
