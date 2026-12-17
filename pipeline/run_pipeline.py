"""Run steps 2-6 for every downloaded song: timestamps -> clips -> labels -> PDF -> synced labels.

Usage:
    python pipeline/run_pipeline.py                       # every song in input/
    python pipeline/run_pipeline.py input/<song> ...      # just these
    python pipeline/run_pipeline.py --no-guitar-clips     # skip the guitar-only clips
    python pipeline/run_pipeline.py --no-audio-clips      # skip the audio download + WAV clips
    python pipeline/run_pipeline.py --force               # redo steps whose outputs already exist

Per song:
  input/<song>/timestamps.json/.csv, strip.npz   extract_timestamps.py
  input/<song>/clips/sec###.mp4                  cut_sections.py (full frame, for checking)
  input/<song>/clips_guitar/sec###.mp4           cut_sections.py --crop-guitar (model input)
  input/<song>/audio.<ext>                       download.py --audio (if missing)
  input/<song>/clips_audio/sec###.wav            cut_sections.py --audio (model input)
  input/<song>/audio_full.wav                    cut_sections.py --full-audio (whole-song model input)
  output/<song>/labels.json + labels.jams        extract_labels.py
  output/<song>/labels.pdf                       render_labels.py
  output/<song>/labels_synced.json + .jams       sync_labels.py (labels on the audio's clock)
A song that fails is reported and skipped; the others still run.
"""
import argparse
import json
import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repo folder (tabtools/, pipeline/, prediction/)

from pipeline import cut_sections, download, extract_labels, extract_timestamps, render_labels, sync_labels
from tabtools.paths import Song, all_songs, resolve


def run(song: Song, guitar_clips=True, force=False, debug=False, audio_clips=True):
    if force or not os.path.exists(song.strip):
        extract_timestamps.extract(song, debug)
    if force or not os.path.exists(os.path.join(song.clips_dir(), "manifest.csv")):
        cut_sections.cut(song)
    if guitar_clips and (force or not os.path.exists(os.path.join(song.clips_dir(True), "manifest.csv"))):
        cut_sections.cut(song, crop_guitar=True, audio=False)
    if audio_clips:
        if not song.audio:
            download.download_audio(song)
        if force or not os.path.exists(os.path.join(song.audio_clips_dir, "manifest.csv")):
            cut_sections.cut_audio(song)
        if force or not os.path.exists(song.audio_full):
            cut_sections.write_full_audio(song)
    if force or not (os.path.exists(song.labels) and os.path.exists(song.labels_jams)):
        extract_labels.extract(song, debug=debug)
    with open(song.labels) as f:
        n = render_labels.render(json.load(f), song.labels_pdf)
    if audio_clips and (force or not os.path.exists(song.labels_synced)):
        sync_labels.sync(song)
    print(f"[{song.name}] done -> output/{song.name}/ ({n} tab lines)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("songs", nargs="*", help="input/<song> folders (default: all)")
    ap.add_argument("--no-guitar-clips", action="store_true")
    ap.add_argument("--no-audio-clips", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--debug", action="store_true", help="also write input/<song>/debug/")
    a = ap.parse_args()
    songs = [resolve(s) for s in a.songs] or all_songs()
    failed = []
    for s in songs:
        try:
            run(s, not a.no_guitar_clips, a.force, a.debug, not a.no_audio_clips)
        except (Exception, SystemExit) as e:          # keep going with the other songs
            traceback.print_exc() if isinstance(e, Exception) else print(e)
            failed.append(s.name)
    print(f"{len(songs) - len(failed)}/{len(songs)} songs done"
          + (f"; failed: {', '.join(failed)}" if failed else ""))


if __name__ == "__main__":
    main()
