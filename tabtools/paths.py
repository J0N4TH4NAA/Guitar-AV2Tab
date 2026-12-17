"""Where every file of a song lives.

    input/<song>/                 the model input and how it was made
        video.mp4  info.json      downloaded video + YouTube metadata (title, description, id)
        timestamps.json/.csv      bar boundaries (extract_timestamps.py)
        strip.npz                 stitched tab canvas + cursor track (read by extract_labels.py)
        clips/sec###.mp4          one clip per bar, full frame + audio (cut_sections.py)
        clips_guitar/sec###.mp4   the same, guitar area only (cut_sections.py --crop-guitar)
        audio.<ext>               best audio stream of the video (download.py --audio)
        clips_audio/sec###.wav    the same bars, audio only, sample exact (cut_sections.py --audio)
        debug/                    checking images (only with --debug)
        audio_full.wav            the whole song, synced, sample 0 = video time 0 (cut_sections.py --full-audio)
    output/<song>/
        labels.json  labels.jams  the tab per clip (extract_labels.py)
        labels.pdf                drawn from labels.json (render_labels.py)
        labels_synced.json/.jams  the same, times moved onto the audio's clock (sync_labels.py)
    predicted/<model>[_tech]/<song>/   a model's prediction in the SAME format as output/<song>/ (model.py)
        labels.json  labels.jams  labels.pdf   on the same bars as output/<song>/labels.json
        compare.html              labels vs prediction, side by side (compare_model.py)
        notes.json  notes.mid     what the model itself returned (pitch + time)

<song> is the video title as a folder name: "Somethin' Stupid (Easy Version) -
Frank Sinatra & Nancy Sinatra" -> somethin_stupid_frank_sinatra_nancy_sinatra.
Every tool accepts the song name, its input/ or output/ folder, or a file in it.
"""
from __future__ import annotations

import os
import re
import unicodedata
from dataclasses import dataclass

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUT = os.path.join(ROOT, "input")
OUTPUT = os.path.join(ROOT, "output")
PREDICTED = os.path.join(ROOT, "predicted")
MODELS = os.path.join(ROOT, "models")


def slugify(title: str) -> str:
    """Video title -> folder name (drops "(Easy Version)", "| ..." and punctuation)."""
    t = title.split("|")[0]
    t = re.sub(r"\((?:[^)]*version[^)]*)\)", "", t, flags=re.I)
    t = t.replace("’", "").replace("'", "").replace("&", " ")
    t = unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode()
    t = re.sub(r"[^a-z0-9]+", "_", t.lower()).strip("_")
    return t or "untitled"


@dataclass(frozen=True)
class Song:
    name: str

    @property
    def input_dir(self) -> str:
        return os.path.join(INPUT, self.name)

    @property
    def output_dir(self) -> str:
        return os.path.join(OUTPUT, self.name)

    def inp(self, *parts) -> str:
        return os.path.join(self.input_dir, *parts)

    def out(self, *parts) -> str:
        return os.path.join(self.output_dir, *parts)

    video = property(lambda s: s.inp("video.mp4"))
    info = property(lambda s: s.inp("info.json"))
    timestamps = property(lambda s: s.inp("timestamps.json"))
    timestamps_csv = property(lambda s: s.inp("timestamps.csv"))
    strip = property(lambda s: s.inp("strip.npz"))
    debug_dir = property(lambda s: s.inp("debug"))
    labels = property(lambda s: s.out("labels.json"))
    labels_jams = property(lambda s: s.out("labels.jams"))
    labels_pdf = property(lambda s: s.out("labels.pdf"))
    labels_synced = property(lambda s: s.out("labels_synced.json"))        # on the audio's clock
    labels_synced_jams = property(lambda s: s.out("labels_synced.jams"))

    audio_clips_dir = property(lambda s: s.inp("clips_audio"))
    audio_full = property(lambda s: s.inp("audio_full.wav"))

    def predicted_dir(self, model: str) -> str:
        """predicted/<model>/<song>/: the model's labels.json/.jams/.pdf, compare.html, model_files/."""
        return os.path.join(PREDICTED, model, self.name)

    def models(self) -> list[str]:
        """Every model with a result for this song."""
        if not os.path.isdir(PREDICTED):
            return []
        return [m for m in sorted(os.listdir(PREDICTED))
                if os.path.isdir(os.path.join(PREDICTED, m, self.name))]

    @property
    def audio(self) -> str | None:
        """The downloaded audio file (audio.webm, audio.m4a, ...), or None."""
        if os.path.isdir(self.input_dir):
            for f in sorted(os.listdir(self.input_dir)):
                if f.startswith("audio.") and not f.endswith((".part", ".json", ".ytdl")):
                    return self.inp(f)
        return None

    def clips_dir(self, guitar: bool = False) -> str:
        return self.inp("clips_guitar" if guitar else "clips")


def clip_name(section: int, occurrence: int = 1, ext: str = "mp4") -> str:
    """File name of a bar's clip in clips/ and clips_guitar/ (labels refer to it);
    ext="wav" for the same bar in clips_audio/."""
    return f"sec{section:03d}" + (f"_occ{occurrence}" if occurrence > 1 else "") + "." + ext


def resolve(arg: str) -> Song:
    """A song name, input/<song>, output/<song>, or any file inside them -> Song."""
    p = os.path.abspath(arg)
    for base in (INPUT, OUTPUT, PREDICTED):
        rel = os.path.relpath(p, base)
        if not rel.startswith(".."):
            parts = rel.split(os.sep)
            name = parts[1] if base == PREDICTED and len(parts) > 1 else parts[0]
            if name and name != ".":
                return Song(name)
    if os.sep not in arg and os.path.isdir(os.path.join(INPUT, arg)):
        return Song(arg)
    raise SystemExit(f"error: {arg!r} is not a song (expected input/<song>, output/<song> "
                     f"or a song name; songs: {', '.join(s.name for s in all_songs()) or 'none'})")


def all_songs() -> list[Song]:
    if not os.path.isdir(INPUT):
        return []
    return [Song(d) for d in sorted(os.listdir(INPUT))
            if os.path.exists(os.path.join(INPUT, d, "video.mp4"))]
