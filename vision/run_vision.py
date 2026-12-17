"""Read the fretting hand in a song's video: a few frames per clip (bar) -> vision.json.

    .venv-vision/bin/python vision/run_vision.py <song> --out <file> [--per-clip 8]

prediction/model.py --vision runs this (in .venv-vision, setup in vision/requirements.txt)
and writes predicted/<result>/<song>/vision.json.

For each bar of output/<song>/labels.json (= each clip in input/<song>/clips_guitar/), the
frames are spread evenly over the bar: with --per-clip 8, at 1/16, 3/16, ... 15/16 of it.
They are read from input/<song>/video.mp4 and cut to the guitar area, the same area as
clips_guitar (input/<song>/timestamps.json, guitar_roi). Each frame goes through
vision/buffer.py.

vision.json:
  {"model": ..., "per_clip": 8, "fps": ..., "settings": {...},
   "frames": [{"frame": 1290, "t": 53.80, "measure": 20, "buffer": {"6": 0, ..., "1": "x"},
               "confidence": {...}, "unconfident_strings": [...], "n_hands": 1, "reason": "ok"}]}
t is the video time (s), the same clock as the audio the model hears (audio_full.wav).
Frets are counted from the nut; the capo is not subtracted.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from vision.buffer import FrettingReader  # noqa: E402

WEIGHTS = os.path.join(ROOT, "models", "fretboard_segmentation.pt")


def frame_plan(labels: dict, per_clip: int) -> list[tuple[int, int]]:
    """(frame index, bar number) of the frames to read, a few per bar."""
    plan = []
    for m in labels["measures"]:
        a, b = m["start_frame"], m["end_frame"]
        for k in range(per_clip):
            plan.append((int(round(a + (k + 0.5) * (b - a) / per_clip)), m["number"]))
    return sorted(set(plan))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("song", help="a song name (folder in input/ and output/)")
    ap.add_argument("--out", required=True, help="where to write vision.json")
    ap.add_argument("--per-clip", type=int, default=8, help="frames per clip (bar)")
    a = ap.parse_args()

    inp, out = os.path.join(ROOT, "input", a.song), os.path.join(ROOT, "output", a.song)
    labels = json.load(open(os.path.join(out, "labels.json")))
    x, y, w, h = json.load(open(os.path.join(inp, "timestamps.json")))["guitar_roi"]
    plan = frame_plan(labels, a.per_clip)
    wanted = {f: n for f, n in plan}

    reader = FrettingReader(WEIGHTS)
    cap = cv2.VideoCapture(os.path.join(inp, "video.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames, idx, last, t0 = [], 0, max(wanted), time.time()
    while idx <= last:
        ok, img = cap.read()
        if not ok:
            break
        if idx in wanted:
            r = reader.read(img[y:y + h, x:x + w])
            frames.append({"frame": idx, "t": round(idx / fps, 4), "measure": wanted[idx],
                           **{k: r[k] for k in ("buffer", "confidence", "unconfident_strings",
                                                "n_hands", "reason")}})
            if len(frames) % 50 == 0:
                print(f"[{a.song}] vision: {len(frames)}/{len(plan)} frames ({time.time() - t0:.0f} s)",
                      flush=True)
        idx += 1
    cap.release()

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump({"model": "vision/buffer.py: models/fretboard_segmentation.pt (neck, nut) "
                            "+ RTMPose-m hand (rtmlib)",
                   "per_clip": a.per_clip, "fps": fps, "guitar_roi": [x, y, w, h],
                   "settings": reader.settings(), "frames": frames}, f, indent=1)
    ok = sum(fr["reason"] == "ok" for fr in frames)
    print(f"[{a.song}] vision: {len(frames)} frames, {ok} read ({time.time() - t0:.0f} s) -> {a.out}")


if __name__ == "__main__":
    main()
