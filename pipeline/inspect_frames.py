"""Helper: dump frames of a song's video to look at a new layout.

Usage:
    python pipeline/inspect_frames.py input/<song> [--every 5] [--start 0] [--end None] [--out DIR]
    python pipeline/inspect_frames.py input/<song> --times 12.5,13.0,13.5

Frames go to input/<song>/debug/frames/ by default.
"""
import argparse
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repo folder (tabtools/, pipeline/, prediction/)

from tabtools.paths import resolve


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("song", help="input/<song> (or song name)")
    ap.add_argument("--every", type=float, default=5.0, help="seconds between dumped frames")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--times", default=None, help="comma-separated explicit times (s)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--scale", type=float, default=1.0)
    a = ap.parse_args()

    song = resolve(a.song)
    out = a.out or os.path.join(song.debug_dir, "frames")
    os.makedirs(out, exist_ok=True)

    cap = cv2.VideoCapture(song.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dur = n / fps
    print(f"fps={fps:.3f} frames={n} duration={dur:.1f}s "
          f"size={int(cap.get(3))}x{int(cap.get(4))}")

    if a.times:
        times = [float(t) for t in a.times.split(",")]
    else:
        end = a.end if a.end is not None else dur
        times, t = [], a.start
        while t < end:
            times.append(t)
            t += a.every

    for t in times:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
        ok, fr = cap.read()
        if not ok:
            continue
        if a.scale != 1.0:
            fr = cv2.resize(fr, None, fx=a.scale, fy=a.scale, interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(out, f"t{t:07.2f}.png"), fr)
    print(f"wrote {len(times)} frames to {out}/")


if __name__ == "__main__":
    main()
