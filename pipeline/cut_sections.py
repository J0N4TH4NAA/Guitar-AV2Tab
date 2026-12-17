"""Step 3: cut a song's video into one clip per bar, using input/<song>/timestamps.json.

Usage:
    python pipeline/cut_sections.py input/<song> [--crop-guitar] [--sections 3-7,10] [--no-audio] [--crf 18]
    python pipeline/cut_sections.py input/<song> --audio [--sections 3-7]
    python pipeline/cut_sections.py input/<song> --full-audio
    python pipeline/cut_sections.py --all [--crop-guitar | --audio]

Default output is the full frame with audio in input/<song>/clips/ (for
checking that the cursor sweeps exactly one bar). --crop-guitar keeps only
the guitar video (rows [0, guitar_h)), i.e. the model input, in
input/<song>/clips_guitar/.

Each clip contains frames [start_frame, end_frame) and is re-encoded with
libx264 so the cut is frame accurate. Clips are named sec###[_occ#].mp4 (the
names the labels refer to), with a manifest.csv beside them.

--audio cuts input/<song>/audio.<ext> (download.py --audio) into
input/<song>/clips_audio/sec###[_occ#].wav: the same bars, the same names,
16-bit PCM at the audio's own rate, cut to the sample (the time span of frames
[start_frame, end_frame)). The downloaded stream is first aligned to the audio
track inside video.mp4 by cross-correlation, so the WAV clips are in sync with
the video clips; the offset found is in the manifest. (YouTube's Opus stream
decodes ~36 ms earlier than its AAC stream; --no-sync keeps the Opus timing.)

--full-audio writes the same synced audio uncut, as input/<song>/audio_full.wav
(sample 0 = video time 0, as long as the video): the input for models that take
a whole song (model.py), so the note times they return are video times.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import wave

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repo folder (tabtools/, pipeline/, prediction/)

from tabtools.ffmpeg_path import get_ffmpeg
from tabtools.paths import Song, all_songs, clip_name, resolve


def parse_ranges(spec: str | None) -> set[int] | None:
    if not spec:
        return None
    out = set()
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return out


def cut(song: Song, crop_guitar: bool = False, sections: set[int] | None = None,
        audio: bool = True, crf: int = 18) -> str:
    with open(song.timestamps) as f:
        ts = json.load(f)
    fps = ts["fps"]
    out_dir = song.clips_dir(crop_guitar)
    os.makedirs(out_dir, exist_ok=True)
    ff = get_ffmpeg()
    vf = None
    if crop_guitar:
        x, y, w, h = ts["guitar_roi"]
        vf = f"crop={w}:{h}:{x}:{y}"

    rows = []
    todo = [s for s in ts["sections"] if sections is None or s["section"] in sections]
    for i, s in enumerate(todo, 1):
        n = s["end_frame"] - s["start_frame"]
        if n <= 0:
            continue
        name = clip_name(s["section"], s.get("occurrence", 1))
        path = os.path.join(out_dir, name)
        ss = max(0.0, (s["start_frame"] - 0.5) / fps)     # half-frame margin: first frame = start_frame
        cmd = [ff, "-y", "-loglevel", "error", "-ss", f"{ss:.6f}", "-i", song.video,
               # -frames:v fixes the exact video length; -t (+0.5 frame slack so it never
               # truncates the last video frame) bounds the audio
               "-frames:v", str(n), "-t", f"{(n + 0.5) / fps:.6f}"]
        if vf:
            cmd += ["-vf", vf]
        cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p"]
        cmd += ["-c:a", "aac", "-b:a", "128k"] if audio else ["-an"]
        cmd += ["-movflags", "+faststart", path]
        subprocess.run(cmd, check=True)
        rows.append([name, s["section"], s.get("occurrence", 1), s["start_frame"], s["end_frame"],
                     n, s["start_time"], s["end_time"], ";".join(s.get("flags", []))])
        print(f"\r  [{i}/{len(todo)}] {name} ({n} frames)", end="", flush=True)
    print()
    # merge with an existing manifest (cutting only --sections keeps the other rows)
    manifest = os.path.join(out_dir, "manifest.csv")
    header = ["file", "section", "occurrence", "start_frame", "end_frame", "n_frames",
              "start_time", "end_time", "flags"]
    merged = {}
    if sections is not None and os.path.exists(manifest):
        with open(manifest, newline="") as f:
            merged = {r[0]: r for r in list(csv.reader(f))[1:] if r}
    merged.update({r[0]: r for r in rows})
    with open(manifest, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(sorted(merged.values(), key=lambda r: int(r[3])))      # by start frame
    print(f"  {len(rows)} clips -> {os.path.relpath(out_dir)}/ (manifest.csv: {len(merged)} clips)")
    return out_dir


# --------------------------------------------------------------------------- audio clips
SYNC_RATE = 8000        # Hz: rate the two audio tracks are compared at
SYNC_SECONDS = 90       # compared over the first ... s
MAX_OFFSET = 2.0        # s: largest offset searched


def decode(path: str, rate: int | None = None, channels: int | None = None,
           seconds: float | None = None) -> tuple[np.ndarray, int]:
    """(samples [n, channels] int16, rate) of a file's first audio stream."""
    ff = get_ffmpeg()
    if rate is None:                       # keep the stream's own rate
        probe = subprocess.run([ff, "-hide_banner", "-i", path], capture_output=True, text=True).stderr
        m = re.search(r"Audio:.*?(\d+) Hz", probe)
        rate = int(m.group(1)) if m else 48000
    if channels is None:
        probe = subprocess.run([ff, "-hide_banner", "-i", path], capture_output=True, text=True).stderr
        channels = 1 if re.search(r"Audio:.*\bmono\b", probe) else 2
    cmd = [ff, "-v", "error", "-i", path, "-map", "0:a:0"]
    if seconds:
        cmd += ["-t", str(seconds)]
    cmd += ["-f", "s16le", "-acodec", "pcm_s16le", "-ar", str(rate), "-ac", str(channels), "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.int16).reshape(-1, channels), rate


def find_offset(ref_path: str, other_path: str, max_offset: float = MAX_OFFSET,
                seconds: float = SYNC_SECONDS) -> tuple[float, float]:
    """(offset_s, confidence): a sound at time t in ref_path is at t + offset_s in
    other_path (searched within +-max_offset); confidence = normalised correlation
    peak (1 = identical, below ~0.5 = probably not the same recording)."""
    a, _ = decode(ref_path, SYNC_RATE, 1, seconds)
    b, _ = decode(other_path, SYNC_RATE, 1, seconds + max_offset)
    a = a[:, 0].astype(np.float64)
    b = b[:, 0].astype(np.float64)
    a -= a.mean()
    b -= b.mean()
    n = 1 << int(np.ceil(np.log2(len(a) + len(b))))
    xc = np.fft.irfft(np.fft.rfft(b, n) * np.conj(np.fft.rfft(a, n)), n)
    m = int(max_offset * SYNC_RATE)
    lags = np.r_[np.arange(0, m + 1), np.arange(-m, 0)]
    vals = np.r_[xc[:m + 1], xc[-m:]]
    k = int(np.argmax(vals))
    # sub-sample peak (parabola through the 3 samples around it)
    i = k if k <= m else n - (len(vals) - k)
    y0, y1, y2 = xc[i - 1], xc[i], xc[(i + 1) % n]
    frac = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) if (y0 - 2 * y1 + y2) != 0 else 0.0
    lag = lags[k] + frac
    if lag >= 0:
        seg_a, seg_b = a, b[int(lag):int(lag) + len(a)]
    else:
        seg_a, seg_b = a[int(-lag):], b[:len(a) + int(lag)]
    k_len = min(len(seg_a), len(seg_b))
    conf = vals[k] / (np.linalg.norm(seg_a[:k_len]) * np.linalg.norm(seg_b[:k_len]) + 1e-9)
    return lag / SYNC_RATE, float(conf)


def audio_offset(song: Song) -> tuple[float, float]:
    """(offset_s, confidence): a sound at video time t is at t + offset_s in
    audio.<ext>; confidence = normalised correlation peak (1 = identical)."""
    return find_offset(song.video, song.audio)


def write_full_audio(song: Song, sync: bool = True) -> str:
    """input/<song>/audio_full.wav: the whole downloaded audio moved onto the video's
    clock (sample 0 = video time 0), so a model's note times are video times."""
    if not song.audio:
        raise SystemExit(f"[{song.name}] no audio file - run: python pipeline/download.py --audio input/{song.name}")
    offset, conf = audio_offset(song) if sync else (0.0, 1.0)
    if sync and conf < 0.5:
        print(f"  WARNING: {os.path.basename(song.audio)} does not match the video's audio well - check it")
    pcm, rate = decode(song.audio)
    n_video = len(decode(song.video, SYNC_RATE, 1)[0]) * rate // SYNC_RATE   # video audio length
    shift = int(round(offset * rate))
    out = np.zeros((n_video, pcm.shape[1]), np.int16)                 # zeros outside the file
    lo, hi = max(0, -shift), min(n_video, len(pcm) - shift)
    if hi > lo:
        out[lo:hi] = pcm[lo + shift:hi + shift]
    with wave.open(song.audio_full, "wb") as w:
        w.setnchannels(pcm.shape[1])
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(out.tobytes())
    print(f"[{song.name}] audio_full.wav: {n_video / rate:.2f} s, {rate} Hz, {pcm.shape[1]} ch, "
          f"offset {offset * 1000:+.2f} ms applied (correlation {conf:.2f})")
    return song.audio_full


def cut_audio(song: Song, sections: set[int] | None = None, sync: bool = True) -> str:
    if not song.audio:
        raise SystemExit(f"[{song.name}] no audio file - run: python pipeline/download.py --audio input/{song.name}")
    with open(song.timestamps) as f:
        ts = json.load(f)
    fps = ts["fps"]
    offset, conf = audio_offset(song)
    print(f"[{song.name}] {os.path.basename(song.audio)} vs the video's audio: offset "
          f"{offset * 1000:+.2f} ms (correlation {conf:.2f})" + ("" if sync else " - not applied"))
    if not sync:
        offset = 0.0
    elif conf < 0.5:
        print("  WARNING: the downloaded audio does not match the video's audio well - check it")
    pcm, rate = decode(song.audio)
    out_dir = song.audio_clips_dir
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    todo = [s for s in ts["sections"] if sections is None or s["section"] in sections]
    for s in todo:
        if s["end_frame"] <= s["start_frame"]:
            continue
        a = int(round((s["start_frame"] / fps + offset) * rate))
        b = int(round((s["end_frame"] / fps + offset) * rate))
        clip = np.zeros((b - a, pcm.shape[1]), np.int16)          # zeros outside the file
        lo, hi = max(a, 0), min(b, len(pcm))
        if hi > lo:
            clip[lo - a:hi - a] = pcm[lo:hi]
        name = clip_name(s["section"], s.get("occurrence", 1), "wav")
        with wave.open(os.path.join(out_dir, name), "wb") as w:
            w.setnchannels(pcm.shape[1])
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes(clip.tobytes())
        rows.append([name, s["section"], s.get("occurrence", 1), s["start_frame"], s["end_frame"],
                     a, b, rate, s["start_time"], s["end_time"], round(offset, 6),
                     ";".join(s.get("flags", []))])
    manifest = os.path.join(out_dir, "manifest.csv")
    header = ["file", "section", "occurrence", "start_frame", "end_frame", "start_sample",
              "end_sample", "sample_rate", "start_time", "end_time", "audio_offset_s", "flags"]
    merged = {}
    if sections is not None and os.path.exists(manifest):
        with open(manifest, newline="") as f:
            merged = {r[0]: r for r in list(csv.reader(f))[1:] if r}
    merged.update({r[0]: r for r in rows})
    with open(manifest, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(sorted(merged.values(), key=lambda r: int(r[3])))
    print(f"  {len(rows)} clips ({rate} Hz, {pcm.shape[1]} ch) -> {os.path.relpath(out_dir)}/")
    return out_dir


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("songs", nargs="*", help="input/<song> folders (or song names)")
    ap.add_argument("--all", action="store_true", help="every song in input/")
    ap.add_argument("--crop-guitar", action="store_true", help="keep only the guitar video region")
    ap.add_argument("--audio", action="store_true",
                    help="cut input/<song>/audio.<ext> into clips_audio/*.wav instead of video")
    ap.add_argument("--full-audio", action="store_true",
                    help="write input/<song>/audio_full.wav (whole song, synced) instead of clips")
    ap.add_argument("--no-sync", action="store_true",
                    help="with --audio/--full-audio: do not align the audio to the video's own audio track")
    ap.add_argument("--sections", help="e.g. 1-5,9 (default: all)")
    ap.add_argument("--no-audio", action="store_true")
    ap.add_argument("--crf", type=int, default=18)
    a = ap.parse_args()
    songs = all_songs() if a.all else [resolve(s) for s in a.songs]
    if not songs:
        ap.error("give input/<song> folders or --all")
    for s in songs:
        if a.full_audio:
            write_full_audio(s, not a.no_sync)
        elif a.audio:
            if not os.path.exists(s.timestamps):
                print(f"[{s.name}] no timestamps yet - skipped (run extract_timestamps.py)")
                continue
            cut_audio(s, parse_ranges(a.sections), not a.no_sync)
        else:
            cut(s, a.crop_guitar, parse_ranges(a.sections), not a.no_audio, a.crf)


if __name__ == "__main__":
    main()
