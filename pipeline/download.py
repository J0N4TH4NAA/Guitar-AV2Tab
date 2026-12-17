"""Step 1: download Kenneth Acoustic videos (single video or whole playlist).

Usage:
    python pipeline/download.py <youtube-url> [--max-height 720] [--no-playlist]
    python pipeline/download.py --audio [input/<song> ...]     audio of songs already downloaded
                                                     (all of them if none given)

Each video goes to input/<song>/video.mp4 with its YouTube metadata (title,
description with tuning/capo, id) in input/<song>/info.json; <song> is the
title as a folder name (see tabtools/paths.py). Songs already there are skipped.

The best audio stream of each video (usually Opus ~160 kb/s, better than the
AAC 128 kb/s track inside video.mp4) goes to input/<song>/audio.<ext>, as
downloaded (no re-encoding); cut_sections.py --audio cuts it into bars.
"""
import argparse
import json
import os
import sys

import yt_dlp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repo folder (tabtools/, pipeline/, prediction/)

from tabtools.ffmpeg_path import get_ffmpeg
from tabtools.paths import Song, all_songs, resolve, slugify


def entries(url: str, playlist: bool) -> list[str]:
    """Video URLs behind a video or playlist URL."""
    with yt_dlp.YoutubeDL({"extract_flat": "in_playlist", "quiet": True,
                           "noplaylist": not playlist}) as ydl:
        info = ydl.extract_info(url, download=False)
    if info.get("_type") == "playlist":
        return [e.get("url") or f"https://www.youtube.com/watch?v={e['id']}"
                for e in info["entries"] if e]
    return [info.get("webpage_url") or url]


def download_one(url: str, max_height: int = 720) -> Song | None:
    with yt_dlp.YoutubeDL({"quiet": True, "noplaylist": True}) as ydl:
        info = ydl.extract_info(url, download=False)
    song = Song(slugify(info.get("title") or info["id"]))
    if os.path.exists(song.video):
        print(f"  skip (already there): {song.name}")
        return None
    os.makedirs(song.input_dir, exist_ok=True)
    h = max_height
    opts = {
        # mp4 video + m4a audio, merged by ffmpeg; fall back to best single file
        "format": f"bv*[height<={h}][ext=mp4]+ba[ext=m4a]/b[height<={h}][ext=mp4]/b[height<={h}]",
        "merge_output_format": "mp4",
        "ffmpeg_location": get_ffmpeg(),
        "outtmpl": os.path.join(song.input_dir, "video.%(ext)s"),
        "writeinfojson": True,
        "noplaylist": True,
        "quiet": True,
        "noprogress": True,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([url])
    os.replace(song.inp("video.info.json"), song.info)
    print(f"  {song.name}  <- {info.get('title')}")
    download_audio(song, url)
    return song


def download_audio(song: Song, url: str | None = None, force: bool = False) -> str | None:
    """Best audio stream of the song's video -> input/<song>/audio.<ext> (as
    downloaded). url defaults to the link saved in info.json."""
    if song.audio and not force:
        print(f"  skip audio (already there): {os.path.relpath(song.audio)}")
        return song.audio
    if url is None:
        with open(song.info) as f:
            info = json.load(f)
        url = info.get("webpage_url") or f"https://www.youtube.com/watch?v={info['id']}"
    opts = {
        "format": "ba[acodec^=opus]/ba[ext=m4a]/ba",   # best audio only; no video
        "outtmpl": os.path.join(song.input_dir, "audio.%(ext)s"),
        "ffmpeg_location": get_ffmpeg(),
        "noplaylist": True,
        "quiet": True,
        "noprogress": True,
        "overwrites": force,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
    print(f"  {song.name}: audio {info.get('format_id')} ({info.get('acodec')}, "
          f"{info.get('asr')} Hz, {info.get('abr') or 0:.0f} kb/s) -> {os.path.relpath(song.audio)}")
    return song.audio


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url", nargs="*", help="video or playlist URL (or, with --audio, input/<song> folders)")
    ap.add_argument("--max-height", type=int, default=720)
    ap.add_argument("--no-playlist", action="store_true",
                    help="if the URL contains &list=..., download only the single video")
    ap.add_argument("--audio", action="store_true",
                    help="download the audio of songs already in input/ (from info.json)")
    ap.add_argument("--force", action="store_true", help="with --audio: download again")
    a = ap.parse_args()
    if a.audio:
        songs = [resolve(s) for s in a.url] or all_songs()
        failed = []
        for song in songs:
            try:
                download_audio(song, force=a.force)
            except Exception as e:
                print(f"  failed: {song.name}: {e}")
                failed.append(song.name)
        print(f"Audio for {len(songs) - len(failed)}/{len(songs)} song(s)"
              + (f"; failed: {', '.join(failed)}" if failed else ""))
        return
    if len(a.url) != 1:
        ap.error("give one video or playlist URL (or --audio)")
    new, failed = [], []
    for url in entries(a.url[0], playlist=not a.no_playlist):
        try:
            song = download_one(url, a.max_height)
            if song:
                new.append(song)
        except Exception as e:                 # keep going with the rest of a playlist
            print(f"  failed: {url}: {e}")
            failed.append(url)
    print(f"Downloaded {len(new)} new video(s) into input/" + (f"; {len(failed)} failed" if failed else ""))


if __name__ == "__main__":
    sys.exit(main())
