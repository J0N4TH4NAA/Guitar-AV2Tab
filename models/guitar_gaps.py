"""Model "guitar_gaps": audio -> guitar notes with a CRNN (onsets/offsets/frames/velocity).

Rebuilt from the friend's Guitar-Audio2Note (github.com/J0N4TH4NAA/Guitar-Audio2Note,
hf_midi_transcription/model.py): the network and code are piano_transcription_inference
(Kong et al., "High-resolution piano transcription"), and the weights are
guitar-gaps.pth from huggingface.co/xavriley/midi-transcription-models, trained on the
GAPS classical-guitar dataset (Riley et al. 2024). Downloaded once (~95 MB) into the
Hugging Face cache. Notes shorter than --min-duration are dropped, as in their clean-up.

Runs in .venv-models (models/requirements.txt); model.py starts it:
    .venv-models/bin/python models/guitar_gaps.py --audio input/<song>/audio_full.wav --out <dir>
-> <dir>/notes.json   {"model", "weights", "settings", "notes": [{"start", "end", "midi", "velocity"}],
                       "short_notes": [...]}   notes shorter than --min-duration, kept apart
                       (the prediction ignores them; tabtools/techniques.py looks for grace notes in them)
   <dir>/notes.mid    the same notes as MIDI
Times are seconds of the audio given (= video seconds for audio_full.wav).
"""
from __future__ import annotations

import argparse
import json
import os

WEIGHTS_REPO = "xavriley/midi-transcription-models"
WEIGHTS = "guitar-gaps.pth"


def load_model(weights: str, device: str, batch_size: int):
    from huggingface_hub import hf_hub_download
    from piano_transcription_inference import PianoTranscription, sample_rate

    ckpt = hf_hub_download(repo_id=WEIGHTS_REPO, filename=weights)
    return PianoTranscription("Regress_onset_offset_frame_velocity_CRNN", device=device,
                              checkpoint_path=ckpt, segment_samples=10 * sample_rate,
                              batch_size=batch_size)


def notes_of(model, path: str, offset: float = 0.0, midi_path: str | None = None) -> list[dict]:
    """All notes the network finds in one audio file, times shifted by offset (s)."""
    import librosa
    from piano_transcription_inference import sample_rate

    audio, _ = librosa.load(path, sr=sample_rate, mono=True)
    result = model.transcribe(audio, midi_path)
    return [{"start": round(float(e["onset_time"]) + offset, 4),
             "end": round(float(e["offset_time"]) + offset, 4),
             "midi": int(e["midi_note"]), "velocity": int(e["velocity"])}
            for e in result["est_note_events"]]


def transcribe(audio_path: str, out_dir: str, weights: str = WEIGHTS, device: str = "cpu",
               min_duration: float = 0.05, batch_size: int = 8, name: str = "guitar_gaps") -> str:
    """The whole audio file at once -> <out_dir>/notes.json + notes.mid."""
    import time

    t0 = time.time()
    model = load_model(weights, device, batch_size)
    os.makedirs(out_dir, exist_ok=True)
    notes = notes_of(model, audio_path, 0.0, os.path.join(out_dir, "notes.mid"))
    order = lambda n: (n["start"], n["midi"])                            # noqa: E731
    kept = sorted((n for n in notes if n["end"] - n["start"] >= min_duration), key=order)
    short = sorted((n for n in notes if n["end"] - n["start"] < min_duration), key=order)
    out = os.path.join(out_dir, "notes.json")
    with open(out, "w") as f:
        json.dump({"model": name, "weights": f"{WEIGHTS_REPO}/{weights}", "audio": audio_path,
                   "settings": {"device": device, "min_duration": min_duration,
                                "notes_before_cleanup": len(notes),
                                "seconds": round(time.time() - t0, 1)},
                   "notes": kept, "short_notes": short}, f, indent=1)
    print(f"{len(notes)} notes transcribed, {len(kept)} kept (>= {min_duration} s) -> {out}")
    return out


def main(name: str = "guitar_gaps", weights: str = WEIGHTS):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio", required=True, help="one audio file (the whole song)")
    ap.add_argument("--out", required=True, help="folder for notes.json + notes.mid")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    ap.add_argument("--min-duration", type=float, default=0.05)
    a = ap.parse_args()
    transcribe(a.audio, a.out, weights, a.device, a.min_duration, name=name)


if __name__ == "__main__":
    main()
