# Models

Each `<model>.py` here turns audio into notes (pitch + start/end time). `prediction/model.py`
runs it on a song's audio and turns the notes into
`predicted/<model>/<song>/labels.json/.jams/.pdf`, on the same bars as
`output/<song>/` (settings: `docs/MODEL.md`).

| model | what | weights |
|---|---|---|
| `guitar_gaps` | CRNN note transcription (Kong et al., piano_transcription_inference), guitar weights trained on GAPS (classical guitar, Riley et al. 2024) | `guitar-gaps.pth` |
| `guitar_fl` | the same network, weights trained on the Francois Leduc guitar dataset | `guitar-fl.pth` |

Both are rebuilt from the friend's repo
[J0N4TH4NAA/Guitar-Audio2Note](https://github.com/J0N4TH4NAA/Guitar-Audio2Note)
(`hf_midi_transcription/model.py` + the short-note clean-up of `guitar2tab/clean.py`).
The weights download once (~95 MB each) from
[xavriley/midi-transcription-models](https://huggingface.co/xavriley/midi-transcription-models)
into the Hugging Face cache. Their MIDI → tab step (gtrsnipe) is not used: strings and
frets are chosen by `tabtools/from_midi.py`.

## Setup (once)

```
/Library/Frameworks/Python.framework/Versions/3.12/bin/python3 -m venv .venv-models
.venv-models/bin/pip install -r models/requirements.txt
```

`.venv-models` is separate from the main environment because of torch. The pins in
`requirements.txt` fit an Intel Mac (torch 2.2.2 is the last build for it and needs NumPy 1.x).

## Adding a model

Write `models/<name>.py` that takes `--audio <wav> --out <dir> --device cpu --min-duration S`
and writes `<dir>/notes.json`:

```json
{"model": "<name>", "weights": "...", "settings": {...},
 "notes": [{"start": 12.345, "end": 12.61, "midi": 64, "velocity": 80}]}
```

Times in seconds of the audio given. Then `python prediction/model.py <name> <song>`.
