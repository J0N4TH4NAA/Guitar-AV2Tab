# How the model works

`models/guitar_gaps.py` turns guitar audio into notes (pitch + start + end).
`model.py` then writes those notes in the same format, and on the same bars,
as `output/<song>/labels.json`. It is the friend's model
([Guitar-Audio2Note](https://github.com/J0N4TH4NAA/Guitar-Audio2Note)) rebuilt in this repo:

* the network is the *High-resolution Piano Transcription* CRNN of Kong et al. (2020),
  from the `piano_transcription_inference` package;
* the weights are `guitar-gaps.pth` from
  [xavriley/midi-transcription-models](https://huggingface.co/xavriley/midi-transcription-models):
  the same network retrained on GAPS, a dataset of classical (nylon-string) guitar
  recordings with aligned notes (Riley et al. 2024).

`models/guitar_fl.py` is the same network with other guitar weights (`guitar-fl.pth`).

## From audio to a tab

```
input/<song>/audio_full.wav   the whole song, synced to the video (sample 0 = video time 0)
        │
 1. load ─────────── mono, resampled to 16 kHz
 2. cut into windows  10 s long, a new one every 5 s (half overlap); the last one padded with silence
 3. spectrogram ───── log-mel: 2048-sample window, hop 160 samples = 100 frames per second,
        │             229 mel bands from 30 Hz to 8 kHz
 4. network ───────── four branches, each 4 conv blocks (48→64→96→128 channels) + a 2-layer
        │             bidirectional GRU, every one giving a value per frame (10 ms) for each of
        │             88 pitches (MIDI 21–108):
        │               onset    how close this frame is to the start of a note (regression)
        │               offset   how close it is to the end of a note (regression)
        │               frame    is the pitch sounding now
        │               velocity how hard it was played
        │             then: onsets refined by a GRU that also sees velocity; frames refined by a GRU
        │             that also sees onsets and offsets
 5. stitch ────────── keep the middle half of each window (the first window also keeps its start,
        │             the last its end), so every frame comes from a window with context around it
 6. notes ─────────── an onset = a peak above 0.3 in the onset curve; its exact time comes from the
        │             shape of the peak, finer than the 10 ms frames. The note lasts until the offset
        │             curve peaks (> 0.3) or the frame curve drops below 0.1.
 7. clean-up ──────── notes shorter than 50 ms are dropped (as in the friend's repo)
        ▼
predicted/<model>/<song>/notes.json, notes.mid      pitch, start, end, velocity; no strings
        │
 8. to the label format ─ tabtools/from_midi.py:
        │   • bars, beats, sections, tempo, tuning, capo: copied from output/<song>/labels.json
        │   • each note goes into the bar it starts in; t = time from the bar start
        │   • x (place across the bar in the PDF) follows the video cursor in that bar
        │   • string/fret (the model gives none): the fret closest to the previous note (see Fingering);
        │     notes sounding together get different strings; notes no string can play are left out
        ▼
predicted/<model>/<song>/labels.json, labels.jams, labels.pdf   (same format as output/<song>/)
predicted/<model>/<song>/compare.html                           labels vs this prediction
predicted/compare_<song>.html                                               labels vs every prediction
```

## Fingering

A pitch can usually be played on 2–4 strings (E4: open high e, B string fret 5, G string
fret 9), and the network only gives pitches, so step 8 has to choose. It never changes which
notes are predicted, only where they are played.

Used: **default**, the string whose fret is closest to the previous note's fret. Its weakness:
once it climbs it stays high, so late in a song notes can drift up the neck.

Two more methods are implemented in `tabtools/from_midi.py` but switched off for now
(not in `FINGERINGS`):

| method | rule |
|---|---|
| `lowest` | each note at its lowest playable fret |
| `dp` | the cheapest positions over the whole song (Viterbi): 0.3 per fret + 5 per fret of stretch beyond 3, 1 per fret the hand moves |

Given the correct pitches from the labels (so only the fingering is tested), the share put
on the labels' string and fret:

| song | highest fret in the labels | default | lowest | dp |
|---|---|---|---|---|
| Attention | 8 | 76% | 99% | 99% |
| Castle on the Hill | 5 | 100% | 100% | 100% |
| Paradise | 5 | 99% | 99% | 99% |
| Somethin' Stupid | 7 | 98% | 98% | 98% |
| Thriller | 5 | 84% | 98% | 99% |
| all 5 | | 91% | 99% | 99% |

## Offset: label times vs the sound

The labels are read from the picture: each note's time is the moment the video's cursor
reaches it. The model hears the audio, so its times are when the note sounds. In these videos
the cursor reaches a note a little **before** it is heard, by the same amount all through a
song. Without correcting this, a predicted note that is right in pitch can be too late to
match its label note.

`sync_labels.py` ([tabtools/sync.py](../tabtools/sync.py)) measures this lag for each song from the
**labels and the audio only**; the model is not involved:

1. **Rough lag, from the pitches.** When a note is played, the sound at that note's pitch gets
   louder. For every lag from −300 to +300 ms (10 ms steps), all label notes are moved by that
   lag, and for each one we measure how much its own pitch gets louder at that moment. The lag
   where this is largest on average is the rough answer. Using each note's own pitch stops a
   steady rhythm from lining up one beat too early or late.
2. **Fine lag, from the attacks.** The pitch measurement uses an 85 ms window, so it is a bit
   blurry in time. The answer is refined with the attack curve (how suddenly the sound changes,
   21 ms window): the best lag within 40 ms of the rough one.

Every label time is then moved by the lag and written to `output/<song>/labels_synced.json`
(and `.jams`): the same tab on the audio's clock.

| Song | Lag (the sound comes this long after the cursor) |
|---|---|
| Attention | +30 ms |
| Believer | +60 ms |
| Blinding Lights | +40 ms |
| Castle on the Hill | +20 ms |
| From the Start | +70 ms |
| Glimpse of Us | +110 ms |
| Paradise | +80 ms |
| Shape of You | +50 ms |
| Somethin' Stupid | +190 ms |
| Thriller | +170 ms |

The same lag holds from the start of each song to its end and at every position in the bar,
and after syncing, moving the prediction any further gains at most 10 ms.

`labels_synced.json` is the default: `model.py` builds every prediction on it and scores
against it (it runs `sync_labels.py` first if needed).
The lag is a property of the labels (how the video draws its cursor), not of the model: used on
new audio without labels, the model needs no offset.

## How results are scored

A predicted note **matches** a label note when the pitch is the same and the onsets are at
most 100 ms apart; each note matches at most once (closest pairs first).

* **matched / missed / extra**: label notes found / label notes not found / predicted notes
  that match no label note.
* **precision** = matched ÷ predicted notes; **recall** = matched ÷ label notes.
* The same again counting only matches on the **same string and fret**. The model gives no
  strings, so this adds the fingering choice of step 8.

Each report (`predicted/<result>/<song>/compare.html`) shows, in order: what the prediction
contains, the notes (matched/missed/extra table, precision, recall, and which string each
matched note is on in the labels vs the prediction), the techniques (in labels, predicted,
correct, missed, false, precision, recall), the tabs side by side, and bar by bar.

## Results

Scored against `labels_synced.json` (`predicted/guitar_gaps/`):

| | Label notes | Predicted | Precision / recall | Recall + string and fret |
|---|---|---|---|---|
| Attention | 883 | 880 | 95% / 95% | 73% |
| Believer | 802 | 818 | 95% / 97% | 82% |
| Blinding Lights | 754 | 759 | 97% / 98% | 98% |
| Castle on the Hill | 1131 | 1091 | 92% / 89% | 89% |
| From the Start | 659 | 652 | 94% / 93% | 69% |
| Glimpse of Us | 786 | 792 | 91% / 92% | 86% |
| Paradise | 898 | 917 | 95% / 97% | 96% |
| Shape of You | 1158 | 1144 | 96% / 94% | 94% |
| Somethin' Stupid | 718 | 731 | 91% / 92% | 91% |
| Thriller | 1085 | 1077 | 97% / 97% | 90% |

The model is not trained here, so all 10 songs are a test for it. On Attention and From the
Start the string choice loses the most (95% → 73%, 93% → 69%): the default fingering often puts a
note on the next thicker string, higher up the neck (e.g. 76 notes of the 1st string on the 2nd).

A bar-by-bar mode (the model hearing one bar clip at a time) was tried and removed: it heard
71% instead of 78% on Attention, losing mostly notes near the end of each bar.

## What it does not do

* **Strings and frets** are not predicted: step 8 chooses them.
* **Chords, ties, rests** are not predicted. Playing techniques are added afterwards with
  `--techniques` (TECHNIQUES.md).
* **Timing**: label times come from the video cursor, which runs 20–190 ms ahead of the sound.
  `sync_labels.py` corrects the labels for this (see "Offset"); the model itself is on time.
* **Pitch range** is the piano's (MIDI 21–108), so it can output notes no guitar plays;
  those are left out in step 8.
* **Domain**: trained on classical nylon-string guitar; the videos are steel-string acoustic.

## Files and commands

| file | role |
|---|---|
| `models/guitar_gaps.py` | steps 1–7 (runs in `.venv-models`, setup in `models/README.md`) |
| `tabtools/from_midi.py` | step 8 |
| `prediction/model.py` | runs both, then the comparison (`--techniques`: TECHNIQUES.md) |
| `pipeline/sync_labels.py`, `tabtools/sync.py` | the offset: `labels_synced.json` |
| `prediction/compare_model.py` | `compare.html`, `predicted/compare_<song>.html`, `predicted/index.html` |

```
python3 prediction/model.py guitar_gaps attention_charlie_puth
python3 prediction/model.py guitar_gaps attention_charlie_puth --techniques
```
