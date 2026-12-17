# Vision

The audio model hears pitches, not strings: most notes can be played in 2–3 places on the
neck, and the fret closest to the previous note is only a guess. The video shows where the
fretting hand is. This step reads the hand in a few frames per clip and moves each predicted
note to the place the hand is holding. Pitches and times are not changed.

```
video.mp4 ─► vision (a few frames per clip) ─► vision.json ──┐
audio_full.wav ─► model ─► notes.json ─► techniques ─────────┴─► strings and frets ─► labels.json
```

## How to run

```
.venv-vision/bin/pip install -r vision/requirements.txt          (once, see the file)
python3 prediction/model.py guitar_gaps attention_charlie_puth --techniques --vision
  -> predicted/guitar_gaps_tech_vision/attention_charlie_puth/   (+ vision.json)
```

`--per-clip 8` (the default) sets the frames per clip. The vision part runs in its own environment
(`.venv-vision`), like the audio model in `.venv-models`. The weights are
`models/fretboard_segmentation.pt` (from the teammate's `vision_module`, not in git).

## What vision reads in a frame

The teammate's `vision_module`, rebuilt in `vision/`:

| Step | File | What it does |
|---|---|---|
| 1 | `fretboard.py` | A YOLO model finds the neck and the nut; the neck is straightened into a flat rectangle, nut on the right |
| 2 | `hand.py` | A hand model (RTMPose) finds 21 points of the hand: the fingertips and the joints |
| 3 | `frets.py`, `strings.py` | The fret wires and the 6 strings, from straight edges in the picture |
| 4 | `buffer.py` | Each string: a fingertip on it → the fret left of that finger; no finger → open (0); hidden by the hand → x |

The result per frame is the **buffer**: `{"6": 0, "5": 4, "4": 3, "3": 0, "2": 2, "1": 0}`, string 6 (low E)
to string 1 (high E). Frets are counted from the nut. The capo is not seen, so it is
subtracted afterwards: with the capo on fret 1, a finger at fret 3 is tab fret 2.

One change from the original: a frame where no fretting hand is found gives x on every
string, instead of "all open" (a confident wrong answer).

## Which frames

`vision/run_vision.py` takes each clip (bar) and reads 8 frames spread evenly over it, about
0.35 s apart, so every note is within ~0.17 s of a frame. The frames come from `video.mp4`, cut
to the guitar area (the same area as `clips_guitar`). Their times are video times, the same
clock as the audio the model hears. Attention: 87 bars → 694 frames, about 8 minutes on this Mac.

Why 8 and not 4: a frame further than ~0.25 s from a note shows the right fret less often (the
hand has moved on), and with 4 frames a quarter of the notes had no read frame within 0.4 s.

## Correcting the notes

For each predicted note (in `tabtools/from_midi.py`):

1. Its playable places: for a B3 with the capo on 1, string 2 open, string 3 fret 3, string 4 fret 8, ...
2. The nearest frame within 0.4 s that vision could read.
3. A place **agrees** when the frame holds that fret on that string.
4. One place agrees: the note goes there. Several: a fretted place wins over an open string
   (a finger seen there is stronger than "no finger"). None, or no frame: the note keeps its
   place (the fret closest to the previous note).

Two notes played together still go on different strings.

## Results (Attention)

| | Without vision | 4 frames per clip | 8 frames per clip |
|---|---|---|---|
| Notes on the right string and fret (recall) | 641 / 883 = 73% | 707 / 883 = 80% | **742 / 883 = 84%** |
| Moved notes (in the labels) now right | — | 66 / 66 | **101 / 101** |

What vision did with the 880 predicted notes (8 frames per clip):

| | Notes | What happens |
|---|---|---|
| No read frame within 0.4 s | 92 | kept |
| The frame agrees with none of the note's places | 355 | kept |
| The frame agrees with the place it already had | 329 | kept: vision confirms the guess |
| The frame agrees with another place | **104** | moved there |

Vision on its own is much less sure: at the label notes, the nearest frame shows the labels' fret
on that string 55% of the time. It works as a correction because a note only moves when the
frame agrees with one of its few playable places, and a wrong reading rarely agrees with one.

## Things to keep in mind

- **26% of the frames find no fretting hand** (183 of 694). Notes near those frames keep their
  guessed place.
- **355 notes have a frame that agrees with none of their places.** Those are the readings that
  are off; they change nothing.
- **Only Attention so far.** Other songs have other capos, guitars and camera angles.
- Known limits of the vision part (from the teammate's README): pressing and muting look the
  same, barre chords are mostly missed, and the capo is not detected (here it is taken from the
  labels' `capo`).
