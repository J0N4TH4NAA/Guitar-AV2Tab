# Kenneth Acoustic video → (clip, tab) pairs

Input: the guitar video cut at every numbered bar of the running tab.
Output: the tab shown in the video for each of those clips, as data.

```
input/<song>/                  everything about the video and how it was cut
    video.mp4  info.json       download.py
    timestamps.json/.csv       bar boundaries            (extract_timestamps.py)
    strip.npz                  stitched tab + cursor     (extract_timestamps.py, read by extract_labels.py)
    clips/sec###.mp4           one clip per bar, full frame + audio, for checking   (cut_sections.py)
    clips_guitar/sec###.mp4    the same, guitar area only = model input             (cut_sections.py --crop-guitar)
    audio.webm                 best audio stream (Opus 48 kHz)                      (download.py --audio)
    clips_audio/sec###.wav     the same bars, audio only = model input, sample exact (cut_sections.py --audio)
    audio_full.wav             the whole song, synced, sample 0 = video time 0 = model input (cut_sections.py --full-audio)
    debug/                     checking images (only with --debug)
output/<song>/
    labels.json  labels.jams   the tab per clip          (extract_labels.py)
    labels.pdf                 drawn from labels.json    (render_labels.py)
    labels_synced.json/.jams   the same tab on the audio's clock (sync_labels.py)

predicted/<model>[_tech][_vision]/<song>/  a model's prediction, same files as output/<song>/ + compare.html

pipeline/                      video -> labels
    download.py                step 1: video + audio
    extract_timestamps.py      step 2: bar boundaries
    cut_sections.py            step 3: clips, audio_full.wav
    extract_labels.py          step 4: labels.json
    render_labels.py           step 5: labels.pdf
    sync_labels.py             step 6: labels_synced.json (docs/MODEL.md, "Offset")
    run_pipeline.py            steps 2-6 for every song
    teach_glyphs.py            teach the tab reader new symbols (see Checks)
    inspect_frames.py          dump frames (for looking at a new video)
prediction/                    audio -> prediction, scored against the labels
    model.py                   run a model -> predicted/<model>[_tech][_vision]/<song>/
    compare_model.py           the reports: compare.html, predicted/compare_<song>.html, predicted/index.html
    train_techniques.py        train the technique classifiers -> models/techniques.pkl (--test <songs> = held-out songs)
    tune_techniques.py         tune the old technique rules (used only without classifiers)
models/                        the models: <model>.py = audio -> notes (run in .venv-models); techniques.pkl
vision/                        video -> which fret each string is held at (run in .venv-vision)
    run_vision.py              a few frames per clip -> vision.json; buffer.py, fretboard.py, hand.py, frets.py, strings.py
tabtools/                      shared code (paths, layout/cursor detection, glyph reader, label I/O, MIDI, audio, techniques)
docs/
    MODEL.md                   how the model works, results
    TECHNIQUES.md              playing techniques added to the prediction (--techniques)
    VISION.md                  strings and frets corrected from the video (--vision)
    usage.txt                  every command
```

`<song>` is the video title as a folder name, e.g. *Somethin' Stupid (Easy
Version) - Frank Sinatra & Nancy Sinatra* → `somethin_stupid_frank_sinatra_nancy_sinatra`.
Setup: `pip install -r requirements.txt` (Python 3.12). Commands: `docs/usage.txt`.

## Matching inputs and labels

`output/<song>/labels.json → measures[i].clip` (e.g. `sec009.mp4`) is the clip
of that bar in `input/<song>/clips/` and `input/<song>/clips_guitar/`, and
`sec009.wav` in `input/<song>/clips_audio/`. All three
come from `input/<song>/timestamps.json`: bar *x* runs from the last frame
where the cursor is still before barline *x* to the last frame before barline *x+1*.

The WAV clips cover exactly the time of those frames (16-bit PCM, 48 kHz
stereo, consecutive clips touch with no gap). The separately downloaded audio
is aligned to the audio track inside `video.mp4` first, so it is in sync with
the video clips (YouTube's Opus stream decodes ~36 ms earlier than its AAC
track; `cut_sections.py --audio --no-sync` keeps the Opus timing instead).

## Label format (`labels.json`, `"format": "kenneth-tab"`)

| key | content |
|---|---|
| `meta` | title, song, video_id, fps, tuning (low→high), open_midi, capo, tempo_bpm, time_signature, clips (folders), flags |
| `measures[]` | one per clip, in playing order: `number` (bar number in the video), `occurrence` (repeats), `clip`, `start_frame`/`end_frame`, `start_s`/`end_s`, `part` (Intro, Verse 1…), `barline_left/right`, `width_px`, `notes`, `marks`, `chords`, `flags` |
| `measures[].notes[]` | `string` (0 = low E … 5 = high e), `fret` (relative to the capo, any number of digits), `midi`, `t` (s from the clip start), `dur`, `grace`, `slide` (/ or \ to the next note), `slide_in` / `slide_out` (`"up"`/`"down"`: /5, \5, 5/, 5\ with no other note), `legato` (arc to the next note), `tie`, `x` (0–1 across the bar on screen) |
| `measures[].marks[]` | `dead` (x, no pitch), `tied` ((n), held, not struck), `rest` (`value` 4 = quarter, 8 = eighth, …; no string) |
| `measures[].chords[]` | `label` (Harte, e.g. `E:min`), `text` (as printed), `t`, `x` |
| `notes`, `marks`, `chords`, `beats`, `sections` | the same on the song timeline (video seconds) |

`labels.jams` holds the same data in GuitarSet layout (one `note_midi`
annotation per string, `beat`, `tempo`, `chord`, `segment_open`); the rest is
in its sandboxes. `tabtools.labelio.to_jams` / `from_jams` convert losslessly.

Measured vs inferred: onsets are the moment the cursor crosses each glyph
(exact to the video); durations run to the next onset (the tab shows no
rhythm); beats split each bar evenly.

## Models: predicted tabs next to the labels

A model listens to `input/<song>/audio_full.wav` and its result is written in
the **same format, on the same bars**, as `output/<song>/`:

```
input/<song>/audio_full.wav        what the model hears (whole song, synced: sample 0 = video time 0)
output/<song>/                     the labels, read from the video
    labels.json  labels.jams  labels.pdf
predicted/<model>/<song>/   the prediction, same three files, scored against labels_synced.json
predicted/<model>_tech/<song>/      + playing techniques
    labels.json  labels.jams  labels.pdf
    compare.html                   labels vs prediction: scores, both tabs side by side, bar by bar
    notes.json  notes.mid          what the model itself returned (pitch + time only)
predicted/compare_<song>.html      labels vs every prediction for the song
predicted/index.html               every result x song in one table
```

```
python prediction/model.py guitar_gaps attention_charlie_puth     # one song
python prediction/model.py guitar_gaps attention_charlie_puth --techniques      # + playing techniques (docs/TECHNIQUES.md)
python prediction/model.py guitar_gaps attention_charlie_puth --techniques --vision   # + strings/frets from the video (docs/VISION.md)
python prediction/model.py guitar_gaps --all                      # every song
python prediction/model.py guitar_gaps <song> --midi notes.mid    # someone else's MIDI for that song, no model run
```

Models are scripts in `models/` (`models/README.md`: what each is, setup of
`.venv-models`; `docs/MODEL.md`: how the model works and its results). A model only predicts notes (pitch + time). Bars, beats,
sections, tempo, tuning and capo are copied from `output/<song>/labels.json`,
and strings/frets are chosen afterwards (`tabtools/from_midi.py`: the fret closest to the previous note).

In the reports a predicted note **matches** a label note when it has the same pitch and
starts within 100 ms. **Precision** = matched ÷ predicted notes, **recall** = matched ÷ label
notes; recall is also given counting only matches on the same string and fret.

## Checks

* `--debug` writes `input/<song>/debug/boundaries_*.png` (every cut point) and
  `labels_overlay.png` (what was read on the stitched tab).
* `meta.flags` lists uncertain glyphs and chord names the canvas and the chord
  box read differently. An uncertain glyph that may be a note (a symbol the
  templates do not know, read as a digit or not at all) also flags its
  measure: `measures[].flags` gets `uncertain_glyph(...)`, so those clips can
  be checked or left out. Labels are always written (with a warning above 5%
  of the glyphs); only a tab that is mostly unreadable (over 25%) is refused.
  Unknown symbols that are clearly not notes (arcs, arrows) are ignored.

### Teaching new symbols

The reader knows the glyphs in `tabtools/templates/strip.npz`: digits 0–9
(from the template videos plus the tab font, Arial, so frets 8, 9 and 10–24
read too), `x`, `( )`, `/ \`, rests `r4` `r8` (taught from Thriller and
Somethin' Stupid) and `-` (not part of a note). When a new song has symbols
it does not know:

```
python pipeline/teach_glyphs.py input/<song>            # groups its uncertain glyphs ->
                                               #   input/<song>/debug/glyphs/sheet.png + glyphs.json
#   look at sheet.png, set "label" per group in glyphs.json (0-9 x ( ) / \ r4 r8 r16 - or null)
python pipeline/teach_glyphs.py input/<song> --apply    # adds them to the templates
python pipeline/extract_labels.py input/<song>          # re-read
```

`--ignored` also lists symbols already read confidently as `-`, e.g. to teach
which of them are rests.

The tab reader (templates, glyph matching, chord names, JAMS layout) is
adapted from the friend's `kenneth_acoustic` project, to these timestamps and to 720p.
