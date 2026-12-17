# Techniques

The model only predicts notes (pitch, start, end). This step adds playing techniques to that
prediction by listening to the same audio again. The model itself is not changed.

```
audio_full.wav ─► model ─► notes.json ──┐
audio_full.wav ─────────────────────────┴─► techniques ─► labels.json / .jams / .pdf
```

## How to run

```
python3 prediction/train_techniques.py --test somethin_stupid_frank_sinatra_nancy_sinatra thriller_michael_jackson
                                                   train on the other 8 songs, test on these 2 -> models/techniques.pkl
python3 prediction/model.py guitar_gaps <song> --techniques   -> predicted/guitar_gaps_tech/<song>/
```

The model runs once: every result folder uses the same `notes.json`. Techniques are scored
against `labels_synced.json`, the labels on the audio's clock (see MODEL.md, "Offset"). The song
page `predicted/compare_<song>.html` shows all results side by side, with a Techniques table.

## What is handled

| Technique | In the labels (10 songs) | How it is found |
|---|---|---|
| Dead note | 725 hits | A rule: a sharp attack with no predicted note, and the sound stops at once |
| Hammer-on / pull-off | 495 | Learned from the labels: a classifier |
| Slide | 114 | Learned from the labels: a classifier |
| Grace note | 148 | Learned from the labels: a classifier |

Not handled:

- **Slide into / out of a note**: only 3 in the labels, too few to learn from.
- **Tied notes and rests**: they are how the tab is written, not how it sounds.

## What is measured in the audio

All in [tabtools/audio.py](../tabtools/audio.py), 100 times a second:

- **Loudness**: how loud the whole sound is. A pluck adds energy; a hammer-on or pull-off
  keeps the string already ringing, so the sound barely gets louder.
- **Attack**: how suddenly the sound changes. A dead-note slap is 3–4× a typical note.
- **Pitch**: how loud each semitone is (with its 2nd and 3rd harmonics). In a slide the
  semitones in between sound briefly; in a hammer-on the pitch jumps.
- **High frequencies** (4–10 kHz): the short click of a finger or pick plucking a string.

## Dead notes: a rule

A dead note is a slap on muted strings: loud, sudden, and over at once. In
[tabtools/techniques.py](../tabtools/techniques.py), a dead note is marked when:

- the attack is above the song's typical note,
- no predicted note starts within 100 ms (it has no pitch, so the model hears nothing),
- the sound drops at least 1 dB within 150 ms (muted strings don't ring).

It is written as a mark on the bar: `kind: dead`, `string: 0` (6th string).

## Hammer-ons, pull-offs, slides and grace notes: learned from the labels

These all join two notes, A then B: B is hammered on, pulled off or slid to from A, or A is a
quick grace note before B. Fixed rules could not tell them from plucked notes (last section),
so they are learned from the labels instead, in
[tabtools/technique_model.py](../tabtools/technique_model.py).

### 1. Collecting pairs

Every pair of predicted notes that could be one of these:

- B starts 20–600 ms after A, while A still sounds or at most 100 ms after it stops,
- 1–12 semitones apart.

A can also be a note the model set aside as too short (under 50 ms), since grace notes are
short. The 10 songs give 7,713 pairs.

### 2. The 14 numbers per pair

| Number | What it is |
|---|---|
| gap | B's start minus A's end: negative means A still sounds when B starts |
| ioi | B's start minus A's start |
| dur_a, dur_b | how long A and B last |
| step | semitones between A and B |
| up | B higher than A (hammer-on) or lower (pull-off) |
| vel_drop | how much softer the model thinks B is played than A |
| jump | how much louder the whole sound gets at B |
| pitch_jump | how much louder B's own pitch gets at B: not fooled by another string |
| a_stops | how much A's pitch drops as B starts: A and B on one string |
| attack | how sudden the change at B is, compared with the song's typical note |
| noise | how much the high frequencies jump at B: the click of a pluck |
| glide | how loud the semitones between A and B are just before B: a slide |
| crowd | other notes starting with B: another string plucked at the same time |

### 3. The answers, from the labels

A pair is a hammer-on, pull-off, slide or grace note when the labels say so: the label note
with A's pitch carries the mark, and the next label note on its string has B's pitch. Notes
are matched by pitch within the pair's time span, as in scoring (below).

A technique can only be learned and found when the model heard both of its notes:

| | In labels | With a predicted pair |
|---|---|---|
| Hammer-on / pull-off | 495 | 471 |
| Slide | 114 | 88 |
| Grace note | 148 | 117 |

Most of the missing ones are in Thriller (the model hears the grace notes held on and misses
the main notes) and Shape of You.

### 4. Classifying

Each technique has its own classifier (gradient boosting, from scikit-learn): a few hundred
small yes/no questions on the 14 numbers, added up into a chance that the pair is that
technique. A pair is marked when the chance is above a threshold. The threshold is chosen on
songs the classifier did not see, so it is not set too high.

For each A only its most likely B is used, and a note gets a slide or a hammer-on/pull-off,
not both. Hammer-on or pull-off follows from the direction: B higher or lower.

A and B are put on the same string, because the tab draws the arc or slide along it.

### 5. Training and testing

The 10 songs are split by song, never by note: notes of one song share its style and its
recording, so a split inside a song would score too well.

| | Songs | Used for |
|---|---|---|
| Training | Attention, Believer, Blinding Lights, Castle on the Hill, From the Start, Glimpse of Us, Paradise, Shape of You | learning, the thresholds, switching techniques on or off |
| Test | Somethin' Stupid, Thriller | scored once at the end, never looked at before |

On the 8 training songs, `train_techniques.py` trains on 7 and marks the 8th, for each song in
turn. These left-out songs choose each threshold, and a technique is switched on only if it
marks more right than wrong there. The final classifiers are trained on all 8 and then score
the 2 test songs. In the reports, a training song is marked by the classifiers trained without
it, and a test song by the final ones, so every report is a fair test.

## Scoring

The Techniques table in each report:

| Technique | In labels | Predicted | Correct | Missed | False | Precision | Recall | Both notes heard |
|---|---|---|---|---|---|---|---|---|

- **Correct**: the prediction marks the same technique on that note.
- **Missed**: in the labels, not marked. **False**: marked, not in the labels.
- **Precision** = correct ÷ predicted. **Recall** = correct ÷ in labels.
- **Both notes heard**: the prediction has both notes of the pair: the most that can be found.

Notes are matched by pitch within the time span of their pair, not to the exact 100 ms, because
grace-note times in the labels are off (see below). Dead notes are matched by time only (within 100 ms).

## Results

**Test: the 2 songs never trained on** (the result to report):

| Technique | In labels | Both notes heard | Correct | False | Precision | Recall |
|---|---|---|---|---|---|---|
| Dead note | 129 | — | **119** | 4 | 97% | 92% |
| Hammer-on / pull-off | 102 | 100 | **52** | 25 | 68% | 51% |
| Slide | 37 | 24 | **10** | 0 | 100% | 27% |
| Grace note | 43 | 29 | **24** | 13 | 65% | 56% |

**Training songs, each left out in turn** (trained on the other 7):

| Technique | In labels | Correct | False | Precision | Recall |
|---|---|---|---|---|---|
| Dead note | 596 | **524** | 21 | 96% | 88% |
| Hammer-on / pull-off | 393 | **297** | 56 | 84% | 76% |
| Slide | 77 | **42** | 6 | 88% | 55% |
| Grace note | 105 | **69** | 33 | 68% | 66% |

The test songs score lower, mostly because of Thriller: the model misses many of its main
notes, and most of its hammer-ons (7 of 36 found) look like plucked notes. With the classifiers
trained on the first 5 songs only, the same 2 test songs gave hammer-on/pull-off 65 correct /
33 false, slide 11 / 0 and grace 13 / 10. So the 5 new songs help grace notes, leave slides the
same, and make hammer-ons/pull-offs a little worse on these 2 songs.

All four are on. Per song (correct / in labels, false):

| Song | Hammer-on / pull-off | Slide | Grace note | Dead note |
|---|---|---|---|---|
| Attention | 14/20, 1 | 19/20, 2 | 17/18, 9 | 43/45, 4 |
| Believer | 9/13, 8 | 4/8, 0 | 4/10, 3 | 22/29, 5 |
| Blinding Lights | 65/80, 2 | 3/3, 0 | 4/4, 0 | 120/133, 0 |
| Castle on the Hill | 13/24, 1 | 2/2, 3 | 15/23, 1 | 179/185, 3 |
| From the Start | 9/12, 7 | 1/10, 0 | 10/12, 2 | 108/118, 6 |
| Glimpse of Us | 41/57, 17 | 2/7, 0 | 10/17, 0 | none in labels |
| Paradise | 61/85, 11 | 1/9, 1 | 0/4, 1 | 12/12, 3 |
| Shape of You | 85/102, 9 | 10/18, 0 | 9/17, 17 | 40/74, 0 |
| **Somethin' Stupid (test)** | 26/32, 13 | 8/18, 0 | 17/24, 3 | 48/52, 0 |
| **Thriller (test)** | 26/70, 12 | 2/19, 0 | 7/19, 10 | 71/77, 4 |

The numbers each classifier relies on most (how much worse it gets when that number is
shuffled):

- **Hammer-on / pull-off**: step, jump, a_stops, glide.
- **Slide**: glide and step, far ahead of the rest.
- **Grace note**: ioi and step.

Things to keep in mind:

- **2 test songs is little.** Thriller alone holds most of the test hammer-ons, slides and
  grace notes, so the test numbers depend a lot on that one song.
- **Slides** are marked rarely but almost always rightly: the threshold is high (0.6). Half of
  the training slides still come from Attention and Shape of You.
- **Dead notes**: the rule finds only 40 of 74 in Shape of You; the other songs are 85% or more.

## Found along the way: two problems in the labels

**Grace-note times.** In the audio a grace note sounds **on the beat** and the main note
follows ~130 ms later. The labels put the grace note ~150 ms **before** the main note instead
(its time comes from its position on the tab). This is why notes are matched within the
pair's time span.

**Bass notes marked as grace notes.** When a two-note grace chord sits above a bass note, the
bass note is marked as a grace note too, with its "main note" the same pitch a bar later. These
19 are left out (107 → 88 grace notes).

## The rules that came first

Before the classifiers, hammer-ons, pull-offs, slides and grace notes had fixed rules too
(in `tabtools/techniques.py`, tuned with `tune_techniques.py`). On the left-out songs they
marked more wrongly than rightly, mostly because a plucked note on another string at the same
moment still makes the whole sound louder. They are kept, and used only when no classifier has
been trained.
