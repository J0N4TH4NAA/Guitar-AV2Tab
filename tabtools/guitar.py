"""Guitar helpers: tunings, pitch names, and tuning/capo from a video description.

String index follows GuitarSet: 0 = low E ... 5 = high e.
Frets are relative to the capo, so midi = open_midi[string] + capo + fret.
(Adapted from kenneth_acoustic/guitar.py and strip_pipeline.py.)
"""
from __future__ import annotations

import re

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

TUNINGS = {
    "standard": ["E2", "A2", "D3", "G3", "B3", "E4"],
    "whole_step_down": ["D2", "G2", "C3", "F3", "A3", "D4"],
    "half_step_down": ["D#2", "G#2", "C#3", "F#3", "A#3", "D#4"],
    "drop_d": ["D2", "A2", "D3", "G3", "B3", "E4"],
}

# description wording -> TUNINGS preset (lower case, spaces collapsed)
TUNING_NAMES = {
    "standard": "standard", "e standard": "standard",
    "drop d": "drop_d",
    "half step down": "half_step_down", "half-step down": "half_step_down",
    "eb standard": "half_step_down", "e♭ standard": "half_step_down",
    "whole step down": "whole_step_down", "d standard": "whole_step_down",
}
OPEN_TUNINGS = {   # letter spellings, low to high
    "dadgad": ["D2", "A2", "D3", "G3", "A3", "D4"],
    "dgdgbd": ["D2", "G2", "D3", "G3", "B3", "D4"],
    "dadf#ad": ["D2", "A2", "D3", "F#3", "A3", "D4"],
    "cgcgce": ["C2", "G2", "C3", "G3", "C4", "E4"],
    "dropc": ["C2", "G2", "C3", "F3", "A3", "D4"],
}


def name_to_midi(name: str) -> int:
    """'E2' -> 40, 'D#4' -> 63."""
    pitch, octave = name[:-1], int(name[-1])
    return NOTE_NAMES.index(pitch) + 12 * (octave + 1)


def midi_to_name(midi: int) -> str:
    return f"{NOTE_NAMES[midi % 12]}{midi // 12 - 1}"


def resolve_tuning(tuning) -> tuple[list[str], list[int]]:
    """A preset name, a comma-separated string or a list of 6 note names -> (names, open_midi)."""
    if isinstance(tuning, str):
        names = TUNINGS[tuning] if tuning in TUNINGS else tuning.split(",")
    else:
        names = list(tuning)
    if len(names) != 6:
        raise ValueError(f"expected 6 strings, got {names}")
    return names, [name_to_midi(n) for n in names]


def parse_description(text: str | None):
    """(tuning, capo) from 'Tuning: ...' / 'Capo: Fret 3' lines; None where absent
    or not understood."""
    tuning = capo = None
    m = re.search(r"^\s*Tuning\s*:\s*(.+?)\s*$", text or "", re.I | re.M)
    if m:
        name = re.sub(r"\s+", " ", m.group(1).strip().lower())
        name = re.sub(r"\s*\(.*\)$", "", name)
        tuning = TUNING_NAMES.get(name) or OPEN_TUNINGS.get(name.replace(" ", ""))
    m = re.search(r"^\s*Capo\s*:\s*(.+?)\s*$", text or "", re.I | re.M)
    if m:
        value = m.group(1).lower()
        n = re.search(r"\d+", value)
        capo = int(n.group()) if n else (0 if re.search(r"\bno\b|none|without", value) else None)
    return tuning, capo
