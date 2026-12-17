"""Chord symbols <-> Harte notation (the syntax of the JAMS `chord` namespace).

    "Em/D"  <-> "E:min/b7"      "F#m" <-> "F#:min"     "Gm6" <-> "G:min6"
    "A7"    <-> "A:7"           "Bb"  <-> "Bb:maj"     "G/F#" <-> "G:maj/7"
    "Aadd9,11" <-> "A:maj(9,11)"   "Bm(add11)" <-> "B:min(11)"

Only the qualities below are supported; anything else raises ValueError so
the caller can flag it instead of storing a wrong chord.
"""

import re

PITCH = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
DEGREES = ["1", "b2", "2", "b3", "3", "4", "b5", "5", "b6", "6", "b7", "7"]

# symbol suffix -> Harte shorthand (longest suffixes are tried first)
QUALITIES = {
    "": "maj", "m": "min", "7": "7", "m7": "min7", "maj7": "maj7", "M7": "maj7",
    "6": "maj6", "m6": "min6", "9": "9", "m9": "min9", "maj9": "maj9",
    "dim": "dim", "dim7": "dim7", "aug": "aug", "+": "aug", "m7b5": "hdim7",
    "sus2": "sus2", "sus4": "sus4", "sus": "sus4", "5": "5",
    "11": "11", "m11": "min11", "13": "13", "m13": "min13", "maj13": "maj13",
}
SUFFIX_OF = {}
for suffix, harte in QUALITIES.items():
    SUFFIX_OF.setdefault(harte, suffix)          # first spelling wins

SYMBOL_RE = re.compile(r"^([A-G])([#b]?)(.*?)(?:/([A-G])([#b]?))?$")
# added tones after the quality: "add9", "add9,11", "m(add11)", "m11(b13)"
DEGREE = r"[#b]?(?:1[0-3]|[1-9])"
# ... or an altered tone written straight after it: "sus2#11", "7b9"
ADDED_RE = re.compile(rf"^(.*?)(?:\(?add({DEGREE}(?:,{DEGREE})*)\)?|\(({DEGREE}(?:,{DEGREE})*)\)"
                      rf"|((?:[#b](?:1[0-3]|[1-9]))+))$")


def pitch_class(letter, accidental):
    return (PITCH[letter] + {"#": 1, "b": -1, "": 0}[accidental]) % 12


def to_harte(symbol):
    m = SYMBOL_RE.match(symbol.strip())
    if not m:
        raise ValueError(f"not a chord symbol: {symbol!r}")
    root, acc, quality, bass, bass_acc = m.groups()
    added = ADDED_RE.match(quality) if quality not in QUALITIES else None   # keep "m7b5"
    if added:
        quality = added.group(1)
        degrees = added.group(2) or added.group(3) or ",".join(re.findall(r"[#b]\d+", added.group(4)))
    if quality not in QUALITIES:
        raise ValueError(f"unsupported chord quality {quality!r} in {symbol!r}")
    harte = f"{root}{acc}:{QUALITIES[quality]}"
    if added:
        harte += f"({degrees})"
    if bass:
        interval = (pitch_class(bass, bass_acc) - pitch_class(root, acc)) % 12
        harte += "/" + DEGREES[interval]
    return harte


def from_harte(harte):
    """Inverse of to_harte. Bass degrees are spelled with sharps for raised
    notes and flats for lowered ones, relative to the root's own spelling."""
    root, _, rest = harte.partition(":")
    quality, _, degree = rest.partition("/")
    quality, _, added = quality.partition("(")
    if quality not in SUFFIX_OF:
        raise ValueError(f"unsupported Harte quality {quality!r}")
    symbol = root + SUFFIX_OF[quality]
    if added:
        added = added.rstrip(")")
        # "Aadd9", "Bm(add11)", "F#m11(b13)"
        symbol += {"maj": f"add{added}", "min": f"(add{added})"}.get(quality, f"({added})")
    if degree:
        pc = (pitch_class(root[0], root[1:]) + DEGREES.index(degree)) % 12
        names = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "G#", "A", "Bb", "B"]
        if "b" in root:
            names = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]
        symbol += "/" + names[pc]
    return symbol
