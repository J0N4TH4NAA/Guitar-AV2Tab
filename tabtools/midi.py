"""Read the notes of a Standard MIDI File (what a transcription model writes).

    read_notes("x.mid") -> [{"start_s", "end_s", "midi", "velocity", "channel"}], sorted by time

Times are seconds, following the file's tempo map. No dependencies.
"""
from __future__ import annotations

import struct


def _vlq(data: bytes, pos: int) -> tuple[int, int]:
    value = 0
    while True:
        b = data[pos]
        pos += 1
        value = (value << 7) | (b & 0x7F)
        if not b & 0x80:
            return value, pos


def read_notes(path: str) -> list[dict]:
    with open(path, "rb") as f:
        data = f.read()
    if data[:4] != b"MThd":
        raise ValueError(f"{path}: not a MIDI file")
    hlen = struct.unpack(">I", data[4:8])[0]
    _fmt, ntracks, division = struct.unpack(">HHH", data[8:14])
    if division & 0x8000:
        raise ValueError(f"{path}: SMPTE time division is not supported")
    pos = 8 + hlen
    events = []                       # (tick, order, kind, channel, pitch, velocity / tempo)
    order = 0
    for _ in range(ntracks):
        if data[pos:pos + 4] != b"MTrk":
            raise ValueError(f"{path}: bad track header")
        tlen = struct.unpack(">I", data[pos + 4:pos + 8])[0]
        p, end = pos + 8, pos + 8 + tlen
        tick, status = 0, 0
        while p < end:
            delta, p = _vlq(data, p)
            tick += delta
            b = data[p]
            if b == 0xFF:                                   # meta event
                mtype = data[p + 1]
                mlen, p = _vlq(data, p + 2)
                if mtype == 0x51:
                    events.append((tick, order, "tempo", 0, 0, int.from_bytes(data[p:p + 3], "big")))
                p += mlen
                continue
            if b in (0xF0, 0xF7):                           # sysex
                slen, p = _vlq(data, p + 1)
                p += slen
                continue
            if b & 0x80:
                status = b
                p += 1
            kind, ch = status & 0xF0, status & 0x0F
            if kind in (0xC0, 0xD0):
                p += 1
                continue
            d1, d2 = data[p], data[p + 1]
            p += 2
            if kind == 0x90 and d2 > 0:
                events.append((tick, order, "on", ch, d1, d2))
            elif kind == 0x80 or (kind == 0x90 and d2 == 0):
                events.append((tick, order, "off", ch, d1, 0))
            order += 1
        pos = end
    events.sort(key=lambda e: (e[0], e[2] != "tempo", e[2] == "on", e[1]))   # tempo, offs, ons

    notes, open_notes = [], {}
    tempo, last_tick, last_s = 500000, 0, 0.0
    for tick, _, kind, ch, pitch, val in events:
        now = last_s + (tick - last_tick) * tempo / 1e6 / division
        last_tick, last_s = tick, now
        if kind == "tempo":
            tempo = val
        elif kind == "on":
            open_notes.setdefault((ch, pitch), []).append((now, val))
        elif open_notes.get((ch, pitch)):
            start, vel = open_notes[(ch, pitch)].pop(0)
            notes.append({"start_s": round(start, 4), "end_s": round(now, 4), "midi": pitch,
                          "velocity": vel, "channel": ch})
    notes.sort(key=lambda n: (n["start_s"], n["midi"]))
    return notes
