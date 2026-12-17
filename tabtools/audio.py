"""What is measured in a song's audio, 100 times a second (used by techniques.py and sync.py).

    a = Audio("input/<song>/audio_full.wav")
    a.loud[k]       loudness (dB) at time k / FPS
    a.attack[k]     how suddenly the sound changes (spectral flux): high at a pluck or slap
    a.pitch[k, p]   loudness (dB) of pitch PITCHES[p] with its 2nd and 3rd harmonics
    a.noise[k]      loudness (dB) of the high frequencies, 4-10 kHz: the click of a pluck
    a.k(t)          the frame of time t (s)
"""
from __future__ import annotations

import wave

import numpy as np

FPS = 100                     # measurements per second
PITCHES = np.arange(36, 97)   # MIDI pitches measured (C2..C7)


def _read_wav(path: str) -> tuple[np.ndarray, int]:
    with wave.open(path) as w:
        sr, ch, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if width != 2:
        raise ValueError(f"{path}: expected 16-bit PCM")
    x = np.frombuffer(raw, np.int16).reshape(-1, ch).mean(axis=1).astype(np.float32) / 32768
    while sr >= 44100:                                  # 48 kHz -> 24 kHz is plenty for a guitar
        x = 0.5 * (x[0:len(x) // 2 * 2:2] + x[1:len(x) // 2 * 2:2])
        sr //= 2
    return x, sr


def _spectra(x: np.ndarray, sr: int, n_fft: int, chunk: int = 2048):
    """Magnitude spectra, frame k centred on time k / FPS."""
    hop = sr // FPS
    win = np.hanning(n_fft).astype(np.float32)
    pad = np.concatenate([np.zeros(n_fft // 2, np.float32), x, np.zeros(n_fft // 2, np.float32)])
    n = 1 + (len(pad) - n_fft) // hop
    for s in range(0, n, chunk):
        idx = np.arange(s, min(n, s + chunk))[:, None] * hop + np.arange(n_fft)
        yield np.abs(np.fft.rfft(pad[idx] * win, axis=1)).astype(np.float32)


class Audio:
    """attack[k], loud[k] (dB) and pitch[k, p] (dB per semitone) at time k / FPS."""

    def __init__(self, path: str):
        x, sr = _read_wav(path)
        # attack and loudness: short window (512 samples ~ 21 ms) for sharp timing
        att, loud, noise, prev = [], [], [], None
        hf = (np.fft.rfftfreq(512, 1 / sr) >= 4000) & (np.fft.rfftfreq(512, 1 / sr) <= 10000)
        for mag in _spectra(x, sr, 512):
            lg = np.log1p(100 * mag)
            first = lg[:1] if prev is None else prev
            d = np.diff(np.vstack([first, lg]), axis=0)
            att.append(np.maximum(d, 0).sum(axis=1))
            loud.append(10 * np.log10((mag ** 2).sum(axis=1) + 1e-9))
            noise.append(10 * np.log10((mag[:, hf] ** 2).sum(axis=1) + 1e-9))
            prev = lg[-1:]
        self.attack = np.concatenate(att)
        self.loud = np.concatenate(loud)
        self.noise = np.concatenate(noise)
        # pitch: long window (2048 samples ~ 85 ms) to tell semitones apart
        freqs = np.fft.rfftfreq(2048, 1 / sr)
        bands = np.zeros((len(freqs), len(PITCHES)), np.float32)
        for k, m in enumerate(PITCHES):
            f0 = 440 * 2 ** ((m - 69) / 12)
            for h in (1, 2, 3):
                lo, hi = h * f0 * 2 ** (-0.5 / 12), h * f0 * 2 ** (0.5 / 12)
                bands[(freqs >= lo) & (freqs < hi), k] = 1
        self.pitch = np.concatenate([10 * np.log10((mag ** 2) @ bands + 1e-9) for mag in _spectra(x, sr, 2048)])

    def k(self, t: float) -> int:
        return int(np.clip(round(t * FPS), 0, len(self.attack) - 1))

    def jump(self, t: float) -> float:
        """How much louder (dB) the sound gets at t: the loudest 90 ms after vs the 50 ms before."""
        k = self.k(t)
        before = self.loud[max(k - 6, 0):max(k - 1, 1)].mean()
        return float(self.loud[k:k + 9].max() - before)

    def noise_jump(self, t: float) -> float:
        """How much louder (dB) the high frequencies get at t: the loudest 40 ms after vs the 50 ms before."""
        k = self.k(t)
        before = self.noise[max(k - 6, 0):max(k - 1, 1)].mean()
        return float(self.noise[k:k + 4].max() - before)

    def attack_at(self, t: float) -> float:
        """The strongest attack within 30 ms of t."""
        a, b = self.k(t - 0.03), self.k(t + 0.03)
        return float(self.attack[a:b + 1].max())

    def glides(self, a: int, b: int, t: float, db: float) -> bool:
        """Do the semitones between pitches a and b sound in the 120 ms before t (a slide)?"""
        between = [m for m in range(min(a, b) + 1, max(a, b)) if PITCHES[0] < m < PITCHES[-1]]
        if not between or not all(PITCHES[0] <= m <= PITCHES[-1] for m in (a, b)):
            return False
        col = lambda m: m - PITCHES[0]                    # noqa: E731
        p = self.pitch[self.k(t - 0.12):self.k(t + 0.02) + 1]
        ref = np.maximum(p[:, col(a)], p[:, col(b)])
        for m in between:
            c = col(m)
            peak = (p[:, c] > p[:, c - 1]) & (p[:, c] > p[:, c + 1])     # a semitone of its own
            if np.any(peak & (p[:, c] >= ref - db)):
                return True
        return False

    def decays(self, t: float, db: float) -> bool:
        """Does the sound drop by db within 80-150 ms after t (muted strings stop at once)?"""
        k = self.k(t)
        after = self.loud[k + 8:k + 15]
        return len(after) > 0 and self.loud[k:k + 4].max() - after.mean() >= db
