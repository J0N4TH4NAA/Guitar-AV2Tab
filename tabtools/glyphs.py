"""Glyph classification by template matching (normalised cross-correlation).

Templates (templates/strip.npz, kind "fret") are labelled crops of the glyphs
on the tab staff: digits 0-9, x (dead note), ( ) (tied note), slash and backslash (slides),
r4 r8 ... (rests) and "-" for anything else (TAB clef, tie arcs, arpeggio
marks, line remnants). Each template's source (template video, "font:Arial",
"song:<name>" from teach_glyphs.py) is kept beside it. Every crop is resized
into a fixed box, so the set also works at 720p.
(Adapted from kenneth_acoustic/tab_glyphs.py.)
"""
from __future__ import annotations

import json

import cv2
import numpy as np

BOX = (20, 28)    # (w, h) glyphs are resized to before matching


def ncc(crop: np.ndarray, tmpl: np.ndarray) -> float:
    """Best NCC of tmpl over every position inside crop (crop >= tmpl)."""
    if crop.shape[0] < tmpl.shape[0] or crop.shape[1] < tmpl.shape[1]:
        return -1.0
    if crop.max() - crop.min() < 1e-3 or tmpl.max() - tmpl.min() < 1e-3:
        return -1.0
    return float(cv2.matchTemplate(crop.astype(np.float32), tmpl.astype(np.float32),
                                   cv2.TM_CCOEFF_NORMED).max())


def normalise(crop: np.ndarray) -> np.ndarray:
    """Resize a glyph into the fixed box, keeping its aspect ratio as a feature."""
    h, w = crop.shape
    out = np.zeros((BOX[1] + 2, BOX[0] + 2), np.float32)
    scale = min(BOX[0] / w, BOX[1] / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    small = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    x0, y0 = 1 + (BOX[0] - nw) // 2, 1 + (BOX[1] - nh) // 2
    out[y0:y0 + nh, x0:x0 + nw] = small
    return out


def cluster(crops: list[np.ndarray], threshold: float = 0.85) -> list[list[int]]:
    """Greedy clustering: each crop joins the first cluster it matches well."""
    reps, members = [], []
    for i, c in enumerate(crops):
        for k, rep in enumerate(reps):
            if ncc(c, rep[1:-1, 1:-1]) >= threshold:
                members[k].append(i)
                break
        else:
            reps.append(c)
            members.append([i])
    return members


class Templates:
    def __init__(self, data=None, sources=None):
        self.data = data or {}          # kind -> list of (label, image)
        self.sources = sources or {}    # kind -> source name per template

    @classmethod
    def load(cls, path: str) -> "Templates":
        npz = np.load(path, allow_pickle=False)
        meta = json.loads(str(npz["labels"]))
        data, sources = {}, {}
        for kind, items in meta["labels"].items():
            data[kind] = [(lab, npz[f"{kind}_{i}"]) for i, lab in enumerate(items)]
            sources[kind] = meta.get("panels", {}).get(kind, [None] * len(items))
        return cls(data, sources)

    def save(self, path: str) -> None:
        arrays, labels = {}, {}
        for kind, items in self.data.items():
            labels[kind] = [lab for lab, _ in items]
            for i, (_, img) in enumerate(items):
                arrays[f"{kind}_{i}"] = img
        np.savez_compressed(path, labels=json.dumps({"labels": labels, "panels": self.sources}),
                            **arrays)

    def _matrix(self, kind):
        """Templates of the normalised-box shape as zero-mean unit-norm rows,
        grouped by label: (names, starts, rows, flat), built once per set
        (call forget() after changing self.data); flat templates score -1."""
        items = self.data[kind]
        key = (len(items), id(items))
        cache = self.__dict__.setdefault("_cache", {})
        if cache.get(kind, (None,))[0] != key:
            shape = items[0][1].shape
            same = sorted((lab, i) for i, (lab, t) in enumerate(items) if t.shape == shape)
            m = np.stack([items[i][1].astype(np.float32).ravel() for _, i in same])
            m -= m.mean(1, keepdims=True)
            n = np.linalg.norm(m, axis=1, keepdims=True)
            m = np.where(n > 1e-6, m / np.maximum(n, 1e-6), 0).astype(np.float32)
            labs = [lab for lab, _ in same]
            starts = [0] + [j for j in range(1, len(labs)) if labs[j] != labs[j - 1]]
            cache[kind] = (key, [labs[j] for j in starts], np.array(starts), m, n[:, 0] <= 1e-6)
        return cache[kind][1:]

    def forget(self):
        self.__dict__.pop("_cache", None)

    def classify(self, kind: str, crop: np.ndarray) -> tuple[str | None, float, float]:
        """(label, score, margin): best label, its NCC, and the gap to the best
        *different* label. A small margin means the glyph is ambiguous."""
        best = {}
        items = self.data.get(kind, [])
        if items and items[0][1].shape == crop.shape:
            # same-size templates (the normalised box): NCC = correlation, all at once
            names, starts, mat, flat = self._matrix(kind)
            v = crop.astype(np.float32).ravel()
            v = v - v.mean()
            nv = float(np.linalg.norm(v))
            scores = mat @ (v / nv) if nv > 1e-6 else np.full(len(mat), -1.0, np.float32)
            scores[flat] = -1.0
            best = dict(zip(names, np.maximum.reduceat(scores, starts).astype(float).tolist()))
            items = [(lab, t) for lab, t in items if t.shape != crop.shape]
        for label, tmpl in items:
            s = ncc(crop, tmpl)
            if s > best.get(label, -2):
                best[label] = s
        if not best:
            return None, 0.0, 0.0
        ranked = sorted(best.items(), key=lambda kv: -kv[1])
        label, score = ranked[0]
        margin = score - ranked[1][1] if len(ranked) > 1 else score
        return label, score, margin
