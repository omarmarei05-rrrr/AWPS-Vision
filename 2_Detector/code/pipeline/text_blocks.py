"""Word boxes -> block-level `text` boxes (PLAN_V2 2a, D55). Rule fixed before any training.

1. Lines: two words are on the same line when their vertical overlap is >= 0.5 x the smaller height
   and the horizontal gap between them is <= 1.0 x the larger height (union-find).
2. Blocks: two lines join a block when the vertical gap is <= 1.0 x the smaller line height, their
   heights differ by at most 2x, and they overlap horizontally by >= 0.5 x the narrower line, or
   their left, right or centre x differ by <= 1.0 x the smaller line height.
3. A block is kept when it contains >= 1 legible word and its height is >= MIN_H px; blocks of only
   illegible words are dropped (an OCR trigger is only useful for readable text).

Boxes are [x1, y1, x2, y2] in pixels.
"""
from __future__ import annotations

import numpy as np

MIN_H = 6.0


class _UF:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, i: int) -> int:
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def union(self, a: int, b: int) -> None:
        self.p[self.find(a)] = self.find(b)

    def groups(self) -> list[list[int]]:
        g: dict[int, list[int]] = {}
        for i in range(len(self.p)):
            g.setdefault(self.find(i), []).append(i)
        return list(g.values())


def _union_box(b: np.ndarray) -> np.ndarray:
    return np.array([b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()])


def _same_line(a, b) -> bool:
    ha, hb = a[3] - a[1], b[3] - b[1]
    vov = min(a[3], b[3]) - max(a[1], b[1])
    if vov < 0.5 * min(ha, hb):
        return False
    gap = max(a[0], b[0]) - min(a[2], b[2])
    return gap <= 1.0 * max(ha, hb)


def _same_block(a, b) -> bool:
    ha, hb = a[3] - a[1], b[3] - b[1]
    h = min(ha, hb)
    if max(ha, hb) > 2 * h:
        return False
    vgap = max(a[1], b[1]) - min(a[3], b[3])
    if vgap > 1.0 * h:
        return False
    hov = min(a[2], b[2]) - max(a[0], b[0])
    if hov >= 0.5 * min(a[2] - a[0], b[2] - b[0]):
        return True
    ca, cb = (a[0] + a[2]) / 2, (b[0] + b[2]) / 2
    return min(abs(a[0] - b[0]), abs(a[2] - b[2]), abs(ca - cb)) <= 1.0 * h


def merge_blocks(words: np.ndarray, legible: np.ndarray | None = None,
                 min_h: float = MIN_H) -> np.ndarray:
    """words (N,4) xyxy, legible (N,) bool -> blocks (M,4) xyxy."""
    words = np.asarray(words, float).reshape(-1, 4)
    n = len(words)
    if n == 0:
        return np.zeros((0, 4))
    legible = np.ones(n, bool) if legible is None else np.asarray(legible, bool)
    uf = _UF(n)
    for i in range(n):
        for j in range(i + 1, n):
            if _same_line(words[i], words[j]):
                uf.union(i, j)
    lines = uf.groups()
    lboxes = np.array([_union_box(words[g]) for g in lines])
    lleg = np.array([legible[g].any() for g in lines])
    uf2 = _UF(len(lines))
    for i in range(len(lines)):
        for j in range(i + 1, len(lines)):
            if _same_block(lboxes[i], lboxes[j]):
                uf2.union(i, j)
    out = []
    for g in uf2.groups():
        b = _union_box(lboxes[g])
        if lleg[g].any() and b[3] - b[1] >= min_h:
            out.append(b)
    return np.array(out).reshape(-1, 4)


def poly_to_box(poly) -> list[float]:
    xs, ys = poly[0::2], poly[1::2]
    return [min(xs), min(ys), max(xs), max(ys)]
