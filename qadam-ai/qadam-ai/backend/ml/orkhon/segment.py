"""Орхон жазуы суретінен жеке таңбаларды табу (классикалық компьютерлік көру, эксперименттік).

Қадамдар: grayscale → CLAHE → фонды бөлу → полярлықты анықтау (ойық қараңғы/жарық) →
адаптивті бинаризация → морфология → connected components → өлшем сүзгісі → жақын бөліктерді біріктіру →
жолдарға топтау → оқу реті (әдепкі: оңнан солға, Орхон жазуындағыдай).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Box:
    x0: int
    y0: int
    x1: int
    y1: int
    line: int = 0

    @property
    def w(self): return self.x1 - self.x0

    @property
    def h(self): return self.y1 - self.y0

    @property
    def cx(self): return (self.x0 + self.x1) / 2

    @property
    def cy(self): return (self.y0 + self.y1) / 2


def enhance(gray: np.ndarray) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    g = clahe.apply(gray)
    k = max(31, (min(g.shape) // 6) | 1)
    bg = cv2.GaussianBlur(g, (0, 0), k / 3)
    flat = cv2.normalize(cv2.subtract(g.astype(np.int16), bg.astype(np.int16)), None, 0, 255,
                         cv2.NORM_MINMAX).astype(np.uint8)
    return flat


def binarize(gray: np.ndarray, polarity: str = "auto") -> tuple[np.ndarray, str]:
    """Таңба = 255. polarity: dark (таңба фоннан қараңғы) | light | auto."""
    flat = enhance(gray)
    blk = max(15, (min(flat.shape) // 12) | 1)
    dark = cv2.adaptiveThreshold(flat, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, blk, 8)
    light = cv2.adaptiveThreshold(flat, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, blk, -8)
    if polarity == "auto":
        # таңбалар — салыстырмалы түрде ірі, біртұтас компоненттер; ұсақ шу аз жақты таңдаймыз
        def score(b):
            n, _, st, _ = cv2.connectedComponentsWithStats(b, 8)
            areas = st[1:, cv2.CC_STAT_AREA]
            big = areas[areas > b.size * 0.0004]
            return big.sum() / (areas.sum() + 1) - 0.002 * max(0, len(areas) - len(big)) / 100
        polarity = "dark" if score(dark) >= score(light) else "light"
    b = dark if polarity == "dark" else light
    b = cv2.morphologyEx(b, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    b = cv2.morphologyEx(b, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    return b, polarity


def _merge(boxes: list[Box], gap: float) -> list[Box]:
    changed = True
    while changed:
        changed = False
        out = []
        while boxes:
            b = boxes.pop()
            for o in boxes:
                if (b.x0 - gap <= o.x1 and o.x0 - gap <= b.x1 and b.y0 - gap <= o.y1 and o.y0 - gap <= b.y1):
                    boxes.remove(o)
                    boxes.append(Box(min(b.x0, o.x0), min(b.y0, o.y0), max(b.x1, o.x1), max(b.y1, o.y1)))
                    changed = True
                    break
            else:
                out.append(b)
        boxes = out
    return boxes


def find_glyphs(gray: np.ndarray, polarity: str = "auto", direction: str = "rtl") -> tuple[list[Box], np.ndarray, str]:
    """Қайтарады: оқу ретімен box-тар, бинарлы маска, анықталған полярлық.
    direction: rtl (оңнан солға жолдар, жоғарыдан төмен) | ltr | ttb (тік бағандар, оңнан солға)."""
    H, W = gray.shape
    b, pol = binarize(gray, polarity)
    n, _, st, _ = cv2.connectedComponentsWithStats(b, 8)
    min_area = max(25, H * W * 0.00015)
    boxes = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < min_area or w > W * 0.6 or h > H * 0.8:
            continue
        if max(w, h) / max(1, min(w, h)) > 12:          # ұзын сызық/жарықшақ
            continue
        boxes.append(Box(int(x), int(y), int(x + w), int(y + h)))
    if not boxes:
        return [], b, pol
    med = float(np.median([max(bb.w, bb.h) for bb in boxes]))
    boxes = _merge(boxes, gap=max(2.0, med * 0.12))
    boxes = [bb for bb in boxes if max(bb.w, bb.h) > med * 0.35]   # тым кішкентай қалдықтар
    return order(boxes, direction), b, pol


def order(boxes: list[Box], direction: str) -> list[Box]:
    if not boxes:
        return boxes
    vertical = direction == "ttb"
    key_across = (lambda bb: bb.cx) if vertical else (lambda bb: bb.cy)
    size = float(np.median([bb.w if vertical else bb.h for bb in boxes]))
    lines: list[list[Box]] = []
    for bb in sorted(boxes, key=key_across):
        if lines and abs(key_across(bb) - np.mean([key_across(o) for o in lines[-1]])) < size * 0.6:
            lines[-1].append(bb)
        else:
            lines.append([bb])
    if vertical:
        lines.sort(key=lambda L: -np.mean([o.cx for o in L]))           # бағандар оңнан солға
        lines = [sorted(L, key=lambda o: o.cy) for L in lines]
    else:
        lines.sort(key=lambda L: np.mean([o.cy for o in L]))
        rev = direction == "rtl"
        lines = [sorted(L, key=lambda o: o.cx, reverse=rev) for L in lines]
    out = []
    for li, L in enumerate(lines):
        for bb in L:
            bb.line = li
            out.append(bb)
    return out
