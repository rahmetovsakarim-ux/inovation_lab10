"""Орхон таңбаларының синтетикалық датасеті (Noto Sans Old Turkic, OFL 1.1).

    python -m backend.ml.orkhon.synth --per-class 600

Нәтиже:
  synthetic/glyphs/{train,validation,test}/<class>/*.png  — 32×32 жеке таңбалар (классификатор үшін)
  synthetic/lines/images/*.png + lines.csv              — тас бетіндегі таңбалар жолдары (сегментация+тану тесті)
Барлығы is_synthetic=true. Нақты тас жазбасындағы дәлдікті БІЛДІРМЕЙДІ.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..config import HW_FONTS, OK_FONT, OK_SYNTH
from .alphabet import UNKNOWN, orkhon_letters, write_metadata

GLYPH = 32          # жеңіл режим: 32×32 (CPU жүктемесі аз)


# ------------------------------------------------------------------ тас текстурасы

def fractal_noise(h: int, w: int, rng: np.random.Generator, octaves: int = 5) -> np.ndarray:
    out = np.zeros((h, w), np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        s = 2 ** (o + 2)
        small = rng.random((s, s)).astype(np.float32)
        out += amp * cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
        tot += amp
        amp *= 0.55
    out /= tot
    return (out - out.min()) / (np.ptp(out) + 1e-6)


def stone_surface(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    base = rng.uniform(110, 200)
    tex = fractal_noise(h, w, rng)
    img = base + (tex - 0.5) * rng.uniform(30, 80) + rng.normal(0, rng.uniform(2, 9), (h, w))
    if rng.random() < 0.5:   # жарықшақтар
        for _ in range(rng.integers(1, 4)):
            pts = np.cumsum(rng.normal(0, 6, (12, 2)), 0) + [rng.uniform(0, w), rng.uniform(0, h)]
            cv2.polylines(img, [pts.astype(np.int32)], False, float(base - rng.uniform(30, 70)), 1)
    return img.astype(np.float32)


def carve(surface: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Қашалған әсер: ойықтың іші қараңғы, бір жиегі жарық (relief shading)."""
    m = cv2.GaussianBlur(mask, (0, 0), rng.uniform(0.6, 1.8))
    dx, dy = rng.integers(-2, 3), rng.integers(-2, 3)
    shifted = np.roll(np.roll(m, dy, 0), dx, 1)
    depth = rng.uniform(50, 110)
    out = surface - depth * m + rng.uniform(15, 45) * np.clip(shifted - m, 0, 1)
    if rng.random() < 0.3:   # кейде таңба жарық (бояу/тұз)
        out = surface + depth * 0.8 * m
    return out


def glyph_mask(ch: str, font: ImageFont.FreeTypeFont, size: int) -> np.ndarray:
    canvas = Image.new("L", (size * 2, size * 2), 0)
    ImageDraw.Draw(canvas).text((size // 2, size // 3), ch, font=font, fill=255)
    a = np.array(canvas, np.float32) / 255
    ys, xs = np.where(a > 0.2)
    return a[ys.min():ys.max() + 1, xs.min():xs.max() + 1] if len(xs) else a


def distort(mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    h, w = mask.shape
    pad = max(h, w) // 3 + 4
    m = cv2.copyMakeBorder(mask, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    H, W = m.shape
    # қалыңдық (қашау құралы)
    k = int(rng.integers(-1, 3))
    if k > 0:
        m = cv2.dilate(m, np.ones((2, 2), np.uint8), iterations=k)
    elif k < 0:
        m = cv2.erode(m, np.ones((2, 2), np.uint8), iterations=1)
    # перспектива + бұрылу
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    j = rng.uniform(-0.08, 0.08, (4, 2)) * [W, H]
    M = cv2.getPerspectiveTransform(src, (src + j).astype(np.float32))
    m = cv2.warpPerspective(m, M, (W, H))
    R = cv2.getRotationMatrix2D((W / 2, H / 2), rng.uniform(-10, 10), rng.uniform(0.85, 1.1))
    m = cv2.warpAffine(m, R, (W, H))
    # серпімді деформация (қолмен қашалған таңбаның біркелкі еместігі)
    dx = cv2.GaussianBlur(rng.uniform(-1, 1, (H, W)).astype(np.float32), (0, 0), 6) * rng.uniform(0, 30)
    dy = cv2.GaussianBlur(rng.uniform(-1, 1, (H, W)).astype(np.float32), (0, 0), 6) * rng.uniform(0, 30)
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    m = cv2.remap(m, gx + dx, gy + dy, cv2.INTER_LINEAR)
    # тозу: кездейсоқ бөліктері өшкен
    if rng.random() < 0.4:
        holes = fractal_noise(H, W, rng, 3) > rng.uniform(0.75, 0.9)
        m = m * (~holes)
    return m


def to_glyph_tile(img: np.ndarray) -> np.ndarray:
    """Кез келген таңба қиындысын GLYPH×GLYPH квадратқа (арақатынас сақталады) келтіреді — тану кезінде де осы қолданылады."""
    h, w = img.shape
    s = (GLYPH - max(2, GLYPH // 8)) / max(h, w)
    r = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    tile = np.full((GLYPH, GLYPH), int(np.median(img)), np.uint8)
    y0, x0 = (GLYPH - r.shape[0]) // 2, (GLYPH - r.shape[1]) // 2
    tile[y0:y0 + r.shape[0], x0:x0 + r.shape[1]] = r
    return tile


def crop_tile_from_scene(scene: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    ys, xs = np.where(mask > 0.3)
    if len(xs) == 0:
        return to_glyph_tile(scene.astype(np.uint8))
    m = int(rng.integers(2, 8))
    y0, y1 = max(ys.min() - m, 0), min(ys.max() + m, scene.shape[0])
    x0, x1 = max(xs.min() - m, 0), min(xs.max() + m, scene.shape[1])
    return to_glyph_tile(np.clip(scene[y0:y1, x0:x1], 0, 255).astype(np.uint8))


def render_glyph(ch: str, font, rng) -> np.ndarray:
    mask = distort(glyph_mask(ch, font, int(rng.uniform(56, 96))), rng)
    surf = stone_surface(*mask.shape, rng)
    scene = carve(surf, mask, rng)
    scene = cv2.GaussianBlur(scene, (0, 0), rng.uniform(0.3, 1.4))
    return crop_tile_from_scene(scene, mask, rng)


def render_unknown(rng, latin_fonts) -> np.ndarray:
    """«unknown» класы: жарықшақ, дақ, жартылай таңба, латын әрпі, бос тас."""
    s = 96
    kind = rng.integers(0, 4)
    mask = np.zeros((s, s), np.float32)
    if kind == 0:
        for _ in range(rng.integers(1, 4)):
            pts = np.cumsum(rng.normal(0, 10, (8, 2)), 0) + s / 2
            cv2.polylines(mask, [pts.astype(np.int32)], False, 1.0, int(rng.integers(2, 6)))
    elif kind == 1:
        for _ in range(rng.integers(1, 5)):
            cv2.circle(mask, tuple(int(v) for v in rng.uniform(10, s - 10, 2)), int(rng.integers(3, 14)), 1.0, -1)
    elif kind == 2 and latin_fonts:
        f = ImageFont.truetype(str(latin_fonts[rng.integers(len(latin_fonts))]), 70)
        mask = distort(glyph_mask(chr(int(rng.integers(65, 91))), f, 70), rng)
    else:
        mask = (fractal_noise(s, s, rng, 4) > rng.uniform(0.8, 0.95)).astype(np.float32)
    surf = stone_surface(*mask.shape, rng)
    return crop_tile_from_scene(carve(surf, mask, rng), mask if mask.max() > 0 else np.ones_like(mask), rng)


def render_line(chars: list[str], font, rng) -> tuple[np.ndarray, list[list[int]]]:
    """Оңнан солға жазылған таңбалар жолы. Қайтарады: сурет және әр таңбаның box-ы (оңнан солға ретімен)."""
    size = int(rng.uniform(50, 80))
    masks = [distort(glyph_mask(c, font, size), rng) for c in chars]
    gap = int(size * rng.uniform(0.15, 0.45))
    H = max(m.shape[0] for m in masks) + 40
    W = sum(m.shape[1] for m in masks) + gap * (len(masks) + 1) + 40
    full = np.zeros((H, W), np.float32)
    boxes, x = [], W - 20 - gap
    for m in masks:                                   # оңнан солға
        h, w = m.shape
        y = (H - h) // 2 + int(rng.integers(-6, 7))
        x0 = x - w
        full[y:y + h, x0:x] = np.maximum(full[y:y + h, x0:x], m)
        ys, xs = np.where(m > 0.3)
        boxes.append([int(x0 + xs.min()), int(y + ys.min()), int(x0 + xs.max()), int(y + ys.max())])
        x = x0 - gap
    scene = carve(stone_surface(H, W, rng), full, rng)
    scene = cv2.GaussianBlur(scene, (0, 0), rng.uniform(0.3, 1.2))
    return np.clip(scene, 0, 255).astype(np.uint8), boxes


def build(per_class: int, n_lines: int, seed: int, dst: Path = OK_SYNTH) -> dict:
    if not OK_FONT.is_file():
        raise SystemExit(f"[ҚАТЕ] Қаріп жоқ: {OK_FONT}")
    write_metadata()
    rng = np.random.default_rng(seed)
    letters = orkhon_letters()
    latin_fonts = [p for p in HW_FONTS.glob("*.ttf") if p.stat().st_size > 1000]
    fonts = {}
    split_frac = {"train": 0.8, "validation": 0.1, "test": 0.1}
    counts = {}
    classes = [(l["id"], l["char"]) for l in letters] + [(UNKNOWN, None)]
    for cid, ch in classes:
        n_total = per_class
        k = 0
        for split, frac in split_frac.items():
            d = dst / "glyphs" / split / cid
            d.mkdir(parents=True, exist_ok=True)
            n = int(n_total * frac)
            for i in range(n):
                if ch is None:
                    tile = render_unknown(rng, latin_fonts)
                else:
                    size = 80
                    fonts.setdefault(size, ImageFont.truetype(str(OK_FONT), size))
                    tile = render_glyph(ch, fonts[size], rng)
                cv2.imwrite(str(d / f"{k:05d}.png"), tile)
                k += 1
            counts.setdefault(split, 0)
            counts[split] += n
        print(f"  {cid}: {k}")

    # тас бетіндегі жолдар (end-to-end тест; оқытуға қолданылмайды)
    ld = dst / "lines" / "images"
    ld.mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype(str(OK_FONT), 80)
    rows = []
    for i in range(n_lines):
        seq = [letters[j] for j in rng.integers(0, len(letters), int(rng.integers(3, 9)))]
        img, boxes = render_line([l["char"] for l in seq], font, rng)
        name = f"line_{i:04d}.png"
        cv2.imwrite(str(ld / name), img)
        rows.append({"FILENAME": name, "UNICODE": "".join(l["char"] for l in seq),
                     "CLASSES": " ".join(l["id"] for l in seq), "BOXES": json.dumps(boxes)})
    with (dst / "lines" / "lines.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["FILENAME", "UNICODE", "CLASSES", "BOXES"])
        wr.writeheader()
        wr.writerows(rows)

    report = {"classes": len(classes), "orkhon_letters": len(letters), "per_class": per_class,
              "glyph_images": counts, "line_images": n_lines, "is_synthetic": True,
              "font": "Noto Sans Old Turkic (SIL OFL 1.1, https://github.com/notofonts/old-turkic)",
              "note": "Синтетикалық деректегі дәлдік нақты тас жазбасын тануды білдірмейді."}
    (dst / "synthetic_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(report)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=100)
    ap.add_argument("--lines", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1896)
    a = ap.parse_args()
    build(a.per_class, a.lines, a.seed)
