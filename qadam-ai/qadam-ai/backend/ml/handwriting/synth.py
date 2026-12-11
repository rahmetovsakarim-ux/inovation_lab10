"""Синтетикалық қазақша қолжазба сөз суреттері (OFL қолжазба қаріптері + augmentation).

Іске қосу:  python -m backend.ml.handwriting.synth --total 20000
Нәтиже:     backend/datasets/handwriting/synthetic_kk/{train,validation,test}/images + labels.csv
Барлық жазбалар is_synthetic=true. Валидация/тест сөздері train сөздерінен бөлек (word-level split).
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

from ..config import HW_FONTS, HW_SYNTH, SPECIAL_LETTERS, load_charset
from .kazakh_words import vocabulary

# ------------------------------------------------------------------ қаріптер

def usable_fonts(charset: str, fonts_dir: Path = HW_FONTS) -> list[Path]:
    """Тек барлық қажетті әріптерді (8 арнайы әріп + A–Z) қамтитын қаріптер — fontTools арқылы тексеру."""
    need = set(charset) - {" "}
    good = []
    for f in sorted(fonts_dir.glob("*.ttf")):
        if f.stat().st_size < 1000:
            continue
        try:
            cmap = TTFont(f, lazy=True).getBestCmap()
        except Exception:
            continue
        if all(ord(c) in cmap for c in need):
            good.append(f)
    return good


# ------------------------------------------------------------------ сөз тізімі

PH_ONSET = list("BDGKLMNPQRSTZJFHV") + ["Ş", "Ğ", "Y", "S", "T", "K", "M", "N", "R", "L", "D", "B"]
PH_VOWEL = list("AEIOUY") + ["Ä", "Ö", "Ü", "Ū", "İ", "A", "E", "O", "Y", "I"]
PH_CODA = ["", "", "", "N", "L", "R", "M", "Ŋ", "Q", "K", "T", "S", "Z", "Y", "Ş"]


def pseudo_word(rng: random.Random, must: str | None = None) -> str:
    """Қазақ буындық құрылымына ұқсас жасанды сөз (CV(C))+. `must` — міндетті арнайы әріп."""
    n = rng.choice([2, 2, 3, 3, 4])
    syl = []
    for _ in range(n):
        syl.append(rng.choice(PH_ONSET) + rng.choice(PH_VOWEL) + rng.choice(PH_CODA))
    w = "".join(syl)
    if must and must not in w:
        i = rng.randrange(len(w))
        w = w[:i] + must + w[i + 1:]
    return w[:18]


# ------------------------------------------------------------------ рендерлеу

def _paper(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    base = rng.uniform(205, 250)
    bg = np.full((h, w), base, np.float32)
    # төмен жиілікті жарық градиенті
    gx, gy = rng.uniform(-25, 25), rng.uniform(-25, 25)
    xs, ys = np.linspace(-1, 1, w)[None, :], np.linspace(-1, 1, h)[:, None]
    bg += gx * xs + gy * ys
    bg += rng.normal(0, rng.uniform(1, 6), (h, w))
    if rng.random() < 0.15:                       # дәптер сызығы
        y = int(h * rng.uniform(0.7, 0.9))
        bg[y:y + 1, :] -= rng.uniform(20, 50)
    return bg


def render_word(text: str, font_path: Path, rng: np.random.Generator, py: random.Random) -> np.ndarray:
    size = int(rng.uniform(46, 84))
    font = ImageFont.truetype(str(font_path), size)
    # әр таңбаны бөлек салып, аздап ығыстырамыз (қолжазба біркелкі емес)
    advances, x = [], 0.0
    for ch in text:
        adv = font.getlength(ch) * rng.uniform(0.86, 1.08)
        advances.append((x, rng.uniform(-0.06, 0.06) * size))
        x += adv
    w, h = int(x + size), int(size * 2.2)
    layer = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(layer)
    for ch, (ox, oy) in zip(text, advances):
        d.text((size * 0.4 + ox, size * 0.5 + oy), ch, font=font, fill=255)
    ink = np.array(layer, np.float32)

    # қалыңдық
    k = py.choice([-1, 0, 0, 1, 1, 2])
    if k:
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        ink = cv2.dilate(ink, ker, iterations=k) if k > 0 else cv2.erode(ink, ker, iterations=1)
    # қисаю + бұрылу + масштаб
    shear, ang = rng.uniform(-0.3, 0.3), rng.uniform(-4, 4)
    sx, sy = rng.uniform(0.85, 1.15), rng.uniform(0.85, 1.1)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    M[0, 1] += shear
    M[0, 0] *= sx
    M[1, 1] *= sy
    ink = cv2.warpAffine(ink, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)

    # жазуды қиып, шеті бос қалдыру
    ys, xs = np.where(ink > 40)
    if len(xs) == 0:
        raise ValueError("bos suret")
    pad_x, pad_y = int(rng.uniform(6, 30)), int(rng.uniform(4, 18))
    x0, x1 = max(xs.min() - pad_x, 0), min(xs.max() + pad_x, w)
    y0, y1 = max(ys.min() - pad_y, 0), min(ys.max() + pad_y, h)
    ink = ink[y0:y1, x0:x1] / 255.0
    H, W = ink.shape

    paper = _paper(H, W, rng)
    ink_dark = rng.uniform(0, 90)                       # қара / көк қалам (grayscale)
    img = paper * (1 - ink) + ink_dark * ink
    # бұлыңғырлық, шу, JPEG
    sigma = rng.uniform(0, 1.3)
    if sigma > 0.2:
        img = cv2.GaussianBlur(img, (0, 0), sigma)
    img += rng.normal(0, rng.uniform(0, 7), img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    if rng.random() < 0.4:
        q = int(rng.uniform(35, 90))
        img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_GRAYSCALE)
    # Kaggle-ге ұқсас өлшемге жуықтау (биіктігі ~ 40–110 px)
    th = int(rng.uniform(40, 110))
    img = cv2.resize(img, (max(16, int(W * th / H)), th), interpolation=cv2.INTER_AREA)
    return img


# ------------------------------------------------------------------ жинақ жасау

def split_vocab(vocab, seed=7):
    """Сөздерді train/val/test бойынша БӨЛЕК жиынтықтарға бөледі (бір сөз екі жерде болмайды)."""
    rnd = random.Random(seed)
    items = list(vocab)
    rnd.shuffle(items)
    out = {"train": [], "validation": [], "test": []}
    for i, it in enumerate(items):
        out["test" if i % 10 == 0 else "validation" if i % 10 == 1 else "train"].append(it)
    return out


def build(total: int, seed: int, dst: Path = HW_SYNTH) -> dict:
    charset = load_charset()
    fonts = usable_fonts(charset)
    if not fonts:
        raise SystemExit("[ҚАТЕ] Барлық әріптерді қамтитын қаріп табылмады: " + str(HW_FONTS))
    print(f"Қолданылатын қаріптер ({len(fonts)}): " + ", ".join(f.stem for f in fonts))
    vocab = split_vocab(vocabulary())
    sizes = {"train": int(total * 0.85), "validation": int(total * 0.075), "test": int(total * 0.075)}
    py, rng = random.Random(seed), np.random.default_rng(seed)
    special_count = Counter()
    report = {"fonts": [f.stem for f in fonts], "splits": {}, "vocab_words": {k: len(v) for k, v in vocab.items()}}

    for split, n in sizes.items():
        out_img = dst / split / "images"
        out_img.mkdir(parents=True, exist_ok=True)
        rows, words = [], vocab[split]
        # арнайы әріптер бойынша теңгерім: әр қадамда ең сирек кездескен әріпті қамтитын сөзді таңдаймыз
        by_letter = {c: [w for w in words if c in w[1]] for c in SPECIAL_LETTERS}
        for i in range(n):
            counts = {c: special_count[(split, c)] for c in SPECIAL_LETTERS}
            r = py.random()
            letters = [c for c in charset if c.isalpha()]
            if py.random() < 0.07:
                # жеке әріптер / 2–3 әріп (Латын әріптерін жеке тану режимі үшін)
                rare = min(SPECIAL_LETTERS, key=lambda c: counts[c])
                text = "".join(py.choice(letters + [rare] * 4) for _ in range(py.choice([1, 1, 1, 2, 3])))
            elif r < 0.55:
                rare = min(SPECIAL_LETTERS, key=lambda c: counts[c])
                pool = by_letter[rare]
                text = py.choice(pool)[1] if pool and py.random() < 0.6 else pseudo_word(py, rare) if split == "train" else py.choice(words)[1]
            elif r < 0.8 or split != "train":
                text = py.choice(words)[1]
            else:
                text = pseudo_word(py)
            # кейде екі сөз (Kaggle-де аты + тегі)
            if py.random() < 0.08 and len(text) < 10:
                text = text + " " + py.choice(words)[1]
            if len(text) > 24:
                text = text[:24].strip()
            font = py.choice(fonts)
            try:
                img = render_word(text, font, rng, py)
            except Exception:
                continue
            name = f"{split[:2]}_{i:06d}.png"
            cv2.imwrite(str(out_img / name), img)
            rows.append({"FILENAME": name, "IDENTITY": text, "is_synthetic": True, "font": font.stem})
            for c in set(text) & set(SPECIAL_LETTERS):
                special_count[(split, c)] += text.count(c)
            if (i + 1) % 2000 == 0:
                print(f"  {split}: {i + 1}/{n}")
        with (dst / split / "labels.csv").open("w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=["FILENAME", "IDENTITY", "is_synthetic", "font"])
            wr.writeheader()
            wr.writerows(rows)
        report["splits"][split] = {"images": len(rows),
                                   "special_letter_occurrences": {c: special_count[(split, c)] for c in SPECIAL_LETTERS}}
        print(f"{split}: {len(rows)} сурет, арнайы әріптер: {report['splits'][split]['special_letter_occurrences']}")
    report["license_note"] = "Қаріптер: SIL OFL 1.1 (Google Fonts). Суреттер толықтай синтетикалық."
    (dst / "synthetic_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--total", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    build(a.total, a.seed)
