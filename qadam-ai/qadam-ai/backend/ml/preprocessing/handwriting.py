"""Handwriting суретін модельге дайындау (7-зертханалық preprocess әдістемесі).

Зертханада: 64x256 ақ фонға сол жоғарыдан орналастыру, 90° бұру, /255.
Біз де дәл солай істейміз, бірақ кесіп тастаудың орнына арақатынасты сақтап
кішірейтеміз (пайдаланушы суреттері кез келген өлшемде болуы мүмкін), және
жарық біркелкі еместігін түзетеміз.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..config import IMG_H, IMG_W


def to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY if img.shape[2] == 4 else cv2.COLOR_BGR2GRAY)
    return img


def normalize_illumination(gray: np.ndarray) -> np.ndarray:
    """Фонды бағалап бөледі: қағаздың көлеңкесі/градиенті жойылады, жазу қара болып қалады."""
    h, w = gray.shape
    k = max(15, (min(h, w) // 2) | 1)
    bg = cv2.medianBlur(gray, k if k % 2 else k + 1) if max(h, w) < 1500 else cv2.GaussianBlur(gray, (0, 0), k / 3)
    out = cv2.divide(gray, np.maximum(bg, 1), scale=255)
    lo, hi = np.percentile(out, 1), np.percentile(out, 99.5)
    if hi - lo < 10:
        return out
    return np.clip((out.astype(np.float32) - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)


def crop_to_ink(gray: np.ndarray, pad: int = 4) -> np.ndarray:
    """Жазудың айналасындағы артық бос жерді қияды (Otsu бойынша)."""
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ys, xs = np.where(th > 0)
    if len(xs) < 20:
        return gray
    h, w = gray.shape
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, w)
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, h)
    return gray[y0:y1, x0:x1]


def fit_to_canvas(gray: np.ndarray) -> np.ndarray:
    """Арақатынасты сақтап 64x256 ішіне сыйғызады, қалғаны ақ."""
    h, w = gray.shape
    scale = min(IMG_H / h, IMG_W / w)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    resized = cv2.resize(gray, (nw, nh), interpolation=interp)
    canvas = np.full((IMG_H, IMG_W), 255, np.uint8)
    y0 = (IMG_H - nh) // 2
    canvas[y0:y0 + nh, :nw] = resized
    return canvas


def preprocess(img: np.ndarray, crop: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """BGR/grayscale → (модель кірісі uint8 (256,64), қарау үшін uint8 (64,256)).

    Модель кірісі: 90° бұрылған (7-зертхана). [0,1] нормализация модельге беру алдында жасалады.
    """
    gray = to_gray(img)
    gray = normalize_illumination(gray)
    if crop:
        gray = crop_to_ink(gray)
    canvas = fit_to_canvas(gray)
    return cv2.rotate(canvas, cv2.ROTATE_90_CLOCKWISE), canvas


def load_for_model(path) -> np.ndarray | None:
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    return preprocess(img)[0]
