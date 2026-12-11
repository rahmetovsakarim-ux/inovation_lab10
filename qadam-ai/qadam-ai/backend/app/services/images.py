"""Жүктелген файлды тексеру және суретті data URL-ге айналдыру."""
from __future__ import annotations

import base64

import cv2
import numpy as np
from fastapi import HTTPException, UploadFile

from ..core.config import ALLOWED_TYPES, MAX_UPLOAD_MB


async def read_upload(file: UploadFile) -> tuple[np.ndarray, bytes]:
    if file.content_type and file.content_type.lower() not in ALLOWED_TYPES:
        raise HTTPException(415, f"Қолдау көрсетілмейтін формат: {file.content_type}. PNG, JPG, JPEG жүктеңіз.")
    data = await file.read()
    if not data:
        raise HTTPException(400, "Файл бос.")
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"Файл тым үлкен (>{MAX_UPLOAD_MB:.0f} MB).")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "Суретті оқу мүмкін болмады — файл бұзылған немесе сурет емес.")
    return img, data


def to_data_url(img: np.ndarray, ext: str = ".png", quality: int = 85) -> str:
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext == ".jpg" else []
    ok, buf = cv2.imencode(ext, img, params)
    mime = "image/jpeg" if ext == ".jpg" else "image/png"
    return f"data:{mime};base64," + base64.b64encode(buf).decode()


def thumbnail(img: np.ndarray, max_side: int = 160) -> str:
    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w))
    return to_data_url(cv2.resize(img, (int(w * s) or 1, int(h * s) or 1), interpolation=cv2.INTER_AREA), ".jpg", 70)
