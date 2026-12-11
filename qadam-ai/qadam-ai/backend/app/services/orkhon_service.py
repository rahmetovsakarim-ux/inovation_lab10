"""MODE 02 — Orkhon AI (эксперименттік)."""
from __future__ import annotations

import cv2
import numpy as np
from fastapi import HTTPException

from ...ml.orkhon import recognize as rec
from .images import to_data_url


def model_available() -> bool:
    return rec.MODEL_PATH.is_file()


def recognize(img: np.ndarray, direction: str, polarity: str, min_conf: float) -> dict:
    if not model_available():
        raise HTTPException(503, "Orkhon моделі әлі оқытылмаған (Not trained yet).")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    scale = 1.0
    if max(gray.shape) > 2000:                    # өте үлкен фото — өңдеу жылдамдығы үшін кішірейту
        scale = 2000 / max(gray.shape)
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    try:
        res = rec.recognize(gray, direction=direction, polarity=polarity, min_conf=min_conf)
    except Exception as e:  # pragma: no cover
        raise HTTPException(500, f"Орхон тану қатесі: {e}") from e

    overlay = img.copy()
    t = max(1, int(max(img.shape[:2]) / 600))
    glyphs = []
    for i, g in enumerate(res["glyphs"]):
        x0, y0, x1, y1 = g["box"]
        color = (67, 123, 167) if g["status"] == "ok" else (60, 60, 200)   # BGR: қола / қызыл
        cv2.rectangle(overlay, (x0, y0), (x1, y1), color, t + 1)
        cv2.putText(overlay, str(i + 1), (x0, max(12, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4 * t + 0.2, color, t)
        m = int(max(x1 - x0, y1 - y0) * 0.08) + 2
        crop = img[max(y0 - m, 0):y1 + m, max(x0 - m, 0):x1 + m]
        glyphs.append({**g, "index": i + 1, "crop": to_data_url(crop, ".jpg", 80)})

    warnings = ["Эксперименттік режим: модель тек синтетикалық (қаріптен жасалған) таңбалармен оқытылған. "
                "Нақты тас жазбаларындағы дәлдік тексерілмеген немесе шектеулі."]
    if res["num_detected"] == 0:
        warnings.append("Таңбалар табылмады. Суретті жақынырақ қиып немесе полярлықты (dark/light) өзгертіп көріңіз.")
    if res["num_unknown"]:
        warnings.append(f"{res['num_unknown']} таңба танылмады немесе сенімділігі шектен төмен (unknown).")
    if not res["lexicon_matches"]:
        warnings.append("Сөздік бойынша сәйкестік табылмады (lexicon.json).")
    return {**{k: v for k, v in res.items() if k not in ("binary", "glyphs")}, "glyphs": glyphs,
            "overlay_image": to_data_url(overlay, ".jpg", 85),
            "binary_image": to_data_url(255 - res["binary"], ".png"), "warnings": warnings, "experimental": True}
