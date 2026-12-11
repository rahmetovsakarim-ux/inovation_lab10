"""Орхон: суреттен таңбаларды табу + классификациялау + Unicode/транслитерация."""
from __future__ import annotations

import json

import cv2
import numpy as np

from ..config import MODELS, OK_META
from .alphabet import UNKNOWN, class_names, orkhon_letters
from .segment import find_glyphs
from .synth import to_glyph_tile

MODEL_PATH = MODELS / "orkhon_cnn.keras"
_model = None


def get_model():
    global _model
    if _model is None:
        import keras
        _model = keras.models.load_model(MODEL_PATH, compile=False)
    return _model


def classify_tiles(tiles: np.ndarray) -> np.ndarray:
    return get_model().predict((tiles.astype(np.float32) / 255.0)[..., None], batch_size=128, verbose=0)


def load_lexicon() -> list[dict]:
    p = OK_META / "lexicon.json"
    if not p.is_file():
        return []
    return json.loads(p.read_text(encoding="utf-8")).get("entries", [])


def recognize(gray: np.ndarray, direction: str = "rtl", polarity: str = "auto", min_conf: float = 0.5) -> dict:
    letters = {l["id"]: l for l in orkhon_letters()}
    names = class_names()
    boxes, binary, pol = find_glyphs(gray, polarity, direction)
    results = []
    if boxes:
        tiles = []
        for b in boxes:
            m = int(max(b.w, b.h) * 0.08) + 2
            crop = gray[max(b.y0 - m, 0):b.y1 + m, max(b.x0 - m, 0):b.x1 + m]
            tiles.append(to_glyph_tile(crop))
        probs = classify_tiles(np.stack(tiles))
        for b, p in zip(boxes, probs):
            top = np.argsort(p)[::-1][:3]
            cid, conf = names[top[0]], float(p[top[0]])
            known = cid != UNKNOWN and conf >= min_conf
            L = letters.get(cid)
            results.append({
                "box": [b.x0, b.y0, b.x1, b.y1], "line": b.line,
                "class_id": cid if known else UNKNOWN, "confidence": round(conf, 4),
                "char": L["char"] if known else None, "codepoint": L["codepoint"] if known else None,
                "translit": L["translit"] if known else None, "status": "ok" if known else "unknown",
                "top3": [{"class_id": names[k], "char": letters[names[k]]["char"] if names[k] in letters else None,
                          "prob": round(float(p[k]), 4)} for k in top],
            })
    # жолдар бойынша мәтін
    lines = {}
    for r in results:
        lines.setdefault(r["line"], []).append(r)
    unicode_lines = ["".join(r["char"] or "�" for r in L) for _, L in sorted(lines.items())]
    translit_lines = ["-".join(r["translit"] or "?" for r in L) for _, L in sorted(lines.items())]
    # сөздік: тек lexicon.json-да дәл сәйкес келсе
    lex = load_lexicon()
    matches = [e for e in lex if any(e.get("runic") and e["runic"] in u for u in unicode_lines)]
    return {"glyphs": results, "unicode": "\n".join(unicode_lines), "transliteration": "\n".join(translit_lines),
            "num_detected": len(results), "num_unknown": sum(r["status"] == "unknown" for r in results),
            "polarity": pol, "direction": direction, "lexicon_matches": matches,
            "mean_confidence": round(float(np.mean([r["confidence"] for r in results])), 4) if results else None,
            "binary": binary}
