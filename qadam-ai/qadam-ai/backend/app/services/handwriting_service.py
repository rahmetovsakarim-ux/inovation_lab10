"""MODE 01 — Handwriting: модельді жүктеу және тану."""
from __future__ import annotations

import json
import threading

import numpy as np
from fastapi import HTTPException

from ...ml.config import MODELS, SPECIAL_LETTERS, load_charset
from ...ml.evaluation.metrics import levenshtein
from ...ml.handwriting.model import greedy_decode
from ...ml.preprocessing.handwriting import preprocess

MODEL_PATH = MODELS / "handwriting_crnn.keras"
_lock = threading.Lock()
_state = {"model": None, "mtime": None}


def model_available() -> bool:
    return MODEL_PATH.is_file()


def _get_model():
    if not model_available():
        raise HTTPException(503, "Handwriting моделі әлі оқытылмаған (Not trained yet). "
                                 "README → «Model training» бөлімін қараңыз.")
    mtime = MODEL_PATH.stat().st_mtime
    with _lock:
        if _state["model"] is None or _state["mtime"] != mtime:   # қайта оқытылса — жаңасын жүктейміз
            import keras
            from ...ml.handwriting.model import ctc_loss
            _state["model"] = keras.models.load_model(MODEL_PATH, custom_objects={"ctc_loss": ctc_loss}, compile=False)
            _state["mtime"] = mtime
        return _state["model"]


def special_letters_warning() -> str | None:
    """Арнайы әріптер оқу деректерінде болмаса — ескерту (04_KAZAKH_LATIN_ALPHABET_2021.md, 4-тармақ)."""
    info = MODELS / "handwriting_info.json"
    if info.is_file():
        data = json.loads(info.read_text(encoding="utf-8")).get("data", {})
        if data.get("synthetic", {}).get("train", 0) > 0:
            return ("Ä, Ğ, İ, Ŋ, Ö, Ş, Ū, Ü әріптері тек синтетикалық (қаріппен жасалған) деректермен оқытылған — "
                    "нақты қолжазбадағы дәлдігі шектеулі болуы мүмкін.")
    return f"{', '.join(SPECIAL_LETTERS)} әріптері әлі оқытылмаған."


def recognize(img: np.ndarray, truth: str | None):
    model = _get_model()
    charset = load_charset()
    x, canvas = preprocess(img)
    probs = model.predict((x.astype(np.float32) / 255.0)[None, ..., None], verbose=0)
    texts, confs = greedy_decode(probs, charset)
    text, conf = texts[0], confs[0]
    comparison = None
    if truth:
        t = truth.strip().upper()
        cer = levenshtein(t, text) / max(1, len(t))
        comparison = {"truth": t, "prediction": text, "cer": cer, "char_accuracy": max(0.0, 1 - cer),
                      "word_correct": t == text}
    return text, conf, canvas, comparison
