"""Handwriting моделін бағалау: Kaggle test, синтетикалық test, 10 демо-сурет — БӨЛЕК.

    venv\\Scripts\\python -m backend.ml.evaluation.eval_handwriting
Нәтиже: trained_models/handwriting_eval.json
"""
from __future__ import annotations

import json
from datetime import datetime

import keras
import numpy as np

from ..config import MODELS, SPECIAL_LETTERS, load_charset
from ..handwriting.data import load_arrays
from ..handwriting.model import ctc_loss, greedy_decode
from .metrics import evaluate, per_letter_recall


def load_model():
    return keras.models.load_model(MODELS / "handwriting_crnn.keras", custom_objects={"ctc_loss": ctc_loss},
                                   compile=False)


def run() -> dict:
    charset = load_charset()
    model = load_model()
    out = {"evaluated_at": datetime.now().isoformat(timespec="seconds"), "sets": {}}
    for name, src in [("kaggle_test", "kaggle"), ("synthetic_test", "synthetic"), ("demo10", "demo")]:
        X, texts, files = load_arrays(src, "test")
        if len(X) == 0:
            out["sets"][name] = {"samples": 0, "note": "дерек жоқ"}
            continue
        probs = model.predict((X.astype(np.float32) / 255.0)[..., None], batch_size=128, verbose=0)
        preds, confs = greedy_decode(probs, charset)
        m = evaluate(texts, preds)
        m["special_letters"] = per_letter_recall(texts, preds, SPECIAL_LETTERS)
        n_show = len(X) if src == "demo" else 40
        m["examples"] = [{"file": f, "truth": t, "pred": p, "confidence": round(c, 4), "correct": t == p}
                         for f, t, p, c in list(zip(files, texts, preds, confs))[:n_show]]
        out["sets"][name] = m
        print(f"{name:15s} n={m['samples']:5d}  CER={m['cer']:.4f}  WER={m['wer']:.4f}  "
              f"CharAcc={m['char_accuracy']:.4f}  WordAcc={m['word_accuracy']:.4f}")
    (MODELS / "handwriting_eval.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run()
