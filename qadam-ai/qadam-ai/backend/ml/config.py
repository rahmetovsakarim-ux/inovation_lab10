"""QADAM AI — ортақ жолдар мен тұрақтылар."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # backend/
PROJECT = ROOT.parent
DATASETS = ROOT / "datasets"
MODELS = ROOT / "trained_models"

HW = DATASETS / "handwriting"
HW_FONTS = HW / "fonts_candidates"
HW_SYNTH = HW / "synthetic_kk"                      # синтетикалық қазақша сөздер
HW_DEMO = HW / "kazakh_demo_test"                   # 10 нақты демо-сурет (ТЕК тест)
ALPHABET_JSON = ROOT / "ml" / "handwriting" / "kazakh_latin_alphabet.json"

OK = DATASETS / "orkhon"
OK_FONT = OK / "raw" / "fonts" / "NotoSansOldTurkic-Regular.ttf"
OK_SYNTH = OK / "synthetic"
OK_TEST = OK / "test"                               # пайдаланушының нақты суреттері
OK_META = OK / "metadata"

# 7-зертханалық жұмыстағы кіріс өлшемі
IMG_H, IMG_W = 64, 256
MAX_STR_LEN = 24


def load_charset() -> str:
    """Модель символдары (бас әріптер) — kazakh_latin_alphabet.json ішінен."""
    return json.loads(ALPHABET_JSON.read_text(encoding="utf-8"))["model_charset_uppercase"]


SPECIAL_LETTERS = "ÄĞİŊÖŞŪÜ"
