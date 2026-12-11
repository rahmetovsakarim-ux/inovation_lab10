"""Handwriting деректерін жүктеу: Kaggle subset + синтетикалық қазақша сөздер + 10 демо-сурет."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import HW, HW_DEMO, HW_SYNTH, MAX_STR_LEN, load_charset
from ..preprocessing.handwriting import load_for_model


def _valid(text: str, charset: str) -> bool:
    return 0 < len(text) <= MAX_STR_LEN and all(c in charset for c in text)


def source_table(source: str, split: str) -> tuple[pd.DataFrame, Path]:
    """source: kaggle | synthetic | demo. Қайтарады: (FILENAME, IDENTITY) кестесі және суреттер папкасы."""
    if source == "kaggle":
        csv, img_dir = HW / "labels" / f"{split}.csv", HW / split / "images"
    elif source == "synthetic":
        csv, img_dir = HW_SYNTH / split / "labels.csv", HW_SYNTH / split / "images"
    elif source == "demo":
        csv, img_dir = HW_DEMO / "labels.csv", HW_DEMO
    else:
        raise ValueError(source)
    if not csv.is_file():
        return pd.DataFrame(columns=["FILENAME", "IDENTITY"]), img_dir
    df = pd.read_csv(csv, keep_default_na=False)
    df["IDENTITY"] = df["IDENTITY"].astype(str).str.strip().str.upper()
    if source == "demo" and not df.empty:   # бар суреттер ғана
        df = df[df["FILENAME"].map(lambda f: (img_dir / f).is_file()).astype(bool)]
    return df[["FILENAME", "IDENTITY"]], img_dir


def load_arrays(source: str, split: str, limit: int | None = None, workers: int = 2):
    """Қайтарады: X uint8 (N,256,64), тексттер тізімі, файл атаулары. Charset-ке сыймайтын белгілер алынады."""
    charset = load_charset()
    df, img_dir = source_table(source, split)
    if df.empty:   # бос жиынтықта pandas бос маскіні баған тізімі деп қабылдайды — ерте қайтамыз
        return np.zeros((0, 256, 64), np.uint8), [], []
    df = df[df["IDENTITY"].map(lambda t: _valid(t, charset)).astype(bool)]
    if limit:
        df = df.iloc[:limit]
    paths = [img_dir / f for f in df["FILENAME"]]
    with ThreadPoolExecutor(workers) as ex:
        imgs = list(ex.map(load_for_model, paths))
    keep = [i for i, im in enumerate(imgs) if im is not None]
    X = np.stack([imgs[i] for i in keep]) if keep else np.zeros((0, 256, 64), np.uint8)
    texts = [df["IDENTITY"].iloc[i] for i in keep]
    names = [df["FILENAME"].iloc[i] for i in keep]
    return X, texts, names
