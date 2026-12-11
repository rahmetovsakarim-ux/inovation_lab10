"""Орхон бағалауы — үш бөлек нәтиже:
1. synthetic_glyph_test — жеке синтетикалық таңбалар (классификатор дәлдігі);
2. synthetic_lines      — синтетикалық тас жолдары: сегментация + тану (end-to-end);
3. real_test            — backend/datasets/orkhon/test/ ішіндегі НАҚТЫ суреттер.
   annotations.csv (FILENAME,UNICODE) болса — дәлдік есептеледі; болмаса тек болжамдар сақталады.

    venv\\Scripts\\python -m backend.ml.evaluation.eval_orkhon
"""
from __future__ import annotations

import csv
import json
from datetime import datetime

import cv2
import numpy as np

from ..config import MODELS, OK_SYNTH, OK_TEST
from ..orkhon.alphabet import class_names
from ..orkhon.recognize import classify_tiles, recognize
from .metrics import evaluate, levenshtein

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def read_gray(p):
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)


def run() -> dict:
    names = class_names()
    out = {"evaluated_at": datetime.now().isoformat(timespec="seconds"), "sets": {}}

    # 1. жеке таңбалар
    X, y = [], []
    for ci, cid in enumerate(names):
        for p in sorted((OK_SYNTH / "glyphs" / "test" / cid).glob("*.png")):
            X.append(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE))
            y.append(ci)
    if X:
        pred = classify_tiles(np.stack(X)).argmax(1)
        y = np.array(y)
        per = {names[c]: float((pred[y == c] == c).mean()) for c in range(len(names)) if (y == c).any()}
        out["sets"]["synthetic_glyph_test"] = {"samples": int(len(y)), "accuracy": float((pred == y).mean()),
                                               "per_class_accuracy": per, "is_synthetic": True}
        print(f"synthetic glyph test: n={len(y)} acc={(pred == y).mean():.4f}")

    # 2. синтетикалық жолдар
    lines_csv = OK_SYNTH / "lines" / "lines.csv"
    if lines_csv.is_file():
        rows = list(csv.DictReader(lines_csv.open(encoding="utf-8")))
        truths, preds, det_ok = [], [], 0
        for r in rows:
            res = recognize(read_gray(OK_SYNTH / "lines" / "images" / r["FILENAME"]), direction="rtl")
            p = res["unicode"].replace("\n", "")
            truths.append(r["UNICODE"])
            preds.append(p)
            det_ok += res["num_detected"] == len(r["UNICODE"])   # Python len() = code point саны
        m = evaluate(truths, preds)
        m.update({"detection_count_exact": det_ok / len(rows), "is_synthetic": True})
        out["sets"]["synthetic_lines"] = m
        print(f"synthetic lines: n={len(rows)} CER={m['cer']:.4f} seq_acc={m['word_accuracy']:.4f} det={det_ok/len(rows):.3f}")

    # 3. нақты суреттер
    files = sorted(p for p in OK_TEST.glob("*") if p.suffix.lower() in IMG_EXT)
    ann = {}
    if (OK_TEST / "annotations.csv").is_file():
        ann = {r["FILENAME"]: r["UNICODE"] for r in csv.DictReader((OK_TEST / "annotations.csv").open(encoding="utf-8"))}
    real = []
    for p in files:
        g = read_gray(p)
        if g is None:
            continue
        res = recognize(g)
        item = {"file": p.name, "detected": res["num_detected"], "unknown": res["num_unknown"],
                "unicode": res["unicode"], "transliteration": res["transliteration"],
                "mean_confidence": res["mean_confidence"], "polarity": res["polarity"]}
        if p.name in ann:
            t, pr = ann[p.name], res["unicode"].replace("\n", "")
            item.update({"truth": t, "cer": levenshtein(t, pr) / max(1, len(t))})
        real.append(item)
    labeled = [r for r in real if "truth" in r]
    out["sets"]["real_test"] = {
        "images": len(real), "annotated": len(labeled),
        "cer": (sum(r["cer"] * len(r["truth"]) for r in labeled) / sum(len(r["truth"]) for r in labeled)) if labeled else None,
        "note": "Нақты суреттер. annotations.csv жоқ болса, дәлдік есептелмейді — тек болжам." ,
        "results": real, "is_synthetic": False}
    print(f"real test: images={len(real)} annotated={len(labeled)}")
    (MODELS / "orkhon_eval.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run()
