"""Dataset статистикасы — тек дискідегі нақты файлдардан. Жоқ болса 0."""
from __future__ import annotations

import base64
import csv
import json
import random
from collections import Counter
from pathlib import Path

from ...ml.config import DATASETS, HW, HW_DEMO, HW_SYNTH, OK_SYNTH, OK_TEST, SPECIAL_LETTERS
from ...ml.orkhon.alphabet import UNKNOWN, orkhon_letters

IMG = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


def _count(folder: Path) -> int:
    return sum(1 for p in folder.rglob("*") if p.suffix.lower() in IMG) if folder.exists() else 0


def _csv_rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def handwriting_stats() -> dict:
    splits = ("train", "validation", "test")
    kaggle = {s: {"images": _count(HW / s / "images"), "labels": len(_csv_rows(HW / "labels" / f"{s}.csv"))} for s in splits}
    synth = {s: {"images": _count(HW_SYNTH / s / "images"), "labels": len(_csv_rows(HW_SYNTH / s / "labels.csv"))} for s in splits}
    chars = Counter()
    for s in splits:
        for r in _csv_rows(HW / "labels" / f"{s}.csv") + _csv_rows(HW_SYNTH / s / "labels.csv"):
            chars.update(r.get("IDENTITY", ""))
    demo_rows = _csv_rows(HW_DEMO / "labels.csv")
    demo_present = [r for r in demo_rows if (HW_DEMO / r["FILENAME"]).is_file()]
    return {"kaggle": kaggle, "synthetic": synth,
            "demo_test": {"expected": len(demo_rows), "present": len(demo_present)},
            "char_frequency": dict(sorted(chars.items(), key=lambda kv: -kv[1])),
            "special_letters": {c: chars.get(c, 0) for c in SPECIAL_LETTERS},
            "subset_report": _json(HW / "subset_report.json"),
            "synthetic_report": _json(HW_SYNTH / "synthetic_report.json")}


def orkhon_stats() -> dict:
    glyph = {}
    for s in ("train", "validation", "test"):
        d = OK_SYNTH / "glyphs" / s
        glyph[s] = _count(d)
    per_class = {}
    for l in orkhon_letters() + [{"id": UNKNOWN}]:
        per_class[l["id"]] = sum(_count(OK_SYNTH / "glyphs" / s / l["id"]) for s in ("train", "validation", "test"))
    real = [p.name for p in sorted(OK_TEST.glob("*")) if p.suffix.lower() in IMG] if OK_TEST.exists() else []
    return {"synthetic_glyphs": glyph, "synthetic_lines": _count(OK_SYNTH / "lines"),
            "real_test_images": len(real), "real_test_files": real,
            "real_annotations": (OK_TEST / "annotations.csv").is_file(),
            "per_class": per_class, "classes": len(orkhon_letters()) + 1,
            "synthetic_report": _json(OK_SYNTH / "synthetic_report.json")}


def stats() -> dict:
    hw, ok = handwriting_stats(), orkhon_stats()
    hw_real = sum(v["images"] for v in hw["kaggle"].values()) + hw["demo_test"]["present"]
    hw_syn = sum(v["images"] for v in hw["synthetic"].values())
    ok_syn = sum(ok["synthetic_glyphs"].values()) + ok["synthetic_lines"]
    return {"handwriting": hw, "orkhon": ok,
            "totals": {"handwriting_real": hw_real, "handwriting_synthetic": hw_syn,
                       "orkhon_real": ok["real_test_images"], "orkhon_synthetic": ok_syn},
            "sources": _json(DATASETS / "sources" / "dataset_sources.json")}


def _b64(p: Path) -> str:
    mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(p.read_bytes()).decode()


def samples(source: str, n: int = 12, cls: str | None = None) -> list[dict]:
    rnd = random.Random()
    if source == "kaggle":
        rows = _csv_rows(HW / "labels" / "train.csv")
        pick = rnd.sample(rows, min(n, len(rows)))
        return [{"image": _b64(HW / "train" / "images" / r["FILENAME"]), "label": r["IDENTITY"], "synthetic": False}
                for r in pick if (HW / "train" / "images" / r["FILENAME"]).is_file()]
    if source == "synthetic":
        rows = _csv_rows(HW_SYNTH / "train" / "labels.csv")
        pick = rnd.sample(rows, min(n, len(rows)))
        return [{"image": _b64(HW_SYNTH / "train" / "images" / r["FILENAME"]), "label": r["IDENTITY"],
                 "synthetic": True, "font": r.get("font")} for r in pick]
    if source == "demo":
        return [{"image": _b64(HW_DEMO / r["FILENAME"]), "label": r["IDENTITY"], "synthetic": False}
                for r in _csv_rows(HW_DEMO / "labels.csv") if (HW_DEMO / r["FILENAME"]).is_file()]
    if source == "orkhon":
        letters = {l["id"]: l for l in orkhon_letters()}
        ids = [cls] if cls else list(letters) + [UNKNOWN]
        out = []
        for cid in rnd.sample(ids, min(n, len(ids))) if not cls else ids * n:
            files = sorted((OK_SYNTH / "glyphs" / "train" / cid).glob("*.png"))
            if files:
                L = letters.get(cid, {})
                out.append({"image": _b64(rnd.choice(files)), "label": cid, "char": L.get("char"),
                            "codepoint": L.get("codepoint"), "translit": L.get("translit"), "synthetic": True})
            if len(out) >= n:
                break
        return out
    if source == "orkhon_real":
        return [{"image": _b64(p), "label": p.name, "synthetic": False}
                for p in sorted(OK_TEST.glob("*")) if p.suffix.lower() in IMG][:n]
    return []
