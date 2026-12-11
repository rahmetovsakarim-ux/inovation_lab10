"""Орхон таңбалары: Unicode Old Turkic блогындағы (U+10C00–U+10C48) 42 «ORKHON» таңбасы.

Транслитерация Unicode таңба атауларынан түркологиялық белгілеуге келтірілген
(¹ — жуан/артқы қатар дауыстылармен, ² — жіңішке/алдыңғы қатар дауыстылармен).
Бұл — анықтамалық кесте; ғылыми басылымдармен (Thomsen 1896, Tekin 1968, TurkicNLP) салыстырып тексеру ұсынылады.
"""
from __future__ import annotations

import json
import unicodedata

from ..config import OK_META

# Unicode атауының соңғы бөлігі → латын транслитерациясы
NAME2LAT = {
    "A": "a/ä", "I": "ı/i", "O": "o/u", "OE": "ö/ü",
    "AB": "b¹", "AEB": "b²", "AG": "g¹", "AEG": "g²", "AD": "d¹", "AED": "d²", "EZ": "z",
    "AY": "y¹", "AEY": "y²", "AEK": "k²", "OEK": "ök/ük", "AL": "l¹", "AEL": "l²", "ELT": "lt",
    "EM": "m", "AN": "n¹", "AEN": "n²", "ENT": "nt", "ENC": "nč", "ENY": "ny", "ENG": "ŋ",
    "EP": "p", "OP": "op/up", "IC": "ič/ıč", "EC": "č", "AQ": "q", "IQ": "ıq/qı", "OQ": "oq/uq",
    "AR": "r¹", "AER": "r²", "AS": "s¹", "AES": "s²", "ASH": "š", "ESH": "š²", "AT": "t¹", "AET": "t²",
    "OT": "ot/ut", "BASH": "baš",
}

UNKNOWN = "unknown"


def orkhon_letters() -> list[dict]:
    out = []
    for cp in range(0x10C00, 0x10C50):
        try:
            name = unicodedata.name(chr(cp))
        except ValueError:
            continue
        if " ORKHON " not in name:
            continue
        short = name.split(" ORKHON ")[1]
        out.append({"id": f"ORKHON_{short}", "char": chr(cp), "codepoint": f"U+{cp:04X}",
                    "unicode_name": name, "translit": NAME2LAT[short]})
    return out


def class_names() -> list[str]:
    return [l["id"] for l in orkhon_letters()] + [UNKNOWN]


def write_metadata() -> None:
    OK_META.mkdir(parents=True, exist_ok=True)
    data = {"source": "Unicode 5.2+ Old Turkic block U+10C00–U+10C4F (https://www.unicode.org/charts/PDF/U10C00.pdf)",
            "license": "Unicode License v3",
            "translit_note": __doc__.strip(),
            "direction": "right-to-left",
            "letters": orkhon_letters()}
    (OK_META / "orkhon_alphabet.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
