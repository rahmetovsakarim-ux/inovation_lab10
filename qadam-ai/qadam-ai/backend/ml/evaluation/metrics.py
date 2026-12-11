"""CER / WER / Character Accuracy / Word Accuracy.

CER = Левенштейн қашықтығы(символдар) / нақты мәтіннің ұзындығы (барлық үлгілер бойынша қосынды).
WER = Левенштейн қашықтығы(сөздер) / нақты сөздер саны.
Character Accuracy = max(0, 1 − CER). Word Accuracy = дәл сәйкес келген жолдар үлесі.
"""
from __future__ import annotations

from collections import defaultdict


def levenshtein(a, b) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def evaluate(truths: list[str], preds: list[str]) -> dict:
    n = len(truths)
    if n == 0:
        return {"samples": 0, "cer": None, "wer": None, "char_accuracy": None, "word_accuracy": None}
    char_err = sum(levenshtein(t, p) for t, p in zip(truths, preds))
    char_tot = sum(len(t) for t in truths)
    word_err = sum(levenshtein(t.split(), p.split()) for t, p in zip(truths, preds))
    word_tot = sum(len(t.split()) for t in truths)
    exact = sum(t == p for t, p in zip(truths, preds))
    cer = char_err / max(char_tot, 1)
    return {"samples": n, "cer": cer, "wer": word_err / max(word_tot, 1),
            "char_accuracy": max(0.0, 1 - cer), "word_accuracy": exact / n}


def per_letter_recall(truths: list[str], preds: list[str], letters: str) -> dict:
    """Әр арнайы әріп үшін: нақты мәтінде кездескен әріптің қаншасы болжамда да бар (мультижиын бойынша)."""
    hit, tot = defaultdict(int), defaultdict(int)
    for t, p in zip(truths, preds):
        for ch in set(t):
            if ch in letters:
                tot[ch] += t.count(ch)
                hit[ch] += min(t.count(ch), p.count(ch))
    return {ch: {"occurrences": tot[ch], "recalled": hit[ch],
                 "recall": (hit[ch] / tot[ch]) if tot[ch] else None} for ch in letters}
