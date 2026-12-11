"""Pydantic схемалары."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Comparison(BaseModel):
    truth: str
    prediction: str
    cer: float
    char_accuracy: float
    word_correct: bool


class HandwritingResult(BaseModel):
    id: int
    text: str
    confidence: float | None = Field(None, description="Greedy CTC жолының ықтималдығының геометриялық ортасы (калибрленбеген)")
    processed_image: str = Field(..., description="Модельге берілген 64×256 сурет (data URL)")
    comparison: Comparison | None = None
    untrained_letters_warning: str | None = None
    model_version: str | None = None


class TopK(BaseModel):
    class_id: str
    char: str | None
    prob: float


class Glyph(BaseModel):
    index: int
    box: list[int]
    line: int
    class_id: str
    confidence: float
    char: str | None
    codepoint: str | None
    translit: str | None
    status: Literal["ok", "unknown"]
    top3: list[TopK]
    crop: str


class OrkhonResult(BaseModel):
    id: int
    glyphs: list[Glyph]
    unicode: str
    transliteration: str
    num_detected: int
    num_unknown: int
    mean_confidence: float | None
    polarity: str
    direction: str
    overlay_image: str
    binary_image: str
    lexicon_matches: list[dict]
    experimental: bool = True
    warnings: list[str]


class TrainRequest(BaseModel):
    model: Literal["handwriting", "orkhon"]
    epochs: int = Field(10, ge=1, le=300)
