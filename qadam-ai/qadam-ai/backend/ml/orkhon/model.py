"""Орхон таңбаларының кішкентай CNN классификаторы (32×32 grayscale → 42 таңба + unknown).

Жеңіл режим: ~30 мың параметр, CPU-да бір epoch бірнеше секунд.
"""
from __future__ import annotations

from keras import Model, layers

from .synth import GLYPH


def build_classifier(num_classes: int) -> Model:
    inp = layers.Input((GLYPH, GLYPH, 1), name="glyph")
    x = inp
    for f in (16, 32, 64):
        x = layers.Conv2D(f, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D()(x)          # 32 → 16 → 8 → 4
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(num_classes, activation="softmax")(x)
    return Model(inp, out, name="qadam_orkhon_cnn_small")
