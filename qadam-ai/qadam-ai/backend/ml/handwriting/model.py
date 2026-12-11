"""CRNN: 3×Conv(32/64/128) + 2×BiLSTM(256) + CTC — 7-зертханалық жұмыстағы архитектура.

Keras 3 үшін CTC шығынын `tf.nn.ctc_loss` арқылы жасаймыз (зертханадағы K.ctc_batch_cost баламасы).
blank класы — соңғы индекс (len(charset)), зертханадағыдай.
"""
from __future__ import annotations

import numpy as np
import tensorflow as tf
from keras import Model, layers, regularizers

from ..config import IMG_H, IMG_W, MAX_STR_LEN

TIMESTEPS = 64
INPUT_TRIM = 2     # зертханада y_pred[:, 2:, :] — алғашқы 2 қадам CTC-ге кірмейді


VARIANTS = {
    # 7-зертханадағы түпнұсқа өлшемдер
    "lab": {"conv": (32, 64, 128), "dense": 64, "lstm": 256},
    # жеңіл режим: құрылымы бірдей, өлшемі ~15 есе кіші (ноутбук CPU үшін)
    "small": {"conv": (16, 32, 64), "dense": 32, "lstm": 64},
}


def build_crnn(num_classes: int, variant: str = "lab") -> Model:
    """num_classes = len(charset) + 1 (CTC blank). variant: lab | small."""
    v = VARIANTS[variant]
    c1, c2, c3 = v["conv"]
    inp = layers.Input(name="input", shape=(IMG_W, IMG_H, 1))
    x = layers.Conv2D(c1, 3, padding="same", kernel_initializer="he_normal")(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.Conv2D(c2, 3, padding="same", kernel_initializer="he_normal",
                      kernel_regularizer=regularizers.l1_l2(1e-4, 1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.3)(x)

    x = layers.Conv2D(c3, 3, padding="same", kernel_initializer="he_normal",
                      kernel_regularizer=regularizers.l1_l2(1e-4, 1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((1, 2))(x)
    x = layers.Dropout(0.3)(x)

    x = layers.Reshape((TIMESTEPS, (IMG_H // 8) * c3))(x)
    x = layers.Dense(v["dense"], activation="relu", kernel_initializer="he_normal")(x)
    x = layers.Bidirectional(layers.LSTM(v["lstm"], return_sequences=True))(x)
    x = layers.Bidirectional(layers.LSTM(v["lstm"], return_sequences=True))(x)
    x = layers.Dense(num_classes, kernel_initializer="he_normal")(x)
    out = layers.Activation("softmax", name="softmax")(x)
    return Model(inp, out, name="qadam_crnn")


def ctc_loss(y_true, y_pred):
    """y_true: (B, MAX_STR_LEN+1) = [label_len, c0, c1, ...] (қалғаны 0).
    y_pred: (B, TIMESTEPS, C) softmax."""
    y_true = tf.cast(y_true, tf.int32)
    label_len = y_true[:, 0]
    labels = y_true[:, 1:]
    probs = y_pred[:, INPUT_TRIM:, :]
    logit_len = tf.fill([tf.shape(probs)[0]], tf.shape(probs)[1])
    loss = tf.nn.ctc_loss(labels=labels, logits=tf.math.log(probs + 1e-8), label_length=label_len,
                          logit_length=logit_len, logits_time_major=False, blank_index=-1)
    return tf.reduce_mean(loss)


def encode_labels(texts: list[str], charset: str) -> np.ndarray:
    out = np.zeros((len(texts), MAX_STR_LEN + 1), np.int32)
    for i, t in enumerate(texts):
        ids = [charset.index(c) for c in t[:MAX_STR_LEN]]
        out[i, 0] = len(ids)
        out[i, 1:1 + len(ids)] = ids
    return out


def greedy_decode(probs: np.ndarray, charset: str) -> tuple[list[str], list[float]]:
    """Greedy CTC декодтау. Қайтарады: мәтіндер және сенімділік (таңдалған жолдың орташа ықтималдығының
    геометриялық ортасы — тек индикатор, калибрленген ықтималдық емес)."""
    blank = len(charset)
    probs = probs[:, INPUT_TRIM:, :]
    best = probs.argmax(-1)
    conf = probs.max(-1)
    texts, confs = [], []
    for seq, cs in zip(best, conf):
        chars, ps, prev = [], [], blank
        for k, c in zip(seq, cs):
            if k != prev and k != blank:
                chars.append(charset[k])
                ps.append(c)
            prev = k
        texts.append("".join(chars))
        confs.append(float(np.exp(np.mean(np.log(np.maximum(ps, 1e-8))))) if ps else 0.0)
    return texts, confs
