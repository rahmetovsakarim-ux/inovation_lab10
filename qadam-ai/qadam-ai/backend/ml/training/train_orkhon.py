"""Орхон CNN классификаторын синтетикалық таңбалармен оқыту (жеңіл режим, 2 thread).

    venv\\Scripts\\python -m backend.ml.training.train_orkhon --epochs 10
"""
from __future__ import annotations

from ..tf_setup import configure

configure()   # TensorFlow-ды 2 thread-пен шектеу — импорттан бұрын

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from datetime import datetime  # noqa: E402

import cv2  # noqa: E402
import keras
import numpy as np
import tensorflow as tf

from ..config import MODELS, OK_SYNTH
from ..orkhon.alphabet import class_names
from ..orkhon.model import build_classifier


def load_split(split: str):
    names = class_names()
    X, y = [], []
    for ci, cid in enumerate(names):
        for p in sorted((OK_SYNTH / "glyphs" / split / cid).glob("*.png")):
            X.append(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE))
            y.append(ci)
    return np.stack(X), np.array(y)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    a = ap.parse_args()
    tf.keras.utils.set_random_seed(42)
    MODELS.mkdir(parents=True, exist_ok=True)
    names = class_names()
    Xtr, ytr = load_split("train")
    Xva, yva = load_split("validation")
    print(f"train={len(Xtr)} validation={len(Xva)} classes={len(names)}")

    aug = keras.Sequential([keras.layers.RandomTranslation(0.08, 0.08, fill_mode="nearest"),
                            keras.layers.RandomContrast(0.3)])

    def ds(X, y, train):
        d = tf.data.Dataset.from_tensor_slices((X, y))
        if train:
            d = d.shuffle(len(X))
        d = d.batch(a.batch).map(lambda x, t: (tf.cast(x, tf.float32)[..., None] / 255.0, t))
        if train:
            d = d.map(lambda x, t: (tf.clip_by_value(aug(x, training=True), 0, 1), t))
        return d.prefetch(2)

    model = build_classifier(len(names))
    model.compile(keras.optimizers.Adam(a.lr), "sparse_categorical_crossentropy", metrics=["accuracy"])
    path = MODELS / "orkhon_cnn.keras"
    t0 = time.time()
    h = model.fit(ds(Xtr, ytr, True), validation_data=ds(Xva, yva, False), epochs=a.epochs, verbose=2,
                  callbacks=[keras.callbacks.ModelCheckpoint(str(path), monitor="val_accuracy", save_best_only=True),
                             keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=4, restore_best_weights=True),
                             keras.callbacks.ReduceLROnPlateau(patience=2, factor=0.5)])
    model.save(path)
    hist = [{"epoch": i + 1, **{k: float(v[i]) for k, v in h.history.items() if k != "learning_rate"}}
            for i in range(len(h.history["loss"]))]
    (MODELS / "orkhon_history.json").write_text(json.dumps(hist, indent=2), encoding="utf-8")
    info = {"trained_at": datetime.now().isoformat(timespec="seconds"),
            "architecture": "Кішкентай CNN: 3×[Conv-BN-ReLU, MaxPool] (16/32/64), GAP, Dropout 0.3, Dense softmax",
            "input": "32×32×1 grayscale tile", "classes": names, "num_classes": len(names),
            "cpu_threads": 2,
            "params": int(model.count_params()), "optimizer": "Adam", "learning_rate": a.lr, "batch_size": a.batch,
            "epochs_requested": a.epochs, "epochs_run": len(hist), "train_minutes": round((time.time() - t0) / 60, 1),
            "data": {"train": int(len(Xtr)), "validation": int(len(Xva)), "is_synthetic": True}}
    (MODELS / "orkhon_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    from ..evaluation.eval_orkhon import run
    run()


if __name__ == "__main__":
    main()
