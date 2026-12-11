"""CRNN+CTC моделін оқыту (7-зертхана әдістемесі, CPU-ға бейімделген параметрлер).

    venv\\Scripts\\python -m backend.ml.training.train_handwriting --epochs 25 --batch 32

Зертханадағы түпнұсқа: Adam lr=0.0002, batch=8, 300 epoch. 30 000 суретпен CPU-да 300 epoch бірнеше
тәулікке созылады, сондықтан әдепкі: batch=32, lr=0.0005, ≤25 epoch + EarlyStopping + уақыт шегі.
Нақты қолданылған параметрлер trained_models/handwriting_info.json ішіне жазылады.
"""
from __future__ import annotations

from ..tf_setup import configure

configure()   # TensorFlow-ды 2 thread-пен шектеу — импорттан бұрын

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from datetime import datetime  # noqa: E402

import keras  # noqa: E402
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

from ..config import MODELS, load_charset  # noqa: E402
from ..evaluation.metrics import evaluate  # noqa: E402
from ..handwriting.data import load_arrays  # noqa: E402
from ..handwriting.model import VARIANTS, build_crnn, ctc_loss, encode_labels, greedy_decode  # noqa: E402


def to_input(X: np.ndarray) -> np.ndarray:
    return (X.astype(np.float32) / 255.0)[..., None]


class EvalCallback(keras.callbacks.Callback):
    """Әр epoch соңында нақты CER/Word Accuracy есептейді (Kaggle және синтетика бөлек)."""

    def __init__(self, sets: dict, charset: str, budget_min: float | None):
        super().__init__()
        self.sets, self.charset = sets, charset
        self.t0, self.budget = time.time(), budget_min
        self.rows = []

    def on_epoch_end(self, epoch, logs=None):
        row = {"epoch": epoch + 1, "loss": float(logs["loss"]), "val_loss": float(logs.get("val_loss", np.nan)),
               "minutes": round((time.time() - self.t0) / 60, 2)}
        for name, (X, texts) in self.sets.items():
            if len(X) == 0:
                continue
            preds, _ = greedy_decode(self.model.predict(to_input(X), batch_size=128, verbose=0), self.charset)
            m = evaluate(texts, preds)
            row[f"{name}_cer"], row[f"{name}_word_acc"] = m["cer"], m["word_accuracy"]
        self.rows.append(row)
        print("  " + json.dumps(row, ensure_ascii=False))
        (MODELS / "handwriting_history.json").write_text(json.dumps(self.rows, indent=2), encoding="utf-8")
        if self.budget and (time.time() - self.t0) / 60 > self.budget:
            print(f"Уақыт шегі ({self.budget} мин) — оқыту тоқтатылды.")
            self.model.stop_training = True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-minutes", type=float, default=40)
    ap.add_argument("--variant", choices=list(VARIANTS), default="small",
                    help="small — жеңіл режим (әдепкі), lab — 7-зертханадағы толық өлшем")
    ap.add_argument("--kaggle-limit", type=int, default=None)
    ap.add_argument("--synthetic-limit", type=int, default=None)
    ap.add_argument("--no-kaggle", action="store_true", help="тек синтетика (Kaggle жүктелмеген кезде тексеру үшін)")
    a = ap.parse_args()

    MODELS.mkdir(parents=True, exist_ok=True)
    charset = load_charset()
    tf.keras.utils.set_random_seed(42)

    print("Деректерді жүктеу және preprocessing...")
    parts_tr, parts_va, counts = [], [], {}
    for src in (["synthetic"] if a.no_kaggle else ["kaggle", "synthetic"]):
        lim = a.kaggle_limit if src == "kaggle" else a.synthetic_limit
        Xtr, ttr, _ = load_arrays(src, "train", lim)
        Xva, tva, _ = load_arrays(src, "validation")
        counts[src] = {"train": len(Xtr), "validation": len(Xva)}
        print(f"  {src}: train={len(Xtr)} validation={len(Xva)}")
        if len(Xtr):
            parts_tr.append((Xtr, ttr))
        if len(Xva):
            parts_va.append((src, Xva, tva))
    if not parts_tr:
        raise SystemExit("[ҚАТЕ] Оқыту деректері жоқ. Алдымен Kaggle subset және синтетика жасаңыз.")

    Xtr = np.concatenate([p[0] for p in parts_tr])
    ttr = sum((p[1] for p in parts_tr), [])
    Xva = np.concatenate([p[1] for p in parts_va])
    tva = sum((p[2] for p in parts_va), [])
    perm = np.random.default_rng(0).permutation(len(Xtr))
    Xtr, ttr = Xtr[perm], [ttr[i] for i in perm]

    model = build_crnn(len(charset) + 1, a.variant)
    model.compile(optimizer=keras.optimizers.Adam(a.lr), loss=ctc_loss)
    model.summary(print_fn=lambda s: None)

    def ds(X, texts, shuffle):
        d = tf.data.Dataset.from_tensor_slices((X, encode_labels(texts, charset)))
        if shuffle:
            d = d.shuffle(4096, reshuffle_each_iteration=True)
        return d.batch(a.batch).map(lambda x, y: (tf.cast(x, tf.float32)[..., None] / 255.0, y),
                                    num_parallel_calls=tf.data.AUTOTUNE).prefetch(2)

    eval_sets = {src: (X[:500], t[:500]) for src, X, t in parts_va}
    best_path = MODELS / "handwriting_crnn.keras"
    cbs = [EvalCallback(eval_sets, charset, a.max_minutes),
           keras.callbacks.ModelCheckpoint(str(best_path), monitor="val_loss", save_best_only=True),
           keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
           keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=5e-5)]
    t0 = time.time()
    model.fit(ds(Xtr, ttr, True), validation_data=ds(Xva, tva, False), epochs=a.epochs, callbacks=cbs, verbose=2)
    minutes = (time.time() - t0) / 60
    model.save(best_path)

    v = VARIANTS[a.variant]
    info = {"trained_at": datetime.now().isoformat(timespec="seconds"),
            "variant": a.variant, "cpu_threads": 2,
            "architecture": (f"CRNN ({a.variant}): 3×Conv2D({'/'.join(map(str, v['conv']))})+BN+ReLU+MaxPool, "
                             f"Dropout 0.3, Dense {v['dense']}, 2×BiLSTM({v['lstm']}), Dense softmax, CTC"),
            "input": "256×64×1 (64×256 сурет 90° бұрылған), [0,1]", "timesteps": 64,
            "charset": charset, "num_classes": len(charset) + 1,
            "params": int(model.count_params()),
            "optimizer": "Adam", "learning_rate": a.lr, "batch_size": a.batch,
            "epochs_requested": a.epochs, "epochs_run": len(cbs[0].rows), "train_minutes": round(minutes, 1),
            "lab7_original": {"optimizer": "Adam", "learning_rate": 0.0002, "batch_size": 8, "epochs": 300},
            "data": counts, "device": "CPU" if not tf.config.list_physical_devices("GPU") else "GPU"}
    (MODELS / "handwriting_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Сақталды: {best_path}  ({minutes:.1f} мин)")

    from ..evaluation.eval_handwriting import run as run_eval
    run_eval()


if __name__ == "__main__":
    main()
