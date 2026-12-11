"""TensorFlow-ды процессорға жеңіл режимде баптау (ноутбук қызып кетпеуі үшін).

TensorFlow импортталмай тұрып шақыру керек. Thread саны: QADAM_TF_THREADS (әдепкі 2).
"""
from __future__ import annotations

import os

_done = False


def configure() -> None:
    global _done
    if _done:
        return
    n = os.getenv("QADAM_TF_THREADS", "2")
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "TF_NUM_INTRAOP_THREADS"):
        os.environ.setdefault(var, n)
    os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    try:
        tf.config.threading.set_intra_op_parallelism_threads(int(n))
        tf.config.threading.set_inter_op_parallelism_threads(1)
    except RuntimeError:
        pass   # TF бұрын инициализацияланған — env арқылы шектелген
    try:
        import cv2
        cv2.setNumThreads(1)
    except Exception:
        pass
    _done = True
