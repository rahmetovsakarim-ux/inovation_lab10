"""Модель ақпараты және оқытуды фонда іске қосу."""
from __future__ import annotations

import json
import subprocess
import sys
import threading
from datetime import datetime

from fastapi import HTTPException

from ...ml.config import MODELS, PROJECT

_job = {"proc": None, "model": None, "started": None, "log": MODELS / "train_job.log"}
_lock = threading.Lock()


def _json(name: str):
    p = MODELS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def info() -> dict:
    out = {}
    for key, fname in (("handwriting", "handwriting_crnn.keras"), ("orkhon", "orkhon_cnn.keras")):
        trained = (MODELS / fname).is_file()
        out[key] = {"status": "trained" if trained else "Not trained yet",
                    "info": _json(f"{key}_info.json") if trained else None,
                    "history": _json(f"{key}_history.json") if trained else None,
                    "evaluation": _json(f"{key}_eval.json") if trained else None}
    out["training_job"] = job_status()
    return out


def job_status() -> dict:
    p = _job["proc"]
    running = p is not None and p.poll() is None
    tail = ""
    if _job["log"].is_file():
        tail = "".join(_job["log"].read_text(encoding="utf-8", errors="replace").splitlines(True)[-15:])
    return {"running": running, "model": _job["model"], "started": _job["started"],
            "exit_code": None if p is None or running else p.returncode, "log_tail": tail}


def start(model: str, epochs: int) -> dict:
    with _lock:
        if _job["proc"] is not None and _job["proc"].poll() is None:
            raise HTTPException(409, "Оқыту қазір жүріп жатыр.")
        module = "backend.ml.training.train_handwriting" if model == "handwriting" else "backend.ml.training.train_orkhon"
        MODELS.mkdir(parents=True, exist_ok=True)
        log = _job["log"].open("w", encoding="utf-8")
        _job["proc"] = subprocess.Popen([sys.executable, "-u", "-m", module, "--epochs", str(epochs)],
                                        cwd=str(PROJECT), stdout=log, stderr=subprocess.STDOUT)
        _job.update(model=model, started=datetime.now().isoformat(timespec="seconds"))
    return job_status()
