"""QADAM AI REST API."""
from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, File, Form, Query, UploadFile
from fastapi.concurrency import run_in_threadpool

from ...ml.orkhon.alphabet import orkhon_letters
from ..database import history
from ..schemas.api import HandwritingResult, OrkhonResult, TrainRequest
from ..services import dataset_service, handwriting_service, model_service, orkhon_service
from ..services.images import read_upload, thumbnail, to_data_url

router = APIRouter(prefix="/api")


@router.get("/health")
def health():
    return {"status": "ok", "handwriting_model": handwriting_service.model_available(),
            "orkhon_model": orkhon_service.model_available()}


@router.post("/handwriting/recognize", response_model=HandwritingResult)
async def handwriting_recognize(file: UploadFile = File(...), truth: str | None = Form(None)):
    img, _ = await read_upload(file)
    text, conf, canvas, comparison = await run_in_threadpool(handwriting_service.recognize, img, truth)
    hid = history.add("handwriting", file.filename or "upload", text, conf, comparison["truth"] if comparison else None,
                      {"comparison": comparison}, thumbnail(img))
    return {"id": hid, "text": text, "confidence": conf, "processed_image": to_data_url(canvas),
            "comparison": comparison, "untrained_letters_warning": handwriting_service.special_letters_warning(),
            "model_version": "handwriting_crnn.keras"}


@router.post("/orkhon/recognize", response_model=OrkhonResult)
async def orkhon_recognize(file: UploadFile = File(...),
                           direction: Literal["rtl", "ltr", "ttb"] = Form("rtl"),
                           polarity: Literal["auto", "dark", "light"] = Form("auto"),
                           min_confidence: float = Form(0.5, ge=0, le=1)):
    img, _ = await read_upload(file)
    res = await run_in_threadpool(orkhon_service.recognize, img, direction, polarity, min_confidence)
    hid = history.add("orkhon", file.filename or "upload", res["unicode"], res["mean_confidence"], None,
                      {"transliteration": res["transliteration"], "num_detected": res["num_detected"],
                       "num_unknown": res["num_unknown"]}, thumbnail(img))
    return {"id": hid, **res}


@router.get("/orkhon/alphabet")
def orkhon_alphabet():
    return {"letters": orkhon_letters(), "direction": "right-to-left",
            "source": "Unicode Old Turkic U+10C00–U+10C4F; транслитерация Unicode атауларынан (анықтамалық)"}


@router.get("/dataset/stats")
def dataset_stats():
    return dataset_service.stats()


@router.get("/dataset/samples")
def dataset_samples(source: Literal["kaggle", "synthetic", "demo", "orkhon", "orkhon_real"] = "kaggle",
                    n: int = Query(12, ge=1, le=60), cls: str | None = None):
    return {"source": source, "items": dataset_service.samples(source, n, cls)}


@router.get("/model/info")
def model_info():
    return model_service.info()


@router.get("/history")
def get_history(mode: Literal["handwriting", "orkhon"] | None = None, limit: int = Query(50, ge=1, le=500)):
    return {"items": history.list_items(mode, limit)}


@router.delete("/history")
def delete_history(mode: Literal["handwriting", "orkhon"] | None = None):
    return {"deleted": history.clear(mode)}


@router.post("/model/train")
def model_train(req: TrainRequest):
    return model_service.start(req.model, req.epochs)


@router.get("/model/train/status")
def model_train_status():
    return model_service.job_status()
