"""QADAM AI — FastAPI қосымшасы.

    venv\\Scripts\\python -m uvicorn backend.app.main:app --port 8000
"""
from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from ..ml.tf_setup import configure  # noqa: E402

configure()   # тану кезінде де TensorFlow 2 thread-тен аспайды

from fastapi import FastAPI, Request  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402

from .api.routes import router  # noqa: E402
from .core.config import CORS_ORIGINS  # noqa: E402

app = FastAPI(title="QADAM AI", version="1.0.0",
              description="Handwriting (CRNN+CTC) және Orkhon AI (эксперименттік) тану API")
app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS, allow_methods=["*"], allow_headers=["*"])
app.include_router(router)


@app.exception_handler(Exception)
async def unhandled(_: Request, exc: Exception):
    return JSONResponse(status_code=500, content={"detail": f"Сервер қатесі: {type(exc).__name__}: {exc}"})
