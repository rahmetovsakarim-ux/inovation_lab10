"""Backend баптаулары — environment variables арқылы (.env міндетті емес)."""
from __future__ import annotations

import os
from pathlib import Path

from ...ml.config import MODELS, ROOT

CORS_ORIGINS = [o.strip() for o in os.getenv("QADAM_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",") if o.strip()]
MAX_UPLOAD_MB = float(os.getenv("QADAM_MAX_UPLOAD_MB", "10"))
DB_PATH = Path(os.getenv("QADAM_DB_PATH", str(ROOT / "app" / "database" / "history.sqlite3")))
ALLOWED_TYPES = {"image/png", "image/jpeg", "image/jpg", "image/webp", "image/bmp", "image/tiff"}
TRAINED = MODELS
