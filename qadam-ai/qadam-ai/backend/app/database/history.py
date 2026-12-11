"""Recognition History — SQLite (стандартты кітапхана)."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime

from ..core.config import DB_PATH


def _conn():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(DB_PATH)
    c.execute("""CREATE TABLE IF NOT EXISTS history (
        id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, mode TEXT, filename TEXT,
        result TEXT, confidence REAL, truth TEXT, extra TEXT, thumb TEXT)""")
    return c


def add(mode: str, filename: str, result: str, confidence: float | None, truth: str | None = None,
        extra: dict | None = None, thumb: str | None = None) -> int:
    with _conn() as c:
        cur = c.execute("INSERT INTO history(created_at,mode,filename,result,confidence,truth,extra,thumb) VALUES (?,?,?,?,?,?,?,?)",
                        (datetime.now().isoformat(timespec="seconds"), mode, filename, result, confidence, truth,
                         json.dumps(extra or {}, ensure_ascii=False), thumb))
        return int(cur.lastrowid)


def list_items(mode: str | None = None, limit: int = 50) -> list[dict]:
    with _conn() as c:
        c.row_factory = sqlite3.Row
        q = "SELECT * FROM history" + (" WHERE mode=?" if mode else "") + " ORDER BY id DESC LIMIT ?"
        rows = c.execute(q, ((mode, limit) if mode else (limit,))).fetchall()
    return [{**dict(r), "extra": json.loads(r["extra"] or "{}")} for r in rows]


def clear(mode: str | None = None) -> int:
    with _conn() as c:
        cur = c.execute("DELETE FROM history" + (" WHERE mode=?" if mode else ""), ((mode,) if mode else ()))
        return cur.rowcount
