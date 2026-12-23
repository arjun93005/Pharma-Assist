"""A small on-disk cache for answers from public web APIs and, in benchmarks, from models.

Repeated runs then use the same data, which makes benchmark scores comparable, and nothing is
paid for or asked twice.
"""

import hashlib
import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any

KEEP_S = 30 * 86_400


class DiskCache:
    def __init__(self, path: Path) -> None:
        self._path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn, conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS entries (key TEXT PRIMARY KEY, saved REAL, body TEXT)"
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._path, timeout=10)

    @staticmethod
    def key(*parts: Any) -> str:
        return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()

    def get(self, key: str) -> str | None:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT saved, body FROM entries WHERE key = ?", (key,)).fetchone()
        return row[1] if row and time.time() - row[0] < KEEP_S else None

    def set(self, key: str, body: str) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute(
                "INSERT OR REPLACE INTO entries VALUES (?, ?, ?)", (key, time.time(), body)
            )
