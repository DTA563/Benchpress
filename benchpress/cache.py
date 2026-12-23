"""Content-addressed local SQLite response cache."""

from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
import time
from pathlib import Path

from pydantic import BaseModel, Field

from benchpress.schema import ProviderRequest, ProviderResponse


class CacheStats(BaseModel):
    """Summary statistics describing a local Benchpress SQLite cache database."""

    db_path: Path
    exists: bool
    entry_count: int = 0
    size_bytes: int = 0
    models: dict[str, int] = Field(default_factory=dict)


def _sqlite_size_bytes(db_path: Path) -> int:
    total = 0
    for suffix in ("", "-wal", "-shm"):
        candidate = Path(f"{db_path}{suffix}")
        if candidate.is_file():
            total += candidate.stat().st_size
    return total


def get_cache_stats(db_path: Path) -> CacheStats:
    """Inspect a cache database without creating an empty file when missing."""
    path = Path(db_path)
    if not path.is_file():
        return CacheStats(db_path=path, exists=False)
    with SQLiteCache(path) as cache:
        return cache.stats()


def clear_cache(db_path: Path) -> int:
    """Remove all cached entries without creating an empty database when missing."""
    path = Path(db_path)
    if not path.is_file():
        return 0
    with SQLiteCache(path) as cache:
        return cache.clear()


def compute_cache_key(request: ProviderRequest) -> str:
    """Compute a deterministic SHA-256 cache key for a normalized provider request."""
    canonical_payload = json.dumps(
        {
            "provider": request.provider,
            "base_url": request.base_url or "",
            "model": request.model,
            "temperature": float(request.temperature),
            "system_prompt": request.system_prompt,
            "input": request.user_input,
            "tools": request.tools or [],
            "max_tokens": request.max_tokens,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical_payload.encode("utf-8")).hexdigest()


class SQLiteCache:
    """Local SQLite cache storing serialized ProviderResponse objects in WAL mode."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS responses (
                cache_key TEXT PRIMARY KEY,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                response_json TEXT NOT NULL,
                created_at REAL NOT NULL
            )
            """
        )
        self._conn.commit()
        self._lock = asyncio.Lock()

    def get(self, cache_key: str) -> ProviderResponse | None:
        """Return a cached ProviderResponse with cached=True, or None on miss."""
        row = self._conn.execute(
            "SELECT response_json FROM responses WHERE cache_key = ?",
            (cache_key,),
        ).fetchone()
        if row is None:
            return None
        response = ProviderResponse.model_validate_json(row[0])
        return response.model_copy(update={"cached": True})

    def set(
        self,
        cache_key: str,
        response: ProviderResponse,
        *,
        provider: str = "",
        model: str = "",
    ) -> None:
        """Persist a ProviderResponse under cache_key (stored with cached=False)."""
        stored = response.model_copy(update={"cached": False})
        self._conn.execute(
            """
            INSERT OR REPLACE INTO responses (cache_key, provider, model, response_json, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (cache_key, provider, model, stored.model_dump_json(), time.time()),
        )
        self._conn.commit()

    async def aget(self, cache_key: str) -> ProviderResponse | None:
        """Async-safe cache lookup guarded by an asyncio lock."""
        async with self._lock:
            return self.get(cache_key)

    async def aset(
        self,
        cache_key: str,
        response: ProviderResponse,
        *,
        provider: str = "",
        model: str = "",
    ) -> None:
        """Async-safe cache write guarded by an asyncio lock."""
        async with self._lock:
            self.set(cache_key, response, provider=provider, model=model)

    def stats(self) -> CacheStats:
        """Return entry count, disk usage, and per-model breakdown for this cache."""
        total_row = self._conn.execute("SELECT COUNT(*) FROM responses").fetchone()
        entry_count = int(total_row[0]) if total_row is not None else 0
        model_rows = self._conn.execute(
            "SELECT provider, model, COUNT(*) FROM responses GROUP BY provider, model "
            "ORDER BY provider, model"
        ).fetchall()
        models = {f"{provider}/{model}": int(count) for provider, model, count in model_rows}
        return CacheStats(
            db_path=self.db_path,
            exists=True,
            entry_count=entry_count,
            size_bytes=_sqlite_size_bytes(self.db_path),
            models=models,
        )

    def clear(self) -> int:
        """Delete all cached responses, compact the file, and return rows removed."""
        cursor = self._conn.execute("DELETE FROM responses")
        removed = max(0, int(cursor.rowcount or 0))
        self._conn.commit()
        self._conn.execute("VACUUM")
        return removed

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()

    def __enter__(self) -> SQLiteCache:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
