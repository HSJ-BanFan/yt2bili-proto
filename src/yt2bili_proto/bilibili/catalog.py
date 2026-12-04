"""Atomic, expiring platform catalog storage without credentials."""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path

from .validators import contains_sensitive_data


def atomic_save_json(path: str | Path, data: dict) -> None:
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as stream:
            temporary = stream.name
            json.dump(data, stream, ensure_ascii=True, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)


class BiliCatalogCache:
    def __init__(self, path: str | Path | None = None, *, ttl_sec: float = 86400, clock=time.time):
        self.path = Path(path or "~/.cache/yt2bili/bili_catalog.json").expanduser()
        self.ttl_sec = ttl_sec
        self.clock = clock

    def _read(self) -> dict:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def is_fresh(self) -> bool:
        saved = self._read().get("saved_at")
        return isinstance(saved, (int, float)) and 0 <= self.clock() - saved < self.ttl_sec

    def load(self, *, allow_stale: bool = False) -> dict | None:
        data = self._read()
        saved = data.get("saved_at")
        fresh = isinstance(saved, (int, float)) and 0 <= self.clock() - saved < self.ttl_sec
        if not fresh and not allow_stale:
            return None
        catalog = data.get("catalog")
        return catalog if isinstance(catalog, dict) else None

    def save(self, catalog: dict | None = None, **fields) -> None:
        data = dict(catalog or {})
        data.update(fields)
        if contains_sensitive_data(json.dumps(data, ensure_ascii=True)):
            raise ValueError("Catalog must not contain credentials or local file paths.")
        atomic_save_json(self.path, {"schema_version": 1, "saved_at": self.clock(), "catalog": data})
