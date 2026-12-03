"""Acompanhamento de jobs (um job = um lote de páginas enviado ao pipeline).

- MemoryJobStore: modo sequencial, tudo no mesmo processo.
- RedisJobStore: modo paralelo, cada worker atualiza os contadores de forma atômica.

O status segue o que o site já espera: 'pending' | 'processing' | 'done' | 'error'.
"""

from __future__ import annotations

import threading
import time
from typing import Protocol

STAGE_DETECTED = "detected"
STAGE_TRANSCRIBED = "transcribed"
STAGE_FAILED = "failed"


def _status(total: int, transcribed: int, failed: int, detected: int) -> str:
    if total and transcribed + failed >= total:
        return "error" if failed == total else "done"
    if detected or transcribed or failed:
        return "processing"
    return "pending"


class JobStore(Protocol):
    def create(self, job_id: str, page_ids: list[str]) -> None: ...
    def mark(self, job_id: str, page_id: str, stage: str, message: str | None = None) -> None: ...
    def log(self, job_id: str, message: str) -> None: ...
    def get(self, job_id: str) -> dict | None: ...


class MemoryJobStore:
    def __init__(self) -> None:
        self._jobs: dict[str, dict] = {}
        self._lock = threading.Lock()

    def create(self, job_id: str, page_ids: list[str]) -> None:
        with self._lock:
            self._jobs[job_id] = {
                "job_id": job_id,
                "pages": list(page_ids),
                "total": len(page_ids),
                "detected": 0,
                "transcribed": 0,
                "failed": 0,
                "created_at": time.time(),
                "log": [],
            }

    def mark(self, job_id: str, page_id: str, stage: str, message: str | None = None) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            job[stage] += 1
        if message:
            self.log(job_id, message)

    def log(self, job_id: str, message: str) -> None:
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id]["log"].append(message)

    def get(self, job_id: str) -> dict | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            out = {**job, "log": list(job["log"])}
        out["status"] = _status(out["total"], out["transcribed"], out["failed"], out["detected"])
        return out


class RedisJobStore:
    TTL_SECONDS = 7 * 24 * 3600

    def __init__(self, client, prefix: str = "htr"):
        self.client = client
        self.prefix = prefix

    def _key(self, job_id: str, suffix: str = "") -> str:
        return f"{self.prefix}:job:{job_id}{suffix}"

    def create(self, job_id: str, page_ids: list[str]) -> None:
        pipe = self.client.pipeline()
        pipe.hset(
            self._key(job_id),
            mapping={"total": len(page_ids), "detected": 0, "transcribed": 0, "failed": 0, "created_at": time.time()},
        )
        if page_ids:
            pipe.rpush(self._key(job_id, ":pages"), *page_ids)
        for suffix in ("", ":pages"):
            pipe.expire(self._key(job_id, suffix), self.TTL_SECONDS)
        pipe.execute()

    def mark(self, job_id: str, page_id: str, stage: str, message: str | None = None) -> None:
        self.client.hincrby(self._key(job_id), stage, 1)
        if message:
            self.log(job_id, message)

    def log(self, job_id: str, message: str) -> None:
        key = self._key(job_id, ":log")
        self.client.rpush(key, message)
        self.client.expire(key, self.TTL_SECONDS)

    def get(self, job_id: str) -> dict | None:
        data = self.client.hgetall(self._key(job_id))
        if not data:
            return None
        counts = {k: int(data.get(k, 0)) for k in ("total", "detected", "transcribed", "failed")}
        return {
            "job_id": job_id,
            **counts,
            "created_at": float(data.get("created_at", 0)),
            "pages": self.client.lrange(self._key(job_id, ":pages"), 0, -1),
            "log": self.client.lrange(self._key(job_id, ":log"), 0, -1),
            "status": _status(counts["total"], counts["transcribed"], counts["failed"], counts["detected"]),
        }
