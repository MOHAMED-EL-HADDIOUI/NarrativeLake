"""Ingestion primitives: the Source protocol, batch identity, and the
optional Kafka emitter for streaming mode.

Every source yields *batches* of raw records; the orchestrator lands them
into bronze. In streaming mode (kafka.enabled), batches are additionally
published to a raw topic so downstream consumers can process them live.
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Protocol

import pandas as pd

log = logging.getLogger(__name__)


def record_id(kind: str, *parts: Any) -> str:
    """Stable id derived from content — used for dedup downstream."""
    h = hashlib.sha256()
    h.update(kind.encode())
    for p in parts:
        h.update(b"\x00")
        h.update(str(p).encode("utf-8", "replace"))
    return h.hexdigest()[:20]


@dataclass
class IngestBatch:
    """One batch of raw records from one source."""
    table: str                      # bronze table name
    source: str                     # human-readable source label
    df: pd.DataFrame
    batch_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class IngestResult:
    source: str
    ok: bool
    batches: list[IngestBatch] = field(default_factory=list)
    rows: int = 0
    error: str | None = None
    duration_s: float = 0.0


class Source(Protocol):
    """A data source: yields raw batches ready for bronze landing."""
    name: str

    def fetch(self) -> list[IngestBatch]: ...


def run_source(source: Source) -> IngestResult:
    """Execute a source with timing + error capture (never raises)."""
    t0 = time.time()
    try:
        batches = source.fetch()
        rows = sum(len(b.df) for b in batches)
        return IngestResult(source.name, ok=True, batches=batches,
                            rows=rows, duration_s=time.time() - t0)
    except Exception as exc:
        log.warning("source %s failed: %s", source.name, exc)
        return IngestResult(source.name, ok=False, error=str(exc),
                            duration_s=time.time() - t0)


class KafkaEmitter:
    """Optional streaming tap: publish landed batches to Kafka/Redpanda.

    No-ops cleanly when kafka is disabled or kafka-python is not installed,
    so the rest of the pipeline never cares.
    """

    def __init__(self, bootstrap: str, topic: str, enabled: bool = False):
        self.bootstrap = bootstrap
        self.topic = topic
        self.enabled = enabled
        self._producer = None
        if enabled:
            try:
                from kafka import KafkaProducer  # optional dependency
                self._producer = KafkaProducer(
                    bootstrap_servers=bootstrap,
                    value_serializer=lambda v: json.dumps(v, default=str).encode(),
                    acks="all",
                )
            except Exception as exc:
                log.warning("Kafka unavailable (%s); streaming tap disabled", exc)
                self.enabled = False

    def publish(self, batch: IngestBatch) -> int:
        if not self._producer:
            return 0
        n = 0
        for rec in batch.df.to_dict(orient="records"):
            self._producer.send(self.topic, {
                "table": batch.table,
                "source": batch.source,
                "batch_id": batch.batch_id,
                "record": rec,
            })
            n += 1
        self._producer.flush()
        return n

    def close(self) -> None:
        if self._producer:
            self._producer.close(timeout=5)
