"""Bronze layer: raw, immutable landings from every ingestion source.

Bronze keeps data exactly as ingested, plus landing metadata (source,
batch_id, landed_at). Nothing is cleaned here — that is silver's job.
Append-only; the lakehouse transaction log gives us replay from any point.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pyarrow as pa

from nlake.lakehouse.storage import Lakehouse

RAW_POSTINGS = pa.schema(
    [
        pa.field("posting_id", pa.string()),
        pa.field("source", pa.string()),
        pa.field("landed_at", pa.string()),
        pa.field("batch_id", pa.string()),
        pa.field("title", pa.string()),
        pa.field("company", pa.string()),
        pa.field("location", pa.string()),
        pa.field("category", pa.string()),
        pa.field("description", pa.string()),
        pa.field("salary_min", pa.float64()),
        pa.field("salary_max", pa.float64()),
        pa.field("salary_currency", pa.string()),
        pa.field("contract_type", pa.string()),
        pa.field("posted_at", pa.string()),
        pa.field("url", pa.string()),
        pa.field("tags", pa.list_(pa.string())),
    ]
)

RAW_NEWS = pa.schema(
    [
        pa.field("article_id", pa.string()),
        pa.field("source", pa.string()),
        pa.field("landed_at", pa.string()),
        pa.field("batch_id", pa.string()),
        pa.field("title", pa.string()),
        pa.field("body", pa.string()),
        pa.field("published_at", pa.string()),
        pa.field("url", pa.string()),
        pa.field("feed", pa.string()),
    ]
)

RAW_LABOUR = pa.schema(
    [
        pa.field("series_id", pa.string()),
        pa.field("source", pa.string()),
        pa.field("landed_at", pa.string()),
        pa.field("batch_id", pa.string()),
        pa.field("period", pa.string()),
        pa.field("measure", pa.string()),
        pa.field("value", pa.float64()),
        pa.field("unit", pa.string()),
    ]
)

SCHEMAS = {
    "raw_postings": RAW_POSTINGS,
    "raw_news": RAW_NEWS,
    "raw_labour": RAW_LABOUR,
}


@dataclass
class LandingResult:
    table: str
    rows: int
    snapshot_version: int
    batch_id: str


class BronzeLayer:
    """Landing pad: one method per raw table, all append-only."""

    def __init__(self, lakehouse: Lakehouse):
        self.lh = lakehouse

    def land(self, table_name: str, df: pd.DataFrame, source: str, batch_id: str) -> LandingResult:
        schema = SCHEMAS[table_name]
        table = self.lh.table(table_name, schema=schema)
        if df.empty:
            return LandingResult(table_name, 0, table.current.version if table.current else 0, batch_id)
        stamped = df.copy()
        for col in schema.names:
            if col not in stamped.columns:
                stamped[col] = None
        stamped = stamped[schema.names]
        stamped["source"] = source
        stamped["landed_at"] = datetime.now(timezone.utc).isoformat()
        stamped["batch_id"] = batch_id
        snap = table.append(stamped, message=f"landing from {source}")
        return LandingResult(table_name, len(stamped), snap.version, batch_id)

    def table(self, name: str):
        return self.lh.table(name, schema=SCHEMAS.get(name))


def open_bronze(root: Path, warehouse: Path | None = None) -> tuple[Lakehouse, BronzeLayer]:
    lh = Lakehouse(root, warehouse_path=warehouse)
    return lh, BronzeLayer(lh)
