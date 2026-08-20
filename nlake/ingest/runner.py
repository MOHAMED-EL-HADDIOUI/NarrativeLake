"""Ingestion orchestrator: sources → bronze landings (+ optional Kafka tap).

Mode semantics:
  offline — synthetic firehose only; fully deterministic, no network.
  online  — real sources first; any bronze table that ended up empty is
            backfilled from the synthetic firehose so the pipeline never
            stalls on a dead API.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

from nlake.config import Config
from nlake.ingest.base import IngestResult, KafkaEmitter, run_source
from nlake.ingest.sources import JobsApiSource, LabourSource, RssNewsSource
from nlake.ingest.synthetic import SyntheticSource
from nlake.lakehouse.bronze import BronzeLayer

log = logging.getLogger(__name__)


@dataclass
class IngestReport:
    mode: str
    results: list[IngestResult] = field(default_factory=list)
    landings: dict[str, int] = field(default_factory=dict)
    kafka_published: int = 0
    backfilled_tables: list[str] = field(default_factory=list)

    @property
    def total_rows(self) -> int:
        return sum(self.landings.values())


def build_sources(cfg: Config, offline: bool) -> list:
    """Assemble the enabled source objects for this run."""
    src_cfg = cfg.section("ingestion").get("sources", {})
    lookback = int(cfg.get("ingestion.lookback_days", 28))
    sources: list = []

    if offline:
        syn = src_cfg.get("synthetic", {})
        sources.append(SyntheticSource(
            seed=int(syn.get("seed", 42)),
            history_days=lookback * 3,        # long enough for trend windows
            postings_per_day=int(syn.get("postings_per_day", 120)),
            articles_per_day=int(syn.get("articles_per_day", 30)),
        ))
        return sources

    jc = src_cfg.get("jobs_api", {})
    if jc.get("enabled"):
        sources.append(JobsApiSource(
            endpoint=jc.get("endpoint", ""),
            app_id=jc.get("app_id", ""),
            app_key=jc.get("app_key", ""),
            max_pages=int(jc.get("max_pages", 3)),
        ))
    lc = src_cfg.get("labour_stats", {})
    if lc.get("enabled"):
        sources.append(LabourSource(
            endpoint=lc.get("endpoint", ""),
            timeout_s=int(lc.get("timeout_s", 20)),
        ))
    nc = src_cfg.get("news_rss", {})
    if nc.get("enabled"):
        sources.append(RssNewsSource(
            feeds=nc.get("feeds", []),
            max_items_per_feed=int(nc.get("max_items_per_feed", 25)),
        ))
    # Synthetic always available as the backfill pool (not run eagerly here)
    return sources


def _synthetic_for(cfg: Config) -> SyntheticSource:
    src_cfg = cfg.section("ingestion").get("sources", {}).get("synthetic", {})
    return SyntheticSource(
        seed=int(src_cfg.get("seed", 42)),
        history_days=int(cfg.get("ingestion.lookback_days", 28)) * 3,
        postings_per_day=int(src_cfg.get("postings_per_day", 120)),
        articles_per_day=int(src_cfg.get("articles_per_day", 30)),
    )


def run_ingestion(cfg: Config, bronze: BronzeLayer) -> IngestReport:
    mode = cfg.ingestion_mode
    offline = mode == "offline"
    report = IngestReport(mode=mode)

    kafka = KafkaEmitter(
        bootstrap=str(cfg.get("kafka.bootstrap", "localhost:9092")),
        topic=str(cfg.get("kafka.topic_raw", "nlake.raw")),
        enabled=bool(cfg.get("kafka.enabled", False)),
    )

    results: list[IngestResult] = []
    for source in build_sources(cfg, offline):
        result = run_source(source)
        results.append(result)
        log.info("source %-14s ok=%s rows=%d (%.2fs)%s",
                 source.name, result.ok, result.rows, result.duration_s,
                 f" err={result.error}" if result.error else "")
        for batch in result.batches:
            landing = bronze.land(batch.table, batch.df, batch.source, batch.batch_id)
            report.landings[batch.table] = \
                report.landings.get(batch.table, 0) + landing.rows
            report.kafka_published += kafka.publish(batch)

    if not offline:
        # backfill any bronze table the real sources failed to fill
        need = {"raw_postings", "raw_news", "raw_labour"} - set(
            t for t, n in report.landings.items() if n > 0
        )
        if need:
            log.info("backfilling %s from synthetic firehose", sorted(need))
            syn = _synthetic_for(cfg)
            for batch in syn.fetch():
                if batch.table in need:
                    landing = bronze.land(batch.table, batch.df,
                                          "synthetic(backfill)", batch.batch_id)
                    report.landings[batch.table] = \
                        report.landings.get(batch.table, 0) + landing.rows
                    report.backfilled_tables.append(batch.table)
                    report.kafka_published += kafka.publish(batch)

    kafka.close()
    report.results = results
    return report
