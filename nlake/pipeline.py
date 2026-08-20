"""Pipeline orchestration: the stage runner.

Runs the full NarrativeLake pipeline — or any subset of stages — in order:

    ingest → transform → model → transform(2nd pass) → trend → report → episode

State is recorded in data/manifest.json (which stages ran, when, key
outputs), so later runs and the dashboard can show pipeline provenance.
The Airflow DAG mirrors these exact stage names.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

from nlake.config import REPO_ROOT, Config, load_config

log = logging.getLogger(__name__)

STAGES = ["ingest", "transform", "model", "trend", "report", "episode"]


@dataclass
class StageOutcome:
    stage: str
    ok: bool
    duration_s: float
    detail: dict = field(default_factory=dict)
    error: str | None = None


@dataclass
class PipelineResult:
    outcomes: list[StageOutcome] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(o.ok for o in self.outcomes)

    def summary(self) -> str:
        lines = []
        for o in self.outcomes:
            status = "OK " if o.ok else "ERR"
            lines.append(f"  [{status}] {o.stage:10s} {o.duration_s:6.2f}s"
                         + (f"  {o.error}" if o.error else ""))
        return "\n".join(lines)


class Pipeline:
    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or load_config()
        self.manifest_path = self.cfg.ensure("storage.root") / "manifest.json"
        self._state = self._load_state()

    # ------------------------------------------------------------------
    def _load_state(self) -> dict:
        if self.manifest_path.exists():
            try:
                state = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError) as exc:
                log.warning("corrupt manifest %s (%s) — starting a fresh run log; "
                            "the damaged file was moved aside",
                            self.manifest_path, exc)
                self.manifest_path.replace(
                    self.manifest_path.with_suffix(".json.corrupt"))
                return {"runs": []}
            if not isinstance(state, dict) or not isinstance(state.get("runs"), list):
                log.warning("manifest %s has an unexpected shape — reinitializing",
                            self.manifest_path)
                return {"runs": []}
            return state
        return {"runs": []}

    def _save_state(self) -> None:
        self.manifest_path.write_text(
            json.dumps(self._state, indent=2, default=str), encoding="utf-8")

    # ------------------------------------------------------------------
    def _open_lakehouse(self):
        from nlake.lakehouse.storage import Lakehouse
        return Lakehouse(
            root=self.cfg.path("storage.silver"),
            warehouse_path=self.cfg.path("storage.warehouse"),
        )

    def _open_bronze(self):
        from nlake.lakehouse.storage import Lakehouse
        return Lakehouse(root=self.cfg.path("storage.bronze"))

    # ------------------------------------------------------------------
    # stages
    # ------------------------------------------------------------------
    def stage_ingest(self) -> dict:
        from nlake.ingest.runner import run_ingestion
        from nlake.lakehouse.storage import Lakehouse

        bronze_lh = Lakehouse(root=self.cfg.path("storage.bronze"),
                              warehouse_path=None)
        from nlake.lakehouse.bronze import BronzeLayer
        report = run_ingestion(self.cfg, BronzeLayer(bronze_lh))
        return {
            "mode": report.mode,
            "rows": report.landings,
            "kafka_published": report.kafka_published,
            "backfilled": report.backfilled_tables,
            "sources": [
                {"name": r.source, "ok": r.ok, "rows": r.rows,
                 "duration_s": round(r.duration_s, 2), "error": r.error}
                for r in report.results
            ],
        }

    def stage_transform(self) -> dict:
        from nlake.lakehouse.transforms import TransformRunner
        lh = self._open_lakehouse()
        bronze = self._open_bronze()
        runner = TransformRunner(lh, REPO_ROOT / "dbt" / "manifest.yaml",
                                 sources_lakehouse=bronze)
        result = runner.run()
        lh.close()
        bronze.close()
        return {
            "built": result.built,
            "deferred": result.deferred,
            "row_counts": result.row_counts,
            "snapshot_versions": result.snapshot_versions,
        }

    def stage_model(self) -> dict:
        from nlake.nlp.pipeline import NlpStage
        lh = self._open_lakehouse()
        stage = NlpStage(
            lakehouse=lh,
            vectors_root=self.cfg.path("storage.vectors"),
            n_topics=int(self.cfg.get("nlp.n_topics", 8)),
            embedding_dim=int(self.cfg.get("nlp.embedding_dim", 256)),
        )
        rep = stage.run()
        # re-run deferred gold models now that NLP tables exist
        from nlake.lakehouse.transforms import TransformRunner
        bronze = self._open_bronze()
        second = TransformRunner(lh, REPO_ROOT / "dbt" / "manifest.yaml",
                                 sources_lakehouse=bronze).run()
        lh.close()
        bronze.close()
        return {
            "postings_indexed": rep.postings_indexed,
            "news_indexed": rep.news_indexed,
            "skill_rows": rep.skill_rows,
            "topic_rows": rep.topic_rows,
            "n_topics": rep.n_topics,
            "topic_labels": rep.topic_labels,
            "deferred_now_built": second.built,
            "still_deferred": second.deferred,
        }

    def stage_trend(self) -> dict:
        from nlake.analytics.agenda import select_agenda, write_trends_artifacts
        from nlake.analytics.trends import detect_trends
        from nlake.lakehouse.gold import GoldLayer

        lh = self._open_lakehouse()
        gold = GoldLayer(lh).read_all()
        report = detect_trends(
            gold,
            min_weeks=int(self.cfg.get("trends.min_weeks", 6)),
            z_window=int(self.cfg.get("trends.zscore_window", 12)),
        )
        agenda = select_agenda(report, top_k=int(self.cfg.get("trends.top_k", 8)))
        out = self.cfg.ensure("storage.root") / "trends"
        paths = write_trends_artifacts(out, report, agenda)
        lh.close()
        return {
            "n_trends": len(report.records),
            "n_stories": len(agenda.stories),
            "top_stories": [s.headline for s in agenda.stories[:5]],
            "artifacts": {k: str(v) for k, v in paths.items()},
        }

    def stage_report(self) -> dict:
        from nlake.analytics.agenda import select_agenda
        from nlake.analytics.trends import detect_trends
        from nlake.lakehouse.gold import GoldLayer
        from nlake.nlp.embeddings import HashingEmbedder, VectorStore
        from nlake.rag.llm import build_llm
        from nlake.rag.report import write_report
        from nlake.rag.retriever import EvidenceRetriever

        lh = self._open_lakehouse()
        gold = GoldLayer(lh).read_all()
        trends = detect_trends(
            gold,
            min_weeks=int(self.cfg.get("trends.min_weeks", 6)),
            z_window=int(self.cfg.get("trends.zscore_window", 12)),
        )
        agenda = select_agenda(trends, top_k=int(self.cfg.get("trends.top_k", 8)))

        embedder = HashingEmbedder(dim=int(self.cfg.get("nlp.embedding_dim", 256)))
        postings_store = VectorStore(self.cfg.path("storage.vectors") / "postings",
                                     embedder=embedder)
        news_store = VectorStore(self.cfg.path("storage.vectors") / "news",
                                 embedder=embedder)
        retriever = EvidenceRetriever(
            lh, postings_store, news_store,
            top_k=int(self.cfg.get("rag.top_k", 6)),
            min_similarity=float(self.cfg.get("rag.min_similarity", 0.10)),
        )

        # evidence packs for the top stories
        recs = _records_for(trends, agenda, limit=8)
        packs = [retriever.gather(r) for r in recs]
        packs = [p for p in packs if p.has_grounding]

        period = _window_period(gold.get("demand_weekly"))
        llm = build_llm(
            provider=str(self.cfg.get("llm.provider", "local")),
            model=str(self.cfg.get("llm.model", "")),
            temperature=float(self.cfg.get("llm.temperature", 0.3)),
            max_tokens=int(self.cfg.get("llm.max_tokens", 4000)),
        )
        report = write_report(
            packs, agenda, llm, period,
            require_provenance=bool(self.cfg.get("rag.require_provenance", True)),
        )
        out = self.cfg.ensure("storage.root") / "report"
        out.mkdir(parents=True, exist_ok=True)
        (out / "report.md").write_text(report.markdown(), encoding="utf-8")
        (out / "report.json").write_text(
            json.dumps(report.to_dict(), indent=2, default=str), encoding="utf-8")
        lh.close()
        g = report.grounding
        return {
            "n_sections": len(report.sections),
            "claims": g.n_claims if g else 0,
            "verified": g.n_verified if g else 0,
            "coverage": round(g.coverage, 3) if g else 1.0,
            "llm": getattr(llm, "name", "local"),
            "period": period,
        }

    def stage_episode(self) -> dict:
        from nlake.analytics.agenda import select_agenda
        from nlake.analytics.trends import detect_trends
        from nlake.creative.episode import EpisodeProducer
        from nlake.lakehouse.gold import GoldLayer
        from nlake.nlp.embeddings import HashingEmbedder, VectorStore
        from nlake.rag.llm import build_llm
        from nlake.rag.report import write_report
        from nlake.rag.retriever import EvidenceRetriever

        lh = self._open_lakehouse()
        gold = GoldLayer(lh).read_all()
        trends = detect_trends(
            gold,
            min_weeks=int(self.cfg.get("trends.min_weeks", 6)),
            z_window=int(self.cfg.get("trends.zscore_window", 12)),
        )
        agenda = select_agenda(trends, top_k=int(self.cfg.get("trends.top_k", 8)))
        embedder = HashingEmbedder(dim=int(self.cfg.get("nlp.embedding_dim", 256)))
        postings_store = VectorStore(self.cfg.path("storage.vectors") / "postings",
                                     embedder=embedder)
        news_store = VectorStore(self.cfg.path("storage.vectors") / "news",
                                 embedder=embedder)
        retriever = EvidenceRetriever(lh, postings_store, news_store,
                                      top_k=6)
        recs = _records_for(trends, agenda, limit=8)
        packs = [p for p in (retriever.gather(r) for r in recs) if p.has_grounding]
        period = _window_period(gold.get("demand_weekly"))
        llm = build_llm(provider=str(self.cfg.get("llm.provider", "local")))
        report = write_report(packs, agenda, llm, period, require_provenance=True)

        producer = EpisodeProducer(
            episodes_root=self.cfg.path("storage.episodes"),
            width=int(self.cfg.get("video.width", 1280)),
            height=int(self.cfg.get("video.height", 720)),
            fps=int(self.cfg.get("video.fps", 24)),
            seconds_per_scene=float(self.cfg.get("video.seconds_per_scene", 6)),
            tts_provider=str(self.cfg.get("tts.provider", "local")),
            sample_rate=int(self.cfg.get("tts.sample_rate", 22050)),
            wpm=int(self.cfg.get("tts.words_per_minute", 150)),
        )
        result = producer.produce(report, gold)
        lh.close()
        return result.to_dict()

    # ------------------------------------------------------------------
    def run(self, stages: list[str] | None = None) -> PipelineResult:
        stages = stages or list(STAGES)
        result = PipelineResult()
        runners = {
            "ingest": self.stage_ingest,
            "transform": self.stage_transform,
            "model": self.stage_model,
            "trend": self.stage_trend,
            "report": self.stage_report,
            "episode": self.stage_episode,
        }
        for stage in stages:
            if stage == "all":
                return self.run(list(STAGES))
            fn = runners.get(stage)
            if fn is None:
                raise ValueError(f"unknown stage {stage!r}")
            t0 = time.time()
            log.info("=== stage: %s ===", stage)
            try:
                detail = fn()
                outcome = StageOutcome(stage=stage, ok=True,
                                       duration_s=time.time() - t0, detail=detail)
            except Exception as exc:
                log.exception("stage %s failed", stage)
                outcome = StageOutcome(stage=stage, ok=False,
                                       duration_s=time.time() - t0, error=str(exc))
            result.outcomes.append(outcome)
            if not outcome.ok:
                break
        self._state["runs"].append({
            "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "stages": [
                {"stage": o.stage, "ok": o.ok,
                 "duration_s": round(o.duration_s, 2),
                 "detail": o.detail, "error": o.error}
                for o in result.outcomes
            ],
        })
        self._state["runs"] = self._state["runs"][-20:]
        self._save_state()
        return result


def _window_period(demand_weekly) -> str:
    import pandas as pd
    if demand_weekly is None or demand_weekly.empty:
        return "unknown"
    weeks = pd.to_datetime(demand_weekly["week"])
    return f"{weeks.min().date()} → {weeks.max().date()}"


def _records_for(trends_report, agenda, limit: int = 8) -> list:
    """Match agenda stories back to their full TrendRecord objects.

    Story objects carry only headline fields; the evidence retriever needs
    the complete metric set, which lives on the original TrendRecords.
    """
    by_key = {(r.kind, r.name): r for r in trends_report.records}
    return [by_key[(s.kind, s.name)] for s in agenda.stories
            if (s.kind, s.name) in by_key][:limit]
