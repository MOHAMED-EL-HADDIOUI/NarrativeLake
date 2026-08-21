"""Evidence retrieval: pull and package the data that grounds each story.

Two evidence channels, both traceable:

  1. Aggregate evidence — exact numbers from the gold marts (weekly series
     for the story's entity: level, growth, latest week). These become the
     figures quoted in the report.
  2. Exemplar evidence — representative raw postings/news retrieved from the
     vector store that *show* the trend in the wild. These become quotes and
     "what we saw in the data" colour.

An EvidencePack per story is the only input the writer is allowed to use.
If a pack comes back empty, the story is dropped — never invented.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import pandas as pd

from nlake.analytics.trends import TrendRecord
from nlake.lakehouse.storage import Lakehouse
from nlake.nlp.embeddings import VectorStore

log = logging.getLogger(__name__)


@dataclass
class Evidence:
    evidence_id: str
    channel: str            # aggregate | posting | news | series_row
    source: str             # table or doc_id
    snippet: str            # human-readable evidence text
    metrics: dict = field(default_factory=dict)

    def cite(self) -> str:
        return f"[{self.evidence_id}]"


@dataclass
class EvidencePack:
    story_name: str
    story_kind: str
    trend: dict
    evidences: list[Evidence] = field(default_factory=list)

    def by_channel(self, channel: str) -> list[Evidence]:
        return [e for e in self.evidences if e.channel == channel]

    @property
    def exemplar_similarity(self) -> float:
        """Best exemplar similarity across posting/news channels, or 0.0."""
        scores = [e.metrics.get("similarity", 0.0)
                  for e in self.evidences
                  if isinstance(e.metrics.get("similarity", 0.0), (int, float))]
        return max(scores) if scores else 0.0

    @property
    def has_grounding(self) -> bool:
        return any(e.channel == "aggregate" or e.channel == "series_row"
                   for e in self.evidences)


class EvidenceRetriever:
    def __init__(self, lakehouse: Lakehouse, postings_store: VectorStore,
                 news_store: VectorStore | None = None,
                 top_k: int = 6, min_similarity: float = 0.10,
                 id_prefix: str = "E"):
        self.lh = lakehouse
        self.postings = postings_store
        self.news = news_store
        self.top_k = top_k
        self.min_similarity = min_similarity
        self.id_prefix = id_prefix
        # evidence handles must be unique across the whole report: a claim
        # citing [E3] must resolve to exactly one piece of evidence, not to
        # whichever pack happens to own that number.
        self._id_counter = 0

    def _next_id(self) -> str:
        self._id_counter += 1
        return f"{self.id_prefix}{self._id_counter}"

    # ------------------------------------------------------------------
    def _series_evidence(self, kind: str, name: str, rec: TrendRecord) -> list[Evidence]:
        ev: list[Evidence] = []
        table_map = {
            "skill": ("skill_demand_weekly", "skill", "n_postings"),
            "role": ("role_demand_weekly", "role_family", "n_postings"),
            "topic": ("topic_heat_weekly", "topic_label", "heat"),
        }
        if kind in table_map:
            table, name_col, val_col = table_map[kind]
            df = self.lh.table(table).read()
            if not df.empty:
                rows = df[df[name_col] == name].sort_values("week")
                if not rows.empty:
                    last = rows.iloc[-1]
                    ev.append(Evidence(
                        evidence_id=self._next_id(),
                        channel="series_row",
                        source=table,
                        snippet=(
                            f"{table}: '{name}' latest week {str(last['week'])[:10]} "
                            f"= {last[val_col]} postings (window mean {rec.level})."),
                        metrics={"week": str(last["week"])[:10],
                                 "value": float(last[val_col])},
                    ))
        # headline/news trends: cite the source mart row directly
        elif kind in ("headline", "news"):
            table = "demand_weekly" if kind == "headline" else "news_ai_weekly"
            df = self.lh.table(table).read()
            if not df.empty:
                last = df.sort_values("week").iloc[-1]
                ev.append(Evidence(
                    evidence_id=self._next_id(),
                    channel="series_row",
                    source=table,
                    snippet=f"{table}: latest week {str(last['week'])[:10]}: "
                            + ", ".join(f"{c}={last[c]}" for c in df.columns
                                        if c != "week"),
                    metrics={c: float(last[c]) for c in df.columns
                             if c != "week" and pd.api.types.is_numeric_dtype(df[c])},
                ))
        return ev

    def _aggregate_evidence(self, rec: TrendRecord) -> Evidence:
        return Evidence(
            evidence_id=self._next_id(),
            channel="aggregate",
            source="gold.marts",
            snippet=(
                f"Aggregates over the analysis window: mean {rec.level} per week, "
                f"first-half mean {rec.first_half_mean}, second-half mean "
                f"{rec.second_half_mean}, growth {rec.growth_pct:+.1f}%, "
                f"Kendall τ {rec.tau:+.2f}, latest-week robust z {rec.last_z:+.1f}."),
            metrics={
                "level": rec.level, "first_half_mean": rec.first_half_mean,
                "second_half_mean": rec.second_half_mean,
                "growth_pct": rec.growth_pct, "tau": rec.tau,
                "last_z": rec.last_z, "level_share": rec.level_share,
            },
        )

    def _exemplar_evidence(self, kind: str, name: str) -> list[Evidence]:
        ev: list[Evidence] = []
        queries = [name]
        if kind == "skill":
            queries.append(f"job requiring {name}")
        if kind == "topic":
            queries.append(name.replace(", ", " "))

        for query in queries:
            for hit in self.postings.search(query, k=3, min_score=self.min_similarity):
                title = hit.payload.get("title", "")
                company = hit.payload.get("company", "")
                snippet = hit.text[:240].replace("\n", " ")
                ev.append(Evidence(
                    evidence_id=self._next_id(),
                    channel="posting",
                    source=hit.doc_id,
                    snippet=f"Posting {hit.doc_id} ('{title}' @ {company}): \"{snippet}…\" "
                            f"(similarity {hit.score:.2f})",
                    metrics={"similarity": round(hit.score, 3),
                             "title": title, "company": company,
                             "url": hit.payload.get("url", "")},
                ))
            if len(ev) >= 3:
                break

        if self.news is not None:
            for hit in self.news.search(name, k=2, min_score=self.min_similarity):
                snippet = hit.text[:220].replace("\n", " ")
                ev.append(Evidence(
                    evidence_id=self._next_id(),
                    channel="news",
                    source=hit.doc_id,
                    snippet=f"News {hit.doc_id} ('{hit.payload.get('title', '')}'): "
                            f"\"{snippet}…\" (similarity {hit.score:.2f})",
                    metrics={"similarity": round(hit.score, 3),
                             "url": hit.payload.get("url", "")},
                ))
        return ev[: self.top_k]

    # ------------------------------------------------------------------
    def gather(self, rec: TrendRecord) -> EvidencePack:
        pack = EvidencePack(story_name=rec.name, story_kind=rec.kind,
                            trend=rec.to_dict())
        pack.evidences.append(self._aggregate_evidence(rec))
        pack.evidences.extend(self._series_evidence(rec.kind, rec.name, rec))
        pack.evidences.extend(self._exemplar_evidence(rec.kind, rec.name))
        if not pack.has_grounding:
            log.warning("no aggregate grounding for story %r — it will be skipped",
                        rec.name)
        return pack
