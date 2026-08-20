"""NLP stage: runs over the silver layer and produces
  * posting_skills    (lakehouse table → feeds skill_demand_weekly)
  * posting_topics    (lakehouse table → feeds topic_heat_weekly)
  * postings/news in the vector store (→ feeds RAG retrieval)
  * extracted entity rollups (artifact json for reports)
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import pyarrow as pa

from nlake.lakehouse.storage import Lakehouse
from nlake.nlp.embeddings import HashingEmbedder, VectorStore
from nlake.nlp.skills import extract_skills
from nlake.nlp.topics import TopicModel

log = logging.getLogger(__name__)

POSTING_SKILLS_SCHEMA = pa.schema([
    pa.field("posting_id", pa.string()),
    pa.field("skill", pa.string()),
    pa.field("skill_group", pa.string()),
])

POSTING_TOPICS_SCHEMA = pa.schema([
    pa.field("posting_id", pa.string()),
    pa.field("topic_id", pa.int64()),
    pa.field("topic_label", pa.string()),
    pa.field("weight", pa.float64()),
])


@dataclass
class NlpReport:
    postings_indexed: int = 0
    news_indexed: int = 0
    skill_rows: int = 0
    topic_rows: int = 0
    n_topics: int = 0
    topic_labels: list[str] = field(default_factory=list)


class NlpStage:
    def __init__(self, lakehouse: Lakehouse, vectors_root: Path,
                 n_topics: int = 8, embedding_dim: int = 256, seed: int = 42):
        self.lh = lakehouse
        self.embedder = HashingEmbedder(dim=embedding_dim)
        self.store = VectorStore(Path(vectors_root) / "postings", embedder=self.embedder)
        self.news_store = VectorStore(Path(vectors_root) / "news", embedder=self.embedder)
        self.n_topics = n_topics
        self.seed = seed

    def run(self) -> NlpReport:
        report = NlpReport()
        con = self.lh.connect()

        postings = self.lh.table("postings").read()
        news = self.lh.table("news").read()
        if postings.empty:
            log.warning("NLP stage: no postings available, skipping")
            return report

        # ---- 1. skills extraction --------------------------------------
        skill_rows = []
        for row in postings.itertuples(index=False):
            text = f"{row.title}. {row.description}"
            for skill in extract_skills(text):
                skill_rows.append({
                    "posting_id": row.posting_id,
                    "skill": skill.name,
                    "skill_group": skill.group,
                })
        skills_df = pd.DataFrame(skill_rows, columns=["posting_id", "skill", "skill_group"])
        report.skill_rows = len(skills_df)
        if not skills_df.empty:
            tbl = self.lh.table("posting_skills", schema=POSTING_SKILLS_SCHEMA)
            snap = tbl.overwrite(skills_df, message="nlp: skills extraction")
            tbl.register(con)
            log.info("posting_skills: %d rows (v%d)", len(skills_df), snap.version)

        # ---- 2. topic model --------------------------------------------
        model = TopicModel(n_topics=self.n_topics, seed=self.seed)
        doc_text = (postings["title"].astype(str) + ". " +
                    postings["description"].astype(str))
        result = model.fit_transform(doc_text, postings["posting_id"])
        topics_df = result.assignments
        report.topic_rows = len(topics_df)
        report.n_topics = len(result.topics)
        report.topic_labels = [t.label for t in result.topics]
        if not topics_df.empty:
            tbl = self.lh.table("posting_topics", schema=POSTING_TOPICS_SCHEMA)
            snap = tbl.overwrite(
                topics_df.astype({"topic_id": "int64", "weight": "float64"}),
                message="nlp: topic model",
            )
            tbl.register(con)
            log.info("posting_topics: %d rows (v%d)", len(topics_df), snap.version)

        # ---- 3. vector store -------------------------------------------
        report.postings_indexed = self.store.add_dataframe(
            postings, id_col="posting_id", text_col="description",
            payload_cols=["title", "company", "location", "role_family",
                          "posted_week", "ai_mentioned", "url"],
        )
        self.store.save()
        if not news.empty:
            report.news_indexed = self.news_store.add_dataframe(
                news, id_col="article_id", text_col="body",
                payload_cols=["title", "published_week", "url", "ai_jobs_related"],
            )
            self.news_store.save()
        log.info("vector store: %d postings, %d news", report.postings_indexed,
                 report.news_indexed)
        return report
