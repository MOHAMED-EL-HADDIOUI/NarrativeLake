"""Topic modelling with a BERTopic-style interface over NMF.

BERTopic's real pipeline is embed → UMAP → HDBSCAN → c-TF-IDF. Here we
keep the *interface* (fit → per-doc topic weights + human-readable labels)
but implement the decomposition with NMF on term-frequency, which is fast,
deterministic and dependency-light. Topic labels are the highest-weighted
terms, which is what makes them legible in reports and dashboards.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import CountVectorizer


@dataclass
class Topic:
    topic_id: int
    label: str
    terms: list[str]
    weight: float = 0.0


@dataclass
class TopicResult:
    topics: list[Topic]
    # long-form: one row per (doc, topic) with weight>threshold
    assignments: pd.DataFrame = field(default_factory=pd.DataFrame)


class TopicModel:
    def __init__(self, n_topics: int = 8, min_df: int = 2, seed: int = 42,
                 weight_threshold: float = 0.18):
        self.n_topics = n_topics
        self.min_df = min_df
        self.seed = seed
        self.weight_threshold = weight_threshold
        self._vectorizer = CountVectorizer(min_df=min_df, stop_words="english")
        self._model: NMF | None = None
        self._vocab: list[str] = []

    def fit_transform(self, docs: pd.Series, doc_ids: pd.Series) -> TopicResult:
        texts = docs.astype(str).tolist()
        X = self._vectorizer.fit_transform(texts)
        self._vocab = self._vectorizer.get_feature_names_out().tolist()
        n_components = min(self.n_topics, max(2, X.shape[0] // 2, 2), len(self._vocab))
        self._model = NMF(n_components=n_components, init="nndsvda",
                          random_state=self.seed, max_iter=300)
        W = self._model.fit_transform(X)  # docs x topics
        H = self._model.components_       # topics x terms

        topics: list[Topic] = []
        for t in range(n_components):
            term_idx = np.argsort(H[t])[::-1][:5]
            terms = [self._vocab[i] for i in term_idx]
            topics.append(Topic(topic_id=t, label=", ".join(terms[:3]),
                                terms=terms))

        # normalize weights per doc
        row_sums = W.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        Wn = W / row_sums

        rows = []
        ids = doc_ids.astype(str).tolist()
        for d in range(len(ids)):
            for t in range(n_components):
                w = float(Wn[d, t])
                if w >= self.weight_threshold:
                    rows.append({
                        "posting_id": ids[d],
                        "topic_id": t,
                        "topic_label": topics[t].label,
                        "weight": round(w, 4),
                    })
        assignments = pd.DataFrame(rows)
        return TopicResult(topics=topics, assignments=assignments)
