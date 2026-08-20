"""Ingestion: synthetic firehose lands into bronze with planted signals."""
from __future__ import annotations

from datetime import date

import pandas as pd

from nlake.ingest.synthetic import SyntheticSource
from nlake.lakehouse.bronze import BronzeLayer


def test_synthetic_fetch_is_deterministic():
    a = SyntheticSource(seed=42, history_days=14, postings_per_day=20,
                        articles_per_day=5, today=date(2026, 3, 2))
    b = SyntheticSource(seed=42, history_days=14, postings_per_day=20,
                        articles_per_day=5, today=date(2026, 3, 2))
    pa_ = a.postings_batch().df
    pb_ = b.postings_batch().df
    assert list(pa_["posting_id"]) == list(pb_["posting_id"])
    assert len(pa_) > 100


def test_synthetic_lands_in_bronze(lake):
    src = SyntheticSource(seed=7, history_days=14, postings_per_day=10,
                          articles_per_day=3, today=date(2026, 3, 2))
    bronze = BronzeLayer(lake)
    for batch in src.fetch():
        bronze.land(batch.table, batch.df, source=batch.source,
                    batch_id=batch.batch_id)

    postings = lake.table("raw_postings").read()
    news = lake.table("raw_news").read()
    labour = lake.table("raw_labour").read()
    assert len(postings) > 50
    assert len(news) > 10
    assert len(labour) > 0
    # landing metadata stamped on every row
    assert postings["source"].str.contains("synthetic").all()
    assert postings["landed_at"].notna().all()
    assert postings["batch_id"].notna().all()
    # list<string> tags column survives the round trip
    # (arrow list columns come back as numpy arrays in pandas)
    import numpy as np
    assert postings["tags"].apply(
        lambda t: isinstance(t, (list, np.ndarray))).all()
    assert postings["tags"].apply(len).min() >= 1


def test_planted_signals_visible(lake):
    """AI-mention share should trend upward across the synthetic history."""
    src = SyntheticSource(seed=42, history_days=84, postings_per_day=60,
                          articles_per_day=10, today=date(2026, 3, 2))
    bronze = BronzeLayer(lake)
    for batch in src.fetch():
        bronze.land(batch.table, batch.df, source=batch.source,
                    batch_id=batch.batch_id)

    df = lake.table("raw_postings").read()
    df["posted_at"] = pd.to_datetime(df["posted_at"], utc=True).dt.tz_localize(None)
    df["wk"] = df["posted_at"].dt.to_period("W-MON")
    df["ai_mentioned"] = df["description"].str.contains(
        "machine learning|generative AI|AI-assisted", regex=True, case=False)
    share = df.groupby("wk")["ai_mentioned"].mean()
    assert share.iloc[-1] > share.iloc[0], \
        "planted AI-mention diffusion should be visible in the feed"
