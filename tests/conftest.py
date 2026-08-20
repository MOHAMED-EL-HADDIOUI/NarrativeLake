"""Shared fixtures: temp lakehouse, synthetic gold marts."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from nlake.lakehouse.storage import Lakehouse


@pytest.fixture()
def lake(tmp_path):
    lh = Lakehouse(root=tmp_path / "silver",
                   warehouse_path=tmp_path / "warehouse.duckdb")
    yield lh
    lh.close()


@pytest.fixture()
def sample_schema():
    return pa.schema([
        ("posting_id", pa.string()),
        ("title", pa.string()),
        ("salary", pa.float64()),
    ])


@pytest.fixture()
def sample_df():
    return pd.DataFrame({
        "posting_id": ["p1", "p2", "p3"],
        "title": ["ML Engineer", "Data Analyst", "Support Agent"],
        "salary": [95000.0, 70000.0, 32000.0],
    })


@pytest.fixture()
def gold_weeks() -> dict[str, pd.DataFrame]:
    """8 weeks of weekly marts with one rising and one falling skill."""
    weeks = pd.date_range("2026-01-05", periods=8, freq="W-MON")
    rows = []
    for i, w in enumerate(weeks):
        rows.append({"week": w, "skill": "machine learning",
                     "n_postings": 40 + i * 8})            # rising
        rows.append({"week": w, "skill": "call centre support",
                     "n_postings": max(4, 60 - i * 8)})     # falling
    skills = pd.DataFrame(rows)

    demand = pd.DataFrame({
        "week": weeks,
        "n_postings": skills.groupby("week")["n_postings"].sum().values,
        "n_companies": [120] * 8,
        "avg_salary_mid": [55000.0] * 8,
        "ai_mention_pct": np.linspace(10.0, 30.0, 8),
        "automation_mention_pct": np.linspace(5.0, 15.0, 8),
        "contract_pct": [15.0] * 8,
    })
    return {"demand_weekly": demand, "skill_demand_weekly": skills}
