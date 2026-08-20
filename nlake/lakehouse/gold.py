"""Gold layer facade: typed access to the analytics marts.

The marts themselves are declared in dbt/manifest.yaml and materialized by
the transform runner; this module just gives downstream stages (trends,
RAG, dashboard) one clean entry point.
"""
from __future__ import annotations

import pandas as pd

from nlake.lakehouse.storage import Lakehouse

GOLD_TABLES = (
    "demand_weekly",
    "role_demand_weekly",
    "skill_demand_weekly",
    "topic_heat_weekly",
    "news_ai_weekly",
)


class GoldLayer:
    def __init__(self, lakehouse: Lakehouse):
        self.lh = lakehouse

    def read(self, name: str) -> pd.DataFrame:
        return self.lh.table(name).read()

    def available(self) -> list[str]:
        tables = set(self.lh.tables())
        return [t for t in GOLD_TABLES if t in tables]

    def read_all(self) -> dict[str, pd.DataFrame]:
        return {name: self.read(name) for name in self.available()}

    def summary(self) -> dict[str, int]:
        return {name: self.lh.table(name).row_count() for name in self.available()}
