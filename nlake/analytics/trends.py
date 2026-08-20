"""Trend detection and anomaly scoring.

Answers the question that drives every episode: *what is actually changing,
and is the change real?* For each series (skill demand, role demand, topic
heat, headline metrics) we score:

  * growth        — 2nd-half mean vs 1st-half mean (relative)
  * consistency   — Kendall tau between week index and value (robust to
                    single-week noise; a spike alone doesn't fake a trend)
  * anomaly       — robust z-score of the latest point vs the prior window
                    (median / MAD), catching sudden spikes and collapses
  * newsworthiness— |growth| weighted by volume share, so tiny niches can't
                    out-rank big shifts in the episode agenda

Everything is pure numpy/pandas — no stochastic fitting, fully reproducible.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

EPS = 1e-9


@dataclass
class TrendRecord:
    name: str
    kind: str                    # skill | role | topic | headline | news
    n_weeks: int
    level: float                 # mean weekly volume
    level_share: float           # share of total volume in its kind
    first_half_mean: float
    second_half_mean: float
    growth_pct: float            # second vs first half, percent
    tau: float                   # Kendall tau vs time
    last_z: float                # robust z of latest point
    direction: str               # rising | falling | spike | collapse | steady
    score: float                 # newsworthiness

    def to_dict(self) -> dict:
        return self.__dict__.copy()


@dataclass
class TrendsReport:
    records: list[TrendRecord] = field(default_factory=list)

    def by_kind(self, kind: str) -> list[TrendRecord]:
        return [r for r in self.records if r.kind == kind]

    def risers(self, kind: str | None = None, k: int = 8) -> list[TrendRecord]:
        pool = self.records if kind is None else self.by_kind(kind)
        return sorted((r for r in pool if r.direction in ("rising", "spike")),
                      key=lambda r: -r.score)[:k]

    def fallers(self, kind: str | None = None, k: int = 8) -> list[TrendRecord]:
        pool = self.records if kind is None else self.by_kind(kind)
        return sorted((r for r in pool if r.direction in ("falling", "collapse")),
                      key=lambda r: -r.score)[:k]

    def anomalies(self, kind: str | None = None, k: int = 5) -> list[TrendRecord]:
        pool = self.records if kind is None else self.by_kind(kind)
        return sorted((r for r in pool if r.direction in ("spike", "collapse")),
                      key=lambda r: -abs(r.last_z))[:k]

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([r.to_dict() for r in self.records])


# ----------------------------------------------------------------------
# statistics
# ----------------------------------------------------------------------
def kendall_tau(x: np.ndarray, y: np.ndarray) -> float:
    """Tau-b for small arrays; O(n^2) is fine for weekly series."""
    n = len(x)
    if n < 3:
        return 0.0
    concordant = discordant = 0
    tx = ty = 0
    for i in range(n - 1):
        for j in range(i + 1, n):
            dx, dy = x[i] - x[j], y[i] - y[j]
            if dx == 0:
                tx += 1
                continue
            if dy == 0:
                ty += 1
                continue
            if np.sign(dx) == np.sign(dy):
                concordant += 1
            else:
                discordant += 1
    denom = np.sqrt((concordant + discordant + tx) * (concordant + discordant + ty))
    if denom == 0:
        return 0.0
    return float((concordant - discordant) / denom)


def robust_z(values: np.ndarray, window: int = 12) -> float:
    """Z of the latest point against the median/MAD of the prior window."""
    if len(values) < 4:
        return 0.0
    last = values[-1]
    prior = values[max(0, len(values) - 1 - window):len(values) - 1]
    if len(prior) < 3:
        return 0.0
    med = np.median(prior)
    mad = np.median(np.abs(prior - med))
    scale = 1.4826 * mad
    if scale < EPS:
        scale = max(np.std(prior), EPS)
    return float((last - med) / scale)


def classify(growth_pct: float, tau: float, last_z: float) -> str:
    if last_z >= 3.0 and growth_pct > 0:
        return "spike"
    if last_z <= -3.0 and growth_pct < 0:
        return "collapse"
    if growth_pct >= 15 and tau >= 0.3:
        return "rising"
    if growth_pct <= -15 and tau <= -0.3:
        return "falling"
    return "steady"


# ----------------------------------------------------------------------
# series preparation + scoring
# ----------------------------------------------------------------------
def _aligned_series(df: pd.DataFrame, week_col: str, name_col: str,
                    value_col: str) -> dict[str, pd.Series]:
    """Pivot to one zero-filled, week-aligned series per name."""
    if df.empty:
        return {}
    weeks = pd.to_datetime(df[week_col]).dt.normalize().sort_values().unique()
    full_weeks = pd.date_range(weeks.min(), weeks.max(), freq="7D")
    pivot = (
        df.assign(week=pd.to_datetime(df[week_col]).dt.normalize())
        .groupby([name_col, "week"])[value_col]
        .sum()
        .unstack(name_col, fill_value=0)
        .reindex(full_weeks, fill_value=0)
    )
    return {str(col): pivot[col] for col in pivot.columns}


def score_series(name: str, kind: str, series: pd.Series, total_level: float,
                 z_window: int = 12) -> TrendRecord | None:
    values = series.to_numpy(dtype=float)
    n = len(values)
    if n < 4 or values.sum() <= 0:
        return None
    half = n // 2
    first_half = float(values[:half].mean())
    second_half = float(values[half:].mean())
    growth_pct = float((second_half - first_half) / max(first_half, EPS) * 100.0)
    tau = kendall_tau(np.arange(n, dtype=float), values)
    last_z = robust_z(values, window=z_window)
    level = float(values.mean())
    share = level / total_level if total_level > 0 else 0.0
    direction = classify(growth_pct, tau, last_z)
    score = abs(growth_pct) * (0.25 + np.sqrt(max(share, 0.0)))  # volume-weighted
    return TrendRecord(
        name=name, kind=kind, n_weeks=n, level=round(level, 2),
        level_share=round(share, 4),
        first_half_mean=round(first_half, 2), second_half_mean=round(second_half, 2),
        growth_pct=round(growth_pct, 1), tau=round(tau, 3),
        last_z=round(last_z, 2), direction=direction, score=round(score, 2),
    )


def detect_trends(gold: dict[str, pd.DataFrame], min_weeks: int = 6,
                  z_window: int = 12) -> TrendsReport:
    """Score every series in the gold marts.

    `gold` maps table name → DataFrame (as returned by GoldLayer.read_all()).
    """
    report = TrendsReport()

    def _run(df: pd.DataFrame, kind: str, name_col: str, value_col: str,
             week_col: str = "week") -> None:
        if df is None or df.empty:
            return
        series_map = _aligned_series(df, week_col, name_col, value_col)
        total = float(sum(s.sum() for s in series_map.values()))
        for name, series in series_map.items():
            if len(series) < min_weeks:
                continue
            rec = score_series(name, kind, series, total, z_window=z_window)
            if rec is not None:
                report.records.append(rec)

    _run(gold.get("skill_demand_weekly"), "skill", "skill", "n_postings")
    _run(gold.get("role_demand_weekly"), "role", "role_family", "n_postings")
    _run(gold.get("topic_heat_weekly"), "topic", "topic_label", "heat")

    # headline metrics: each column becomes its own tiny series
    demand = gold.get("demand_weekly")
    if demand is not None and not demand.empty:
        for metric in ("n_postings", "ai_mention_pct", "automation_mention_pct"):
            if metric not in demand.columns:
                continue
            s = demand.set_index(pd.to_datetime(demand["week"]).dt.normalize())[metric]
            s = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="7D"),
                          fill_value=0.0)
            rec = score_series(metric.replace("_pct", " share (%)"),
                               "headline", s, total_level=float(s.sum()),
                               z_window=z_window)
            if rec is not None and len(s) >= min_weeks:
                report.records.append(rec)

    news = gold.get("news_ai_weekly")
    if news is not None and not news.empty:
        s = news.set_index(pd.to_datetime(news["week"]).dt.normalize())["n_ai_jobs_articles"]
        s = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="7D"),
                      fill_value=0.0)
        if len(s) >= min_weeks:
            rec = score_series("AI-and-jobs news coverage", "news", s,
                               total_level=float(s.sum()), z_window=z_window)
            if rec is not None:
                report.records.append(rec)

    report.records.sort(key=lambda r: -r.score)
    return report
