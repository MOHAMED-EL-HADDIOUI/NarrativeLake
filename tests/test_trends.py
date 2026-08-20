"""Trend detection + agenda selection."""
from __future__ import annotations

import numpy as np

from nlake.analytics.agenda import select_agenda
from nlake.analytics.trends import (classify, detect_trends, kendall_tau,
                                    robust_z)


def test_kendall_tau_bounds():
    x = np.arange(10, dtype=float)
    assert kendall_tau(x, x) > 0.99
    assert kendall_tau(x, -x) < -0.99


def test_robust_z_flags_outlier():
    vals = np.array([10.0] * 15 + [100.0])
    assert robust_z(vals) > 2.5
    flat = np.full(15, 7.0)
    assert robust_z(flat) == 0.0


def test_classify_directions():
    assert classify(60.0, 0.8, 1.0) == "rising"
    assert classify(-40.0, -0.7, -1.0) == "falling"
    assert classify(10.0, 0.2, 4.0) == "spike"
    assert classify(-10.0, -0.2, -4.0) == "collapse"
    assert classify(3.0, 0.05, 0.2) == "steady"


def test_detect_trends_finds_planted_signals(gold_weeks):
    report = detect_trends(gold_weeks, min_weeks=6)
    names = {r.name: r for r in report.records}
    assert "machine learning" in names
    assert "call centre support" in names
    assert names["machine learning"].direction == "rising"
    assert names["call centre support"].direction == "falling"
    assert names["machine learning"].growth_pct > 50
    assert names["call centre support"].growth_pct < -30


def test_agenda_orders_by_score(gold_weeks):
    report = detect_trends(gold_weeks, min_weeks=6)
    agenda = select_agenda(report, top_k=4)
    assert agenda.stories, "agenda must not be empty on signal data"
    scores = [s.score for s in agenda.stories]
    assert scores == sorted(scores, reverse=True)
    # headline metric (rising ai_mention_pct) should also surface
    assert any(s.kind == "headline" for s in agenda.stories)
