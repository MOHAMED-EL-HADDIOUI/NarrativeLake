"""Episode agenda selection: pick what's worth reporting.

Turns the scored TrendsReport into a ranked episode agenda — the small set
of stories a weekly episode will tell — balancing risers, fallers,
anomalies and headline shifts, with de-duplication across kinds.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


from nlake.analytics.trends import TrendsReport


@dataclass
class Story:
    headline: str
    kind: str
    name: str
    direction: str
    growth_pct: float
    tau: float
    last_z: float
    score: float
    detail: str = ""


@dataclass
class Agenda:
    stories: list[Story] = field(default_factory=list)
    risers: list[dict] = field(default_factory=list)
    fallers: list[dict] = field(default_factory=list)
    anomalies: list[dict] = field(default_factory=list)
    headline_shifts: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "stories": [asdict(s) for s in self.stories],
            "risers": self.risers,
            "fallers": self.fallers,
            "anomalies": self.anomalies,
            "headline_shifts": self.headline_shifts,
        }


def select_agenda(report: TrendsReport, top_k: int = 8) -> Agenda:
    agenda = Agenda(
        risers=[r.to_dict() for r in report.risers(k=top_k)],
        fallers=[r.to_dict() for r in report.fallers(k=top_k)],
        anomalies=[r.to_dict() for r in report.anomalies(k=top_k)],
        headline_shifts=[r.to_dict() for r in report.by_kind("headline")
                         if r.direction != "steady"]
        + [r.to_dict() for r in report.by_kind("news") if r.direction != "steady"],
    )

    stories: list[Story] = []
    seen: set[tuple[str, str]] = set()

    def _add(rec_dict: dict, headline: str, detail: str) -> None:
        key = (rec_dict["kind"], rec_dict["name"])
        if key in seen:
            return
        seen.add(key)
        stories.append(Story(
            headline=headline,
            kind=rec_dict["kind"],
            name=rec_dict["name"],
            direction=rec_dict["direction"],
            growth_pct=rec_dict["growth_pct"],
            tau=rec_dict["tau"],
            last_z=rec_dict["last_z"],
            score=rec_dict["score"],
            detail=detail,
        ))

    for r in agenda.risers:
        _add(r, f"Demand for “{r['name']}” is rising fast",
             f"Second-half weekly volume up {r['growth_pct']:+.0f}% vs the first "
             f"half of the window (τ={r['tau']:+.2f}).")
    for r in agenda.fallers:
        _add(r, f"Demand for “{r['name']}” is sliding",
             f"Second-half weekly volume down {r['growth_pct']:.0f}% vs the first "
             f"half of the window (τ={r['tau']:+.2f}).")
    for r in agenda.anomalies:
        _add(r, f"Anomaly: “{r['name']}” {'spiked' if r['last_z'] > 0 else 'collapsed'} this week",
             f"Latest week is {r['last_z']:+.1f} robust-σ from its recent median.")
    for r in agenda.headline_shifts:
        _add(r, f"Headline shift: {r['name']} {r['direction']}",
             f"Moved {r['growth_pct']:+.0f}% across the window.")

    stories.sort(key=lambda s: -s.score)
    agenda.stories = stories[: max(top_k, 6)]
    return agenda


def write_trends_artifacts(out_dir: Path, report: TrendsReport, agenda: Agenda) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "trends_csv": out_dir / "trends.csv",
        "agenda_json": out_dir / "agenda.json",
        "records_json": out_dir / "records.json",
    }
    report.to_frame().to_csv(paths["trends_csv"], index=False)
    paths["agenda_json"].write_text(
        json.dumps(agenda.to_dict(), indent=2, default=str), encoding="utf-8")
    # persist the full scored TrendRecords (kind,name → typename) so downstream
    # consumers — the episode producer, the dashboard, future API surfaces —
    # can load them without recomputing detect_trends against the lakehouse.
    paths["records_json"].write_text(
        json.dumps([r.to_dict() for r in report.records], indent=2, default=str),
        encoding="utf-8")
    return paths
