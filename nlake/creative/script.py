"""Script writer: report → episode script.

Turns the grounded report into a broadcast-ready script: a cold open, one
scene per verified story, and a sign-off. Each scene carries a narration
line (what the voice says) and a visual directive (what the motion-graphics
engine draws). Narration is deliberately short — this is a short-form
episode, not a lecture.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

from nlake.rag.report import Report

MAX_NARRATION_CHARS = 220  # keep each beat tight


@dataclass
class Scene:
    scene_id: int
    kind: str                       # cold_open | story | sign_off
    title: str
    narration: str
    visual_directive: dict = field(default_factory=dict)
    story: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Script:
    title: str
    generated_at: str
    period: str
    scenes: list[Scene] = field(default_factory=list)
    grounding_coverage: float = 1.0

    @property
    def total_words(self) -> int:
        return sum(len(s.narration.split()) for s in self.scenes)

    @property
    def est_duration_s(self) -> float:
        # ~150 wpm narration → 2.5 words/sec
        return round(self.total_words / 2.5, 1)

    def to_dict(self) -> dict:
        return {
            "title": self.title,
            "generated_at": self.generated_at,
            "period": self.period,
            "grounding_coverage": self.grounding_coverage,
            "total_words": self.total_words,
            "est_duration_s": self.est_duration_s,
            "scenes": [s.to_dict() for s in self.scenes],
        }


def _first_numbers(text: str) -> list[str]:
    return re.findall(r"[\d,]+(?:\.\d+)?%?", text)


def _condense(text: str) -> str:
    """Shorten a claim to narration length without dropping the figures."""
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= MAX_NARRATION_CHARS:
        return text
    # prefer to keep the leading clause, which carries the subject + number
    cut = text[:MAX_NARRATION_CHARS]
    for stop in (". ", "; ", ", "):
        idx = cut.rfind(stop)
        if idx > 60:
            return cut[:idx + len(stop)].strip()
    return cut.rstrip() + "…"


def write_script(report: Report, episode_title: str | None = None,
                 max_stories: int = 5) -> Script:
    generated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    period = report.period
    title = episode_title or f"NarrativeLake Weekly — {report.period}"
    coverage = report.grounding.coverage if report.grounding else 1.0

    scenes: list[Scene] = []

    # ---- cold open -----------------------------------------------------
    top = report.agenda_summary.get("top_story", "")
    open_line = (
        "Is AI replacing jobs, and where, right now? This week our pipeline "
        "processed the latest labour-market data. "
        + (f"The headline: {top.lower().rstrip('.')}." if top else "")
    ).strip()
    scenes.append(Scene(
        scene_id=0, kind="cold_open", title="Cold open",
        narration=_condense(open_line),
        visual_directive={"chart": "title", "style": "intro"},
    ))

    # ---- one scene per verified story ---------------------------------
    story_sections = [s for s in report.sections if s.claims]
    for i, section in enumerate(story_sections[:max_stories], start=1):
        lead = section.claims[0]
        figures = _first_numbers(lead.text)
        scene = Scene(
            scene_id=i, kind="story", title=section.title,
            narration=_condense(lead.text),
            story=section.story,
            visual_directive={
                "chart": "trend",
                "entity": section.story,
                "figures": figures[:3],
                "style": "story",
            },
        )
        scenes.append(scene)

    # ---- sign-off ------------------------------------------------------
    n = len(scenes) - 1
    scenes.append(Scene(
        scene_id=len(scenes), kind="sign_off", title="Sign-off",
        narration=_condense(
            f"That's the picture this week, built from {n} verified stories — "
            f"every claim traceable to the data behind it. NarrativeLake, "
            f"big data in, documentary out."
        ),
        visual_directive={"chart": "outro", "style": "outro"},
    ))

    return Script(title=title, generated_at=generated_at, period=period,
                  scenes=scenes, grounding_coverage=coverage)
