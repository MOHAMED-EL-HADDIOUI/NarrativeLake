"""Grounded report writer.

Produces the weekly analysis report from evidence packs only. Contract:

  * every sentence that states a number cites the evidence it came from;
  * a `GroundingReport` verifies post-hoc that each citation id resolves to
    real evidence in the packs AND that every number the claim quotes is
    present in the cited evidence (snippet text or metric values) — if a
    hosted model invents a citation or a figure, the sentence is flagged
    and cut;
  * with the local writer, grounding is structural: prose is templated
    straight over evidence metrics, so an unsupported claim cannot exist.

Output artifacts (written by the pipeline stage):
  report.md       — the human-readable report with inline citations
  report.json     — structured claims + evidence, machine-checkable
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

from nlake.analytics.agenda import Agenda
from nlake.rag.llm import LLM, LocalWriter
from nlake.rag.retriever import Evidence, EvidencePack

CITATION_RE = re.compile(r"\[(E\d+)\]")
_NUMBER_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
# delimiter-style brackets any attacker text might ride in on
FENCE_RE = re.compile(
    r"(?i)\[+\s*(?:system|instruction|ignore|assistant|prompt|important)\b"
    r"[^\]]*\]+")

SYSTEM_PROMPT = (
    "You are the data desk of NarrativeLake, writing a weekly labour-market "
    "report about AI and jobs. You may ONLY use facts present in the evidence "
    "packs below. Every factual claim must end with its evidence citation in "
    "brackets, e.g. [E3], and every number you quote must appear in the "
    "evidence you cite. Never invent numbers, companies, or events. If "
    "evidence is thin, say less. Write tight, broadcast-ready sentences."
)


@dataclass
class Claim:
    text: str
    citations: list[str] = field(default_factory=list)
    verified: bool = True

    # Unverified content is the one thing this platform must never publish.
    # When provenance is mandatory verify_claims cuts it; when it is off the
    # claim is kept (so coverage still measures honestly) but every renderer —
    # markdown, report.json, episode scripts, future API surfaces — filters
    # on `verified`. This is the permanent headlock on the provenance flag:
    # "require_provenance" controls whether unverified prose is *cut*, never
    # whether it is *published*.
    @property
    def renderable(self) -> bool:
        return self.verified


@dataclass
class Section:
    title: str
    claims: list[Claim] = field(default_factory=list)
    story: str = ""

    def claims_renderable(self) -> list[Claim]:
        return [c for c in self.claims if c.renderable]

    def markdown(self) -> str:
        lines = [f"### {self.title}", ""]
        for c in self.claims_renderable():
            cites = " ".join(f"[{x}]" for x in c.citations)
            lines.append(f"{c.text} {cites}".strip())
        return "\n".join(lines)


@dataclass
class GroundingReport:
    n_claims: int
    n_verified: int
    n_unverified: int
    coverage: float            # verified / claims
    unverified_texts: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Report:
    title: str
    generated_at: str
    period: str
    sections: list[Section] = field(default_factory=list)
    grounding: GroundingReport | None = None
    agenda_summary: dict = field(default_factory=dict)
    usage: dict = field(default_factory=dict)

    def markdown(self) -> str:
        parts = [f"# {self.title}",
                 f"*Generated {self.generated_at} · window: {self.period}*",
                 "",
                 "> Every claim below cites evidence gathered from the lakehouse "
                 "(gold marts) and the vector store. Citations are machine-verified.",
                 ""]
        for s in self.sections:
            parts.append(s.markdown())
            parts.append("")
        if self.grounding:
            g = self.grounding
            parts.append("---")
            parts.append(
                f"**Grounding check:** {g.n_verified}/{g.n_claims} claims verified "
                f"({g.coverage:.0%}). Unverified: {g.n_unverified}.")
        return "\n".join(parts)

    def to_dict(self) -> dict:
        return {
            "title": self.title,
            "generated_at": self.generated_at,
            "period": self.period,
            "agenda_summary": self.agenda_summary,
            "sections": [
                {"title": s.title, "story": s.story,
                 # verified-only: report.json is machine-consumed downstream
                 # (episode scripts, future API) and must carry no unverified
                 # prose whatever the require_provenance setting.
                 "claims": [asdict(c) for c in s.claims_renderable()]}
                for s in self.sections
            ],
            "grounding": self.grounding.to_dict() if self.grounding else None,
            "usage": self.usage,
        }


# ----------------------------------------------------------------------
# verification
# ----------------------------------------------------------------------
def _number_tokens(text: str) -> set[str]:
    """Canonical number tokens in a text: "99,999" and "99999" compare equal,
    and "32,000.0" == "32000" == "32,000"."""
    out = set()
    for raw in _NUMBER_RE.findall(text):
        try:
            out.add(f"{float(raw.replace(',', '')):g}")
        except ValueError:
            continue
    return out


def _evidence_numbers(ev: Evidence) -> set[str]:
    """Every number carried by one piece of evidence — snippet text plus
    all scalar values in its metrics (recursively)."""
    nums = _number_tokens(ev.snippet)
    stack = list(ev.metrics.values())
    while stack:
        v = stack.pop()
        if isinstance(v, dict):
            stack.extend(v.values())
        elif isinstance(v, (list, tuple)):
            stack.extend(v)
        elif isinstance(v, bool):
            continue
        elif isinstance(v, (int, float)):
            try:
                nums.add(f"{float(v):g}")
            except (OverflowError, ValueError):
                continue
        elif isinstance(v, str):
            nums |= _number_tokens(v)
    return nums


def _claim_supported(claim: Claim, cited: list[Evidence]) -> bool:
    """A claim is supported when at least one cited piece of evidence exists
    and every number the claim quotes appears in the cited evidence."""
    if not cited:
        return False
    claim_nums = _number_tokens(claim.text)
    if not claim_nums:
        return True                    # qualitative claim: existence suffices
    pool = set()
    for ev in cited:
        pool |= _evidence_numbers(ev)
    return claim_nums <= pool


def verify_claims(section_claims: list[Claim], valid_ids: set[str],
                  evidence_by_id: dict[str, Evidence] | None = None,
                  ) -> GroundingReport:
    """Check each claim's citations. Two levels:

    * level 1 (always) — every citation resolves to real evidence;
    * level 2 (when `evidence_by_id` is given) — every number the claim
      quotes is actually contained in the evidence it cites, so a model
      cannot pass by pointing at a real-but-unrelated evidence handle.
    """
    verified: list[Claim] = []
    n_verified = 0
    unverified_texts: list[str] = []
    for claim in section_claims:
        claim.citations = [c for c in claim.citations if c in valid_ids]
        if evidence_by_id is None:
            ok = bool(claim.citations)
        else:
            cited = [evidence_by_id[c] for c in claim.citations
                     if c in evidence_by_id]
            ok = _claim_supported(claim, cited)
        claim.verified = ok
        if ok:
            n_verified += 1
        else:
            unverified_texts.append(claim.text)
        verified.append(claim)
    total = len(verified)
    return GroundingReport(
        n_claims=total,
        n_verified=n_verified,
        n_unverified=total - n_verified,
        coverage=(n_verified / total) if total else 1.0,
        unverified_texts=unverified_texts,
    )


# ----------------------------------------------------------------------
# writers
# ----------------------------------------------------------------------
def _local_section(pack: EvidencePack) -> Section:
    """Deterministic prose templated over the pack's metrics."""
    trend = pack.trend
    name, kind = pack.story_name, pack.story_kind
    agg = next((e for e in pack.evidences if e.channel == "aggregate"), None)
    if agg is None:
        raise ValueError(
            f"pack {pack.story_name!r} has no aggregate evidence — "
            "cannot write a grounded section for it")
    m = agg.metrics
    phrase = LocalWriter.direction_phrase(trend["direction"])
    kind_word = {"skill": "skill", "role": "role family", "topic": "topic",
                 "headline": "metric", "news": "news signal"}.get(kind, "signal")

    claims: list[Claim] = []
    claims.append(Claim(
        text=(f"Demand for the {kind_word} “{name}” is {phrase}: second-half weekly "
              f"volume averaged {m['second_half_mean']:,.0f} against "
              f"{m['first_half_mean']:,.0f} in the first half — "
              f"{LocalWriter.growth_clause(m['growth_pct'])} overall."),
        citations=[agg.evidence_id],
    ))
    claims.append(Claim(
        text=(f"The move is consistent rather than noisy (Kendall τ = {m['tau']:+.2f}), "
              f"and the latest week sits at {m['last_z']:+.1f} robust standard deviations "
              f"from its recent median."),
        citations=[agg.evidence_id],
    ))
    rows = pack.by_channel("series_row")
    if rows:
        claims.append(Claim(text=rows[0].snippet.rstrip("."), citations=[rows[0].evidence_id]))
    for ex in pack.by_channel("posting")[:2]:
        title = ex.metrics.get("title", "")
        company = ex.metrics.get("company", "")
        claims.append(Claim(
            text=(f"In the raw feed, postings such as “{title}” at {company} "
                  f"carry this signal directly."),
            citations=[ex.evidence_id],
        ))
    for nw in pack.by_channel("news")[:1]:
        claims.append(Claim(
            text=f"News coverage is echoing it: {nw.snippet.split(':')[0]}.",
            citations=[nw.evidence_id],
        ))
    title_map = {
        "rising": f"{name}: demand rising",
        "falling": f"{name}: demand falling",
        "spike": f"{name}: sudden spike",
        "collapse": f"{name}: sudden collapse",
    }
    return Section(
        title=title_map.get(trend["direction"], f"{name}: the numbers"),
        claims=claims,
        story=name,
    )


def _sanitize_snippet(text: str, limit: int = 240) -> str:
    """Neutralise injected content from raw posting/news text before it
    reaches a hosted model's prompt:

      * citation-style handles ("[E3]") stripped, so attacker text cannot
        graft fake evidence ids the verifier would then accept;
      * control characters collapsed (no invisible-instruction tricks);
      * bracketed content dropped as a light-fence channel-delimiter
        shutout once policy (e.g. "System:" / "Ignore previous") is seen;
      * hard length cap keeps any pack's prompt bounded.
    """
    t = CITATION_RE.sub("", text)
    t = "".join(c if (c.isprintable() or c == "\n") else " " for c in t)
    t = FENCE_RE.sub(" [delimited content withheld] ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t[:limit]


def _llm_section(llm: LLM, pack: EvidencePack) -> Section:
    """Ask a hosted model to narrate the pack; strip unsupported claims."""
    evidence_block = "\n".join(
        f"- [{e.evidence_id}] ({e.channel}, {e.source}) {_sanitize_snippet(e.snippet)}"
        for e in pack.evidences
    )
    prompt = (
        f"Write 3-5 short sentences about the trend '{pack.story_name}' "
        f"({pack.story_kind}). End every factual sentence with its citation.\n\n"
        f"EVIDENCE PACK:\n{evidence_block}"
    )
    text = llm.complete(SYSTEM_PROMPT, prompt)
    claims: list[Claim] = []
    for sentence in re.split(r"(?<=[.!?])\s+", text.strip()):
        sentence = sentence.strip()
        if not sentence:
            continue
        cites = CITATION_RE.findall(sentence)
        body = CITATION_RE.sub("", sentence).strip()
        if not body:
            continue   # citation-only fragment: nothing claimable
        claims.append(Claim(text=body, citations=cites))
    return Section(title=f"{pack.story_name}: reported", claims=claims,
                   story=pack.story_name)


def write_report(packs: list[EvidencePack], agenda: Agenda, llm: LLM,
                 period: str, require_provenance: bool = True) -> Report:
    generated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    report = Report(
        title="NarrativeLake Weekly: AI and the Job Market",
        generated_at=generated_at,
        period=period,
        agenda_summary={"n_stories": len(agenda.stories),
                        "top_story": agenda.stories[0].headline
                        if agenda.stories else ""},
    )

    valid_ids: set[str] = set()
    evidence_by_id: dict[str, Evidence] = {}
    for pack in packs:
        for e in pack.evidences:
            if e.evidence_id in evidence_by_id:
                # evidence handles are per-report unique; a collision would
                # let a claim cite one pack's numbers as another pack's proof
                raise ValueError(
                    f"evidence id collision on {e.evidence_id!r} "
                    f"(sources: {evidence_by_id[e.evidence_id].source!r} "
                    f"vs {e.source!r})")
            evidence_by_id[e.evidence_id] = e
            valid_ids.add(e.evidence_id)

    sections: list[Section] = []
    for pack in packs:
        if require_provenance and not pack.has_grounding:
            continue
        if getattr(llm, "name", "local") == "local":
            sections.append(_local_section(pack))
        else:
            sections.append(_llm_section(llm, pack))

    all_claims = [c for s in sections for c in s.claims]
    grounding = verify_claims(all_claims, valid_ids, evidence_by_id)

    if require_provenance:
        # cut the offending prose outright: the report only carries what it
        # can prove, so coverage reads 100% by construction.
        for s in sections:
            s.claims = [c for c in s.claims if c.verified]
        sections = [s for s in sections if s.claims]
        grounding = verify_claims([c for s in sections for c in s.claims],
                                  valid_ids, evidence_by_id)
    # else: unverified claims stay in sections so coverage measures honestly,
    # but they are render-blocked (see Claim.renderable) — no renderer, from
    # markdown to the episode script, will ever publish them. The provenance
    # flag decides what gets CUT, never what gets SHOWN.

    report.sections = sections
    report.grounding = grounding
    usg = getattr(llm, "last_usage", None)
    report.usage = usg.to_dict() if usg is not None else {}
    return report
