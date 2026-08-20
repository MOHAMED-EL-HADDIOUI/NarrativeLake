"""Adversarial / reliability regression tests.

These lock in the production-hardening fixes: they assert the pipeline
degrades loudly on corruption and concurrency rather than silently losing
data, and that the grounding gate rejects fabricated numbers and ambiguous
evidence handles.
"""
from __future__ import annotations

import json

import pandas as pd
import pytest
from PIL import Image

from nlake.analytics.trends import TrendRecord
from nlake.lakehouse.storage import Lakehouse, Snapshot
from nlake.rag.llm import LocalWriter
from nlake.rag.report import Claim, Report, Section, verify_claims, write_report
from nlake.rag.retriever import Evidence, EvidencePack, EvidenceRetriever


# ----------------------------------------------------------------------
# lakehouse reliability
# ----------------------------------------------------------------------
def test_corrupt_log_line_is_tolerated(lake, sample_df):
    t = lake.table("postings")
    t.append(sample_df)
    with t.log_path.open("a", encoding="utf-8") as fh:
        fh.write("this is not valid json {{{{\n")

    t2 = Lakehouse(root=lake.root,
                   warehouse_path=lake.warehouse_path).table("postings")
    assert t2.row_count() == 3
    assert t2.read().shape[0] == 3


def test_missing_part_file_fails_loudly(lake, sample_df):
    t = lake.table("postings")
    t.append(sample_df)
    part = next((lake.root / "postings" / "data").glob("*.parquet"))
    part.unlink()
    # silent data loss is worse than a crash: refuse a partial snapshot
    with pytest.raises(FileNotFoundError):
        t.read()


def test_writes_leave_no_tmp_files(lake, sample_df):
    t = lake.table("postings")
    t.append(sample_df)
    t.overwrite(sample_df.head(1))
    t.append(sample_df.head(1))
    assert list((lake.root / "postings" / "data").glob("*.tmp")) == []


def test_register_quotes_view_names(lake, sample_df):
    lake.table("my table").append(sample_df)
    con = lake.connect()
    n = con.execute('select count(*) from "my table"').fetchone()[0]
    assert n == 3


def test_duplicate_version_in_log_is_deduped(lake, sample_df):
    t = lake.table("postings")
    t.append(sample_df)
    t.append(sample_df.head(2))
    # simulate a concurrent writer that raced us to version 2
    with t.log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(Snapshot(
            snapshot_id="raced", version=2, created_at=999.0,
            files=["part-00002-raced.parquet"], row_count=99).to_dict()) + "\n")

    t2 = Lakehouse(root=lake.root,
                   warehouse_path=lake.warehouse_path).table("postings")
    assert [s.version for s in t2.snapshots()] == [1, 2]


# ----------------------------------------------------------------------
# grounding / anti-hallucination
# ----------------------------------------------------------------------
def test_fabricated_number_is_rejected():
    claim = Claim(text="Postings surged to 50000 last week.", citations=["E1"])
    ev = Evidence("E1", "aggregate", "skill_demand_weekly",
                  "postings averaged 80", metrics={"value": 80.0})
    g = verify_claims([claim], {"E1"}, {"E1": ev})
    assert g.n_unverified == 1
    assert not claim.verified


def test_qualitative_claim_with_citation_passes():
    claim = Claim(text="Demand is climbing steadily.", citations=["E1"])
    ev = Evidence("E1", "aggregate", "skill_demand_weekly",
                  "postings averaged 80", metrics={"value": 80.0})
    g = verify_claims([claim], {"E1"}, {"E1": ev})
    assert g.n_verified == 1
    assert claim.verified


def test_evidence_id_collision_is_rejected():
    def pack(src, eid="E1"):
        return EvidencePack(
            story_name="n", story_kind="skill", trend={"direction": "rising"},
            evidences=[Evidence(eid, "aggregate", src, "snippet")])

    from nlake.analytics.agenda import Agenda
    with pytest.raises(ValueError, match="collision"):
        write_report([pack("s1"), pack("s2")], Agenda(stories=[]),
                     LocalWriter(), "p", require_provenance=False)


def test_retriever_ids_are_unique_across_packs(lake):
    weeks = pd.date_range("2026-01-05", periods=6, freq="W-MON")
    lake.table("skill_demand_weekly").append(pd.DataFrame({
        "week": weeks, "skill": ["machine learning"] * 6,
        "n_postings": [40, 45, 50, 55, 60, 65]}))

    class _EmptyStore:
        def search(self, query, k=3, min_score=0.0):
            return []

    rec = TrendRecord(
        name="machine learning", kind="skill", n_weeks=6, level=50.0,
        level_share=0.5, first_half_mean=45.0, second_half_mean=60.0,
        growth_pct=33.3, tau=1.0, last_z=1.0, direction="rising", score=90.0,
    )
    retriever = EvidenceRetriever(lake, _EmptyStore(), _EmptyStore())
    p1 = retriever.gather(rec)
    p2 = retriever.gather(rec)
    ids1 = [e.evidence_id for e in p1.evidences]
    ids2 = [e.evidence_id for e in p2.evidences]
    assert len(ids1) == len(set(ids1)), "ids must be unique within a pack"
    assert not set(ids1) & set(ids2), "ids must be unique across packs"


# ----------------------------------------------------------------------
# creative / reliability
# ----------------------------------------------------------------------
def test_concat_wavs_empty_raises(tmp_path):
    from nlake.creative.episode import _concat_wavs
    with pytest.raises(ValueError):
        _concat_wavs([], tmp_path / "out.wav")


def test_ffmpeg_failure_falls_back_to_mjpeg(tmp_path, monkeypatch):
    from nlake.creative import video as V
    monkeypatch.setattr(V, "ffmpeg_available", lambda: True)

    def boom(*a, **k):
        raise RuntimeError("encoder crashed")

    monkeypatch.setattr(V, "_encode_ffmpeg", boom)
    frames = [Image.new("RGB", (32, 32), (i * 8, 10, 120)) for i in range(3)]
    meta = V.encode_video(frames, None, tmp_path / "video", 32, 32, 5)
    assert meta["format"] == "avi-mjpeg"
    assert meta["path"].endswith(".avi")


def test_episode_same_id_clobber_raises(tmp_path, gold_weeks):
    from nlake.creative.episode import EpisodeProducer
    producer = EpisodeProducer(
        episodes_root=tmp_path, width=160, height=90, fps=5,
        seconds_per_scene=1.0, tts_provider="local", sample_rate=22050, wpm=170)
    producer.produce(_mini_report(), gold_weeks, episode_id="dup")
    with pytest.raises(FileExistsError):
        producer.produce(_mini_report(), gold_weeks, episode_id="dup")


# ----------------------------------------------------------------------
# pipeline state recovery
# ----------------------------------------------------------------------
def test_corrupt_manifest_recovers(tmp_path):
    from nlake.pipeline import Pipeline
    p = Pipeline()
    bad = tmp_path / "manifest.json"
    bad.write_text("{not valid json", encoding="utf-8")
    p.manifest_path = bad
    assert p._load_state() == {"runs": []}
    assert (tmp_path / "manifest.json.corrupt").exists()


def _mini_report() -> Report:
    sec = Section(
        title="machine learning: demand rising", story="machine learning",
        claims=[Claim(text="Demand for machine learning is rising.",
                      citations=["E1"], verified=True)])
    return Report(title="t", generated_at="2026-08-19T00:00:00", period="p",
                  sections=[sec])