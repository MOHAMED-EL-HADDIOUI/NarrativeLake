"""Orchestration tests — TransformRunner, Pipeline run semantics,
GoldLayer partial reads, source fallback behaviour (audit SE-03: these
coordinate the stages; previously only the stage internals had tests)."""
from __future__ import annotations

import json
import types
from pathlib import Path

import pytest
import yaml

from nlake.config import Config
from nlake.ingest.runner import run_ingestion
from nlake.lakehouse.gold import GoldLayer
from nlake.lakehouse.transforms import TransformRunner, topo_sort
from nlake.pipeline import Pipeline, STAGES


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def _little_manifest(tmp_path, models: list[dict]) -> Path:
    """Write a throwaway dbt manifest over whatever models we supply."""
    doc = {"sources": ["raw_t"], "models": models}
    p = tmp_path / "manifest.yaml"
    p.write_text(yaml.safe_dump(doc), encoding="utf-8")
    return p


# ----------------------------------------------------------------------
# TransformRunner
# ----------------------------------------------------------------------
def test_transform_defers_models_with_missing_inputs(lake, tmp_path):
    """A model whose ref() input cannot be produced stays deferred —
    nothing is silently built or silently dropped."""
    manifest = _little_manifest(tmp_path, [
        {"name": "m_ok", "layer": "silver",
         "sql": "select 1 as x from (values (1), (2)) t(x)"},
        {"name": "m_missing", "layer": "silver",
         "sql": "select * from {{ ref('never_built') }}"},
    ])
    result = TransformRunner(lake, manifest).run()
    assert "m_ok" in result.built
    assert result.deferred == ["m_missing"]
    assert lake.tables() == ["m_ok"]


def test_transform_second_pass_picks_up_newly_available_input(lake, tmp_path):
    """Downstream models build on the next pass once their ref() materialises
    (mirrors the 2-pass transform / model→transform2 rhythm)."""
    manifest = _little_manifest(tmp_path, [
        {"name": "b", "layer": "gold", "sql": "select x * 2 as x from {{ ref('a') }}"},
        {"name": "a", "layer": "silver",
         "sql": "select t.x as x from (values (1), (2)) t(x)"},
    ])
    # even though b is declared first, topo order makes it ready after a
    # within the same runner.run()
    result = TransformRunner(lake, manifest).run()
    assert result.built == ["a", "b"]
    assert result.deferred == []
    assert sorted(lake.table("b").read()["x"]) == [2, 4]


def test_transform_cycle_raises(lake, tmp_path):
    manifest = _little_manifest(tmp_path, [
        {"name": "a", "layer": "silver", "sql": "select * from {{ ref('b') }}"},
        {"name": "b", "layer": "silver", "sql": "select * from {{ ref('a') }}"},
    ])
    with pytest.raises(ValueError, match="cycle"):
        topo_sort(TransformRunner(lake, manifest).models)


def test_transform_sql_error_raises_with_model_name(lake, tmp_path):
    manifest = _little_manifest(tmp_path, [
        {"name": "bad", "layer": "silver", "sql": "select from nowhere"},
    ])
    with pytest.raises(RuntimeError, match="model 'bad' failed"):
        TransformRunner(lake, manifest).run()


def test_transform_overwrite_semantics(lake, tmp_path):
    """Models rebuild idempotently: a second run overwrites, it must not
    duplicate the table or its rows."""
    manifest = _little_manifest(tmp_path, [
        {"name": "m", "layer": "silver",
         "sql": "select 1 as x from (values (1)) t(x)"},
    ])
    TransformRunner(lake, manifest).run()
    result = TransformRunner(lake, manifest).run()
    assert result.built == ["m"]
    assert lake.tables() == ["m"]
    assert lake.table("m").row_count() == 1


# ----------------------------------------------------------------------
# GoldLayer
# ----------------------------------------------------------------------
def test_gold_read_all_partial_marts(gold_weeks, lake):
    """read_all must degrade gracefully: return just the marts that exist,
    never raise because one mart is absent."""
    lake.table("demand_weekly").append(gold_weeks["demand_weekly"], message="t")
    lake.table("skill_demand_weekly").append(
        gold_weeks["skill_demand_weekly"], message="t")
    gold = GoldLayer(lake).read_all()
    assert set(gold) == {"demand_weekly", "skill_demand_weekly"}
    assert GoldLayer(lake).summary() == {"demand_weekly": 8,
                                         "skill_demand_weekly": 16}


# ----------------------------------------------------------------------
# Pipeline.run
# ----------------------------------------------------------------------
@pytest.fixture()
def pipeline_cfg(tmp_path):
    return Config({
        "storage": {
            "root": str(tmp_path / "data"),
            "bronze": str(tmp_path / "bronze"),
            "silver": str(tmp_path / "silver"),
            "warehouse": str(tmp_path / "warehouse.duckdb"),
            "vectors": str(tmp_path / "vectors"),
            "episodes": str(tmp_path / "episodes"),
        },
        # keep synthetic ingestion tiny: these tests rerun it many times
        "ingestion": {"mode": "offline", "lookback_days": 7,
                      "sources": {"synthetic": {"postings_per_day": 5,
                                                "articles_per_day": 2}}},
    }, root=tmp_path)


def test_pipeline_run_single_stage_and_stage_names(pipeline_cfg):
    assert STAGES == ["ingest", "transform", "model", "trend", "report", "episode"]
    run = Pipeline(pipeline_cfg).run(stages=["ingest"])
    assert [o.stage for o in run.outcomes] == ["ingest"]
    assert run.ok
    assert run.summary().count("[OK ") == 1


def test_pipeline_unknown_stage_raises(pipeline_cfg):
    with pytest.raises(ValueError, match="unknown stage"):
        Pipeline(pipeline_cfg).run(stages=["dynasty"])


def test_pipeline_trend_artifacts_are_data_relative(pipeline_cfg, gold_weeks):
    pipeline = Pipeline(pipeline_cfg)
    lake = pipeline._open_lakehouse()
    for name, df in gold_weeks.items():
        lake.table(name).append(df, message="fixture")
    lake.close()

    detail = pipeline.stage_trend()

    assert detail["artifacts"] == {
        "trends_csv": "trends/trends.csv",
        "agenda_json": "trends/agenda.json",
        "records_json": "trends/records.json",
    }
    assert "C:\\\\" not in json.dumps(detail)


def test_pipeline_all_expands_to_every_stage(pipeline_cfg):
    """`run([])` / `"all"` expand to the full six-stage pipeline in order."""
    executed: list[str] = []

    def _make_stub(stage: str):
        def _stub(self):
            executed.append(stage)
            return {}
        return _stub

    p = Pipeline(pipeline_cfg)
    for stage in STAGES:
        setattr(p, f"stage_{stage}", types.MethodType(_make_stub(stage), p))
    run = p.run(stages=[])          # empty selection == run everything
    assert executed == list(STAGES)
    assert run.ok


def _boom(self):
    raise RuntimeError("boom")


def test_pipeline_stop_on_first_failure(pipeline_cfg):
    """A failing stage short-circuits the run: later stages never execute."""
    p = Pipeline(pipeline_cfg)
    p.stage_model = types.MethodType(_boom, p)
    result = p.run(stages=["ingest", "model", "trend"])
    assert [o.stage for o in result.outcomes] == ["ingest", "model"]
    assert result.outcomes[0].ok is True
    assert result.outcomes[1].ok is False
    assert result.outcomes[1].error == "boom"
    assert result.summary()  # error surfaces in the human summary
    assert not result.ok


def test_pipeline_manifest_rolls_to_last_20(pipeline_cfg):
    p = Pipeline(pipeline_cfg)
    for _ in range(25):
        p.run(stages=["ingest"])
    state = json.loads(p.manifest_path.read_text(encoding="utf-8"))
    assert len(state["runs"]) == 20       # rolling window, oldest dropped
    assert state["runs"][-1]["stages"][0]["stage"] == "ingest"  # newest last


def test_pipeline_corrupt_manifest_recovered(pipeline_cfg):
    root = pipeline_cfg.ensure("storage.root")
    root.joinpath("manifest.json").write_text("{not json", encoding="utf-8")
    p = Pipeline(pipeline_cfg)                  # load must survive
    assert p._state == {"runs": []}
    assert (root / "manifest.json.corrupt").exists()  # kept aside, not lost


def test_pipeline_wrong_shape_manifest_reinitializes(pipeline_cfg):
    root = pipeline_cfg.ensure("storage.root")
    root.joinpath("manifest.json").write_text(json.dumps({"runs": "nah"}),
                                              encoding="utf-8")
    p = Pipeline(pipeline_cfg)
    assert p._state == {"runs": []}


# ----------------------------------------------------------------------
# ingestion fallback
# ----------------------------------------------------------------------
def test_online_ingest_falls_back_per_source(monkeypatch, pipeline_cfg, lake):
    """Online mode with a broken jobs API must still land bronze rows via
    the synthetic backfill — a failed source never breaks the pipeline."""
    import nlake.ingest.runner as ingest_runner

    class BrokenJobs:
        name = "jobs_api"

        def __init__(self, **_):
            pass

        def fetch(self):
            raise RuntimeError("connection refused")

    monkeypatch.setattr(ingest_runner, "JobsApiSource", BrokenJobs)
    pipeline_cfg.raw["ingestion"] = {
        "mode": "online",
        "lookback_days": 14,
        "sources": {
            "jobs_api": {"enabled": True},
            "labour_stats": {"enabled": False},
            "news_rss": {"enabled": False},
            "synthetic": {"seed": 42, "postings_per_day": 6,
                          "articles_per_day": 2},
        },
    }
    from nlake.lakehouse.bronze import BronzeLayer
    report = run_ingestion(pipeline_cfg, BronzeLayer(lake))
    # the failing source is recorded as failed…
    assert any(r.source == "jobs_api" and not r.ok for r in report.results)
    # …but bronze still got postings via synthetic backfill
    assert "raw_postings" in report.backfilled_tables
    assert lake.table("raw_postings").row_count() > 0
