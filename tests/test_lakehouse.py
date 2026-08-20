"""Lakehouse core: append/overwrite, time travel, schema pinning."""
from __future__ import annotations

import pandas as pd
import pytest

from nlake.lakehouse.storage import Lakehouse, SchemaError


def test_append_and_read(lake, sample_df):
    t = lake.table("postings")
    snap = t.append(sample_df, message="batch 1")
    assert snap.version == 1
    assert t.row_count() == 3
    assert t.read().shape[0] == 3

    more = pd.DataFrame({
        "posting_id": ["p4"], "title": ["DevOps"], "salary": [80000.0]})
    t.append(more, message="batch 2")
    assert t.row_count() == 4
    assert t.current.version == 2


def test_time_travel(lake, sample_df):
    t = lake.table("postings")
    t.append(sample_df, message="v1")
    t.append(sample_df.head(1), message="v2")
    assert t.read(version=1).shape[0] == 3
    assert t.read(version=2).shape[0] == 4
    assert t.read().shape[0] == 4      # current == v2
    assert [s.version for s in t.snapshots()] == [1, 2]


def test_overwrite_replaces(lake, sample_df):
    t = lake.table("postings")
    t.append(sample_df)
    t.overwrite(sample_df.head(1), message="compact")
    assert t.row_count() == 1
    # time travel still works across an overwrite
    assert t.read(version=1).shape[0] == 3


def test_schema_pinning_rejects_missing_column(lake, sample_df):
    t = lake.table("postings")
    t.append(sample_df)
    bad = pd.DataFrame({"posting_id": ["x"], "title": ["y"]})  # no salary
    with pytest.raises(SchemaError):
        t.append(bad)


def test_reopen_table_persists(lake, sample_df):
    t = lake.table("postings")
    t.append(sample_df, message="persist me")
    t2 = Lakehouse(root=lake.root,
                   warehouse_path=lake.warehouse_path).table("postings")
    assert t2.row_count() == 3
    assert t2.current.message == "persist me"


def test_duckdb_registration(lake, sample_df):
    lake.table("postings").append(sample_df)
    con = lake.connect()
    n = con.execute("select count(*) from postings").fetchone()[0]
    assert n == 3
    rows = con.execute(
        "select posting_id from postings where salary > 50000"
    ).fetchall()
    assert {r[0] for r in rows} == {"p1", "p2"}
    lake.close()
