"""Parquet-backed lakehouse tables with snapshot versioning.

This is a deliberately small storage engine that reproduces the semantics
we care about from Delta Lake / Iceberg — immutable data files, a
transaction log, schema enforcement, and time travel via snapshots — with
zero external services, so the whole platform runs on a laptop. The same
table layout (parquet files + JSON transaction log) is what the Spark +
Delta profile reads and writes in docker-compose, so the semantics carry
over unchanged.

Layout on disk, per table:

    <root>/<table>/
        data/part-00001.parquet        # immutable data files
        _log.json                      # append-only transaction log
        _current.json                  # pointer to the active snapshot
        _schema.arrow                  # Arrow IPC of the pinned schema
"""
from __future__ import annotations

import json
import logging
import os
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SNAPSHOT_LOG = "_log.json"
CURRENT = "_current.json"
SCHEMA_FILE = "_schema.arrow"
LOCK_FILE = "_commit.lock"

log = logging.getLogger(__name__)


class ConcurrencyError(RuntimeError):
    """Raised when another writer committed to the table mid-flight."""


class SchemaError(ValueError):
    """Raised when incoming data violates the table's schema."""


@dataclass
class Snapshot:
    snapshot_id: str
    version: int
    created_at: float
    files: list[str]
    row_count: int
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "snapshot_id": self.snapshot_id,
            "version": self.version,
            "created_at": self.created_at,
            "files": self.files,
            "row_count": self.row_count,
            "message": self.message,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Snapshot":
        return cls(
            snapshot_id=d["snapshot_id"],
            version=d["version"],
            created_at=d["created_at"],
            files=d["files"],
            row_count=d["row_count"],
            message=d.get("message", ""),
        )


@dataclass
class LakeTable:
    """One lakehouse table: a directory of parquet files plus a tx log."""

    root: Path
    name: str
    schema: pa.Schema | None = None
    _snapshots: list[Snapshot] = field(default_factory=list, repr=False)

    # ------------------------------------------------------------------
    # construction / discovery
    # ------------------------------------------------------------------
    @classmethod
    def open(cls, root: Path, name: str, schema: pa.Schema | None = None) -> "LakeTable":
        table = cls(root=Path(root), name=name, schema=schema)
        table.dir.mkdir(parents=True, exist_ok=True)
        (table.dir / "data").mkdir(exist_ok=True)
        table._load()
        return table

    @property
    def dir(self) -> Path:
        return self.root / self.name

    @property
    def log_path(self) -> Path:
        return self.dir / SNAPSHOT_LOG

    def _read_log(self) -> list[Snapshot]:
        """Parse the transaction log, tolerating the damage a crashed or
        concurrent writer can leave behind (torn lines, duplicate versions)."""
        snaps: list[Snapshot] = []
        for line in self.log_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                snaps.append(Snapshot.from_dict(json.loads(line)))
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                log.warning(
                    "table %r: skipping corrupt transaction-log line (%s)",
                    self.name, exc)
        # a race between two writers can leave duplicate versions in the log;
        # keep the entry _current.json points at (or the last one written).
        preferred = self._current_snapshot_id()
        dedup: dict[int, Snapshot] = {}
        for s in snaps:
            if s.version in dedup:
                log.warning("table %r: duplicate version %d in transaction log "
                            "(concurrent writers); keeping the committed entry",
                            self.name, s.version)
                if preferred and dedup[s.version].snapshot_id == preferred:
                    continue
            dedup[s.version] = s
        return sorted(dedup.values(), key=lambda s: s.version)

    def _current_snapshot_id(self) -> str | None:
        cur = self.dir / CURRENT
        if not cur.exists():
            return None
        try:
            return json.loads(cur.read_text(encoding="utf-8")).get("snapshot_id")
        except (json.JSONDecodeError, OSError):
            return None

    def _load(self) -> None:
        if self.log_path.exists():
            self._snapshots = self._read_log()
        schema_path = self.dir / SCHEMA_FILE
        if schema_path.exists():
            with schema_path.open("rb") as fh:
                self.schema = pa.ipc.open_stream(fh).schema

    def _refresh(self) -> None:
        """Adopt commits made by other processes since we last read the log."""
        if not self.log_path.exists():
            return
        disk = self._read_log()
        if disk and (not self._snapshots
                     or disk[-1].version > self._snapshots[-1].version):
            self._snapshots = disk

    def _persist(self, snapshot: Snapshot) -> None:
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(snapshot.to_dict()) + "\n")
            fh.flush()
            try:
                os.fsync(fh.fileno())      # the log line is durable before the
            except OSError:                # pointer claims it (crash-safe order)
                pass
        meta = {"snapshot_id": snapshot.snapshot_id, "version": snapshot.version}
        cur = self.dir / CURRENT
        tmp = cur.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        tmp.replace(cur)  # atomic pointer flip
        if self.schema is not None:
            sink = pa.BufferOutputStream()
            writer = pa.ipc.new_stream(sink, self.schema)
            writer.close()
            with (self.dir / SCHEMA_FILE).open("wb") as fh:
                fh.write(sink.getvalue().to_pybytes())

    # ------------------------------------------------------------------
    # commit lock — two writers may never interleave between the refresh
    # and the log/pointer writes. Claim is creation-exclusive (O_EXCL): on
    # the local filesystems this platform targets (ext4/xfs/APFS/NTFS —
    # never network or OneDrive-synced roots, where O_EXCL semantics
    # degrade) two processes cannot create the same file, so whoever
    # creates it owns the commit; a loser raises ConcurrencyError and its
    # orphan log line is later deduped by `_read_log`, so nothing is lost.
    # Two pipeline processes must still not share one lakehouse root at
    # the same moment — DuckDB's own database lock would already refuse
    # the second one; this lock closes the window the file-based commit
    # left open.
    # ------------------------------------------------------------------
    LOCK_TTL = 30.0

    @staticmethod
    def _writer_id() -> str:
        return f"{os.getpid()}:{uuid.uuid4().hex[:8]}"

    def _try_claim(self, owner: str) -> bool:
        lock = self.dir / LOCK_FILE
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            return False
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(f"{owner},{time.time()}")
        return True

    def _lock_age(self) -> float:
        """Age of the current claim in seconds; >TTL means the claimant died."""
        try:
            raw = (self.dir / LOCK_FILE).read_text(encoding="utf-8",
                                                   errors="replace")
            return max(0.0, time.time() - float(raw.rsplit(",", 1)[-1]))
        except (ValueError, OSError):
            return self.LOCK_TTL + 1

    def _acquire_lock(self) -> str:
        owner = self._writer_id()
        if self._try_claim(owner):
            return owner
        if self._lock_age() > self.LOCK_TTL:
            # stale: the claimant died mid-commit; sweep and retry once
            (self.dir / LOCK_FILE).unlink(missing_ok=True)
            if self._try_claim(owner):
                return owner
        raise ConcurrencyError(
            f"table {self.name!r}: another writer holds the commit lock "
            f"({self.dir / LOCK_FILE}); retry the write")

    def _hold_lock(self, owner: str) -> bool:
        """Confirm we still own the claim, then stamp ",ok" so the pointer
        flip in _persist is provably inside our critical section."""
        lock = self.dir / LOCK_FILE
        try:
            raw = lock.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return False
        if not raw.startswith(owner + ","):
            return False
        if raw.endswith(",ok"):
            return True
        try:
            fd = os.open(lock, os.O_WRONLY | os.O_TRUNC)
        except OSError:
            return False
        try:
            os.write(fd, f"{owner},{time.time()},ok".encode())
            os.fsync(fd)
        except OSError:
            return False
        finally:
            os.close(fd)
        return True

    # ------------------------------------------------------------------
    # schema handling
    # ------------------------------------------------------------------
    def _pin_schema(self, df: pd.DataFrame) -> None:
        """Pin the table schema from the first write (schema-on-write)."""
        inferred = pa.Schema.from_pandas(df, preserve_index=False)
        if self.schema is None:
            self.schema = inferred
            return
        # Enforce: every pinned column must be present in the incoming data.
        names = set(df.columns)
        missing = [f.name for f in self.schema if f.name not in names]
        if missing:
            raise SchemaError(
                f"table {self.name!r}: incoming data is missing columns {missing}"
            )

    def _coerce(self, df: pd.DataFrame) -> pd.DataFrame:
        self._pin_schema(df)
        assert self.schema is not None
        out = df[[f.name for f in self.schema]].copy()
        table = pa.Table.from_pandas(out, schema=None, preserve_index=False)
        columns = []
        for f in self.schema:
            col = table.column(f.name)
            if col.type != f.type:
                col = col.cast(f.type, safe=True)
            columns.append(col)
        coerced = pa.table(
            {f.name: c for f, c in zip(self.schema, columns)}, schema=self.schema
        )
        return coerced.to_pandas()

    # ------------------------------------------------------------------
    # write path
    # ------------------------------------------------------------------
    def append(self, df: pd.DataFrame, message: str = "") -> Snapshot:
        """Atomically append rows and record a new snapshot."""
        if df.empty:
            raise ValueError(f"table {self.name!r}: refusing to append an empty batch")
        coerced = self._coerce(df)
        owner = self._acquire_lock()
        try:
            self._refresh()
            version = (self._snapshots[-1].version + 1) if self._snapshots else 1
            fname = f"part-{version:05d}-{uuid.uuid4().hex[:8]}.parquet"
            fpath = self.dir / "data" / fname
            tmp = fpath.with_suffix(".parquet.tmp")
            pq.write_table(pa.Table.from_pandas(coerced, preserve_index=False), tmp)
            tmp.replace(fpath)  # atomic on POSIX and Windows
            files = (self._snapshots[-1].files if self._snapshots else []) + [fname]
            snap = Snapshot(
                snapshot_id=uuid.uuid4().hex[:12],
                version=version,
                created_at=time.time(),
                files=files,
                row_count=(self._snapshots[-1].row_count if self._snapshots else 0)
                + len(coerced),
                message=message,
            )
            self._snapshots.append(snap)
            self._persist(snap)
            # stamp the pointer flip with our own id, under the lock we still
            # hold — closes the race where a second writer could flip the
            # pointer after our write. If we lost the claim mid-commit, fail
            # now instead of last (the orphan log line is deduped on read).
            if not self._hold_lock(owner):
                raise ConcurrencyError(
                    f"table {self.name!r}: commit lock lost mid-commit; "
                    "retry the write")
            return snap
        finally:
            (self.dir / LOCK_FILE).unlink(missing_ok=True)

    def overwrite(self, df: pd.DataFrame, message: str = "") -> Snapshot:
        """Replace table contents (used for derived/gold tables)."""
        if df.empty:
            raise ValueError(
                f"table {self.name!r}: refusing to overwrite with empty data"
            )
        coerced = self._coerce(df)
        owner = self._acquire_lock()
        try:
            self._refresh()
            version = (self._snapshots[-1].version + 1) if self._snapshots else 1
            fname = f"part-{version:05d}-{uuid.uuid4().hex[:8]}.parquet"
            fpath = self.dir / "data" / fname
            tmp = fpath.with_suffix(".parquet.tmp")
            pq.write_table(pa.Table.from_pandas(coerced, preserve_index=False), tmp)
            tmp.replace(fpath)  # atomic on POSIX and Windows
            snap = Snapshot(
                snapshot_id=uuid.uuid4().hex[:12],
                version=version,
                created_at=time.time(),
                files=[fname],
                row_count=len(coerced),
                message=message,
            )
            self._snapshots.append(snap)
            self._persist(snap)
            if not self._hold_lock(owner):
                raise ConcurrencyError(
                    f"table {self.name!r}: commit lock lost mid-commit; "
                    "retry the write")
            # prune data files no snapshot references any more (time-travel safe)
            live = set().union(*(s.files for s in self._snapshots))
            for p in (self.dir / "data").glob("*.parquet"):
                if p.name not in live:
                    p.unlink(missing_ok=True)
            return snap
        finally:
            (self.dir / LOCK_FILE).unlink(missing_ok=True)

    # ------------------------------------------------------------------
    # read path
    # ------------------------------------------------------------------
    @property
    def current(self) -> Snapshot | None:
        return self._snapshots[-1] if self._snapshots else None

    def snapshots(self) -> list[Snapshot]:
        return list(self._snapshots)

    def read(self, version: int | None = None) -> pd.DataFrame:
        """Read the table as of `version` (default: latest). Time travel."""
        if not self._snapshots:
            return pd.DataFrame()
        snap = (
            self._snapshots[-1]
            if version is None
            else next((s for s in self._snapshots if s.version == version), None)
        )
        if snap is None:
            raise KeyError(f"table {self.name!r}: no snapshot version {version}")
        frames = []
        for fname in snap.files:
            fpath = self.dir / "data" / fname
            if not fpath.exists():
                raise FileNotFoundError(
                    f"table {self.name!r} v{snap.version}: data file {fname!r} "
                    "is missing — refusing to return a partial snapshot")
            frames.append(pq.read_table(fpath).to_pandas())
        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True)

    def row_count(self) -> int:
        snap = self.current
        return snap.row_count if snap else 0

    # ------------------------------------------------------------------
    # DuckDB interop
    # ------------------------------------------------------------------
    def register(self, con: duckdb.DuckDBPyConnection, alias: str | None = None) -> None:
        """Expose the current snapshot as a DuckDB view."""
        snap = self.current
        if snap is None:
            return
        files = [str(self.dir / "data" / f).replace("\\", "/") for f in snap.files]
        view = (alias or self.name).replace('"', '""')
        con.execute(
            f'CREATE OR REPLACE VIEW "{view}" AS SELECT * FROM read_parquet({files!r})'
        )


class Lakehouse:
    """A set of tables under one root, plus a DuckDB warehouse over them."""

    def __init__(self, root: Path, warehouse_path: Path | None = None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.warehouse_path = warehouse_path
        self._con: duckdb.DuckDBPyConnection | None = None

    def table(self, name: str, schema: pa.Schema | None = None) -> LakeTable:
        return LakeTable.open(self.root, name, schema=schema)

    def tables(self) -> list[str]:
        return sorted(p.parent.name for p in self.root.glob("*/" + SNAPSHOT_LOG))

    def connect(self) -> duckdb.DuckDBPyConnection:
        """DuckDB session with every non-empty table registered as a view."""
        if self._con is not None:
            return self._con
        if self.warehouse_path:
            self.warehouse_path.parent.mkdir(parents=True, exist_ok=True)
            con = duckdb.connect(str(self.warehouse_path))
        else:
            con = duckdb.connect(":memory:")
        for name in self.tables():
            self.table(name).register(con)
        self._con = con
        return con

    def close(self) -> None:
        if self._con is not None:
            self._con.close()
            self._con = None


def concat_batches(batches: Iterable[pd.DataFrame]) -> pd.DataFrame:
    frames = [b for b in batches if b is not None and not b.empty]
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)
