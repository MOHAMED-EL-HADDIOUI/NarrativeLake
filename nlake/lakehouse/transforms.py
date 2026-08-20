"""dbt-style transform runner.

Reads dbt/manifest.yaml, resolves `{{ source('x') }}` and `{{ ref('x') }}`
references, topologically sorts models, and materializes each one as a
lakehouse table (overwrite semantics) through DuckDB.

Two passes are expected per pipeline run: models whose inputs are not yet
materialized (e.g. NLP-derived tables produced by the `model` stage) are
deferred, and the runner performs a second pass at the end to pick them up.
Whatever still can't run is reported, not silently dropped.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from nlake.lakehouse.storage import Lakehouse

REF_RE = re.compile(r"\{\{\s*(source|ref)\(\s*'([^']+)'\s*\)\s*\}\}")


@dataclass
class Model:
    name: str
    layer: str
    sql: str
    description: str = ""
    deps: set[str] = field(default_factory=set)
    is_source_dep: set[str] = field(default_factory=set)

    def render(self, source_prefix: str = "src_", ref_prefix: str = "") -> str:
        def _sub(m: re.Match) -> str:
            kind, name = m.group(1), m.group(2)
            return f"{source_prefix}{name}" if kind == "source" else f"{ref_prefix}{name}"
        return REF_RE.sub(_sub, self.sql)


@dataclass
class TransformResult:
    built: list[str]
    deferred: list[str]
    row_counts: dict[str, int]
    snapshot_versions: dict[str, int]


def load_manifest(path: Path) -> tuple[list[str], list[Model]]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    sources = list(raw.get("sources", []))
    models: list[Model] = []
    for entry in raw.get("models", []):
        deps: set[str] = set()
        src_deps: set[str] = set()
        for kind, name in REF_RE.findall(entry["sql"]):
            (src_deps if kind == "source" else deps).add(name)
        models.append(
            Model(
                name=entry["name"],
                layer=entry.get("layer", "silver"),
                sql=entry["sql"],
                description=entry.get("description", ""),
                deps=deps,
                is_source_dep=src_deps,
            )
        )
    return sources, models


def topo_sort(models: list[Model]) -> list[Model]:
    by_name = {m.name: m for m in models}
    order: list[Model] = []
    seen: set[str] = set()
    visiting: set[str] = set()

    def visit(m: Model) -> None:
        if m.name in seen:
            return
        if m.name in visiting:
            raise ValueError(f"cycle detected at model {m.name!r}")
        visiting.add(m.name)
        for dep in sorted(m.deps):
            if dep in by_name:
                visit(by_name[dep])
        visiting.discard(m.name)
        seen.add(m.name)
        order.append(m)

    for m in models:
        visit(m)
    return order


class TransformRunner:
    def __init__(self, lakehouse: Lakehouse, manifest_path: Path,
                 sources_lakehouse: Lakehouse | None = None):
        self.lh = lakehouse
        # bronze zone lives in a separate lakehouse root; its tables are the
        # `source(...)` inputs for silver models, so register them into the
        # same DuckDB session.
        self.sources_lh = sources_lakehouse
        self.sources, self.models = load_manifest(manifest_path)

    def _available_inputs(self) -> set[str]:
        names = set(self.lh.tables())
        if self.sources_lh is not None:
            con = self.lh.connect()
            for name in self.sources_lh.tables():
                self.sources_lh.table(name).register(con)
                names.add(name)
        return names

    def run(self) -> TransformResult:
        con = self.lh.connect()
        available = self._available_inputs()
        built: list[str] = []
        deferred: list[str] = []
        row_counts: dict[str, int] = {}
        versions: dict[str, int] = {}

        ordered = topo_sort(self.models)
        pending = list(ordered)

        for _pass in range(2):
            still_pending: list[Model] = []
            for model in pending:
                ready = all(
                    d in available for d in model.deps | model.is_source_dep
                )
                if not ready:
                    still_pending.append(model)
                    continue
                rendered = model.render(source_prefix="", ref_prefix="")
                try:
                    df = con.execute(rendered).fetchdf()
                except Exception as exc:  # surface SQL errors clearly
                    raise RuntimeError(
                        f"model {model.name!r} failed: {exc}\n--- SQL ---\n{rendered}"
                    ) from exc
                if df.empty:
                    still_pending.append(model)
                    continue
                table = self.lh.table(model.name)
                snap = table.overwrite(df, message=f"dbt model {model.name}")
                table.register(con)
                available.add(model.name)
                built.append(model.name)
                row_counts[model.name] = len(df)
                versions[model.name] = snap.version
            pending = still_pending
            if not pending:
                break

        # final state: anything still pending is genuinely deferred
        for model in pending:
            deferred.append(model.name)

        return TransformResult(built=built, deferred=deferred,
                               row_counts=row_counts, snapshot_versions=versions)
