# AGENTS.md — NarrativeLake

## Commands (verified, exact)

```bash
pip install -e ".[dev]"                 # local dev install (Python >=3.10, CI matrix 3.11/3.12)
pip install -r requirements.lock        # CI pins via lockfile, then: pip install -e . --no-deps
pip install -e . --no-deps              #  ^ lockfile is resolved by `make lock` (pip-compile)

python -m nlake run all                 # full offline pipeline (~4 min, deterministic seed 42)
python -m nlake run ingest transform    # any subset; stages: ingest transform model trend report episode
python -m nlake -v run ingest           # -v = DEBUG logging; python -m nlake == `nlake` entry point
python -m nlake status                  # last run from data/manifest.json + bronze/silver row counts

pytest -q                               # all tests offline, temp lakehouses
pytest tests/test_rag.py -k test_verify_claims -v  # single test / keyword filter

ruff check nlake dashboard tests        # lint only; CI runs `|| true` (non-blocking)

streamlit run dashboard/app.py          # dashboard :8501 direct; compose gateway is :8500 -> dashboard
make pipeline | test | dashboard | clean  # clean = rm -rf data && mkdir -p data (regenerable, gitignored)
docker compose up -d                    # full prod stack (needs .env — see .env.example)
```

CI (`.github/workflows/ci.yml`): `ruff || true` → `detect-secrets-hook --baseline .secrets.baseline` (blocking) → `semgrep scan --config p/ci --config p/dockerfile --config p/docker-compose` → `pytest -q` → `pip-audit --strict` → `python -m nlake run all` → verify `data/report/report.{md,json}` + `data/episodes/ep-*/manifest.json` + playable `video.mp4` (fallback `video.avi`) exist → upload artifacts + CycloneDX SBOM from `requirements.lock`.

## Architecture — what agents get wrong

**Pipeline is `nlake/pipeline.py::Pipeline` — 6 stages, 2-pass transform:**
`ingest → transform → model → trend → report → episode`. Stages stop on first failure; every run appends to `data/manifest.json` (rolling last 20, corrupt file moved to `.json.corrupt`).

**2-pass transform is the #1 gotcha:** `nlake/lakehouse/transforms.py::TransformRunner` runs `dbt/manifest.yaml` twice. Pass 1 builds silver + gold tables whose deps are ready; gold models joining NLP outputs (`skill_demand_weekly` needs `posting_skills`, `topic_heat_weekly` needs `posting_topics`) are *deferred* and built on pass 2 after `NlpStage` (called inside `stage_model`). Editing `dbt/manifest.yaml` without accounting for this produces empty marts.

**Lakehouse (`nlake/lakehouse/storage.py::LakeTable`):**
- Two roots: `data/bronze` (immutable append-only, stamped `source`/`batch_id`/`landed_at`) and `data/silver` (silver+gold share this root; `config.yaml: storage.gold` is historical — gold tables live under silver). `Lakehouse` wraps DuckDB views over parquet part files.
- Per-table layout: `data/<table>/data/part-*.parquet` + `_log.json` (JSONL tx log) + `_current.json` (atomic pointer) + `_schema.arrow` (pinned at first write). `read(version=n)` is time travel; `overwrite` is idempotent rebuild (transforms), `append` is bronze landings.
- Schema is pinned on first write — missing columns raise `SchemaError`, extra cols coerced. Two concurrent writers on one root raise `ConcurrencyError` (file `_commit.lock` via `O_EXCL`); DuckDB also locks `warehouse.duckdb`. This repo lives under OneDrive — `O_EXCL` is unreliable on synced/network FS; run pipeline on a local non-synced path if you hit spurious lock errors.

**Grounding gate (`nlake/rag/`):** `EvidenceRetriever.gather()` builds `EvidencePack` per story (gold aggregates + `series_row` + top-k vector-store exemplars, each with stable `[E#]`). `verify_claims` checks every citation resolves AND every number quoted exists in cited evidence. With `rag.require_provenance: true` (default) unverified claims are **cut**, coverage stamped into report/episode manifest/dashboard. Never emit numbers without `[E#]` or weaken this flag.

**Trend engine (`nlake/analytics/`):** `detect_trends` scores every gold weekly series (growth %, Kendall τ-b, robust MAD z). `Story` carries only headline fields; full metrics live on `TrendRecord` in `TrendsReport.records` — downstream matches by `(kind, name)` via `pipeline.py::_records_for`.

**NLP (`nlake/nlp/pipeline.py::NlpStage`):** gazetteer `posting_skills` + seeded NMF (`n_topics: 8`) `posting_topics` + `HashingEmbedder` (256-d deterministic) into `data/vectors/{postings,news}` (parquet, brute-force cosine). All behind adapter interfaces — hosted replacements (sentence-transformers/Qdrant) plug same interface.

**Creative (`nlake/creative/`):** fixed script grammar `cold_open → per-story scenes → sign_off` → local TTS WAV + per-word timings → `captions.srt` → PIL motion-graphics → ffmpeg H.264 `video.mp4` with MJPEG-AVI fallback. Bundle `data/episodes/ep-YYYYMMDD-HHMMSS/` contains video, narration, captions, `script.json`, `report.md/json`, `manifest.json` (provenance).

## Configuration

- Single source: `config.yaml`. Loaded by `nlake/config.py::load_config()` → `cfg.get("rag.top_k")` / `cfg.section()` / `cfg.path()` / `cfg.ensure()`. Paths relative to repo root.
- `${ENV_VAR:default}` expanded from env / `.env` (minimal loader, `setdefault` semantics). Online mode: set `ingestion.mode: online` + keys in `.env`; per-source synthetic fallback means missing keys degrade, never break. Offline defaults (`ingestion.mode: offline`, `llm.provider: local`, `tts.provider: local`) must stay runnable with zero network/keys.

## Testing

- Fixtures in `tests/conftest.py`: `lake` = temp `Lakehouse` on `tmp_path`; `gold_weeks` = 8 weeks with one rising + one falling skill. Tests must use these — never read/write repository `data/`.
- Determinism is required: synthetic seed `42` + seeded NMF + deterministic `HashingEmbedder` must keep reruns byte-identical. Changing ingestion/NMF/embeddings/trends must preserve it.
- Suites: `tests/test_{lakehouse,ingest,trends,rag,creative,orchestration,gateway,adversarial,security}.py` (34 tests). Run focused group via `pytest tests/test_trends.py -q`.

## Layout & conventions

```
nlake/ingest/          sources (Adzuna/ONS/RSS/synthetic), bronze landing, Kafka emitter
nlake/lakehouse/       storage.py (LakeTable), bronze.py, gold.py (GOLD_TABLES whitelist), transforms.py
nlake/nlp/             skills, topics, embeddings, vector store
nlake/analytics/       trends.py, agenda.py (select_agenda)
nlake/rag/             retriever.py, report.py (verify_claims), llm.py adapters
nlake/creative/        script, TTS, visuals, video encoder, episode.py
nlake/pipeline.py      stage orchestration + manifest
nlake/cli.py           python -m nlake run|status  (also `nlake` console script)
nlake/gateway.py       auth gateway for compose (port 8500 → dashboard 8501)
dbt/manifest.yaml      versioned SQL models ({{ source() }}/{{ ref() }}, topo-sorted, DuckDB)
dashboard/app.py       Streamlit archive (read-only, .streamlit/config.toml theme)
airflow/dags/narrative_lake_dag.py  weekly DAG — task_ids mirror pipeline stages exactly
observability/         Prometheus + Grafana provisioning
docker-compose.yml     MinIO/Redpanda/Qdrant/ClickHouse/pipeline/Airflow/dashboard/gateway/Prometheus/Grafana (all 127.0.0.1-bound, lake-data volume)
```

- Keep stage code inside its package boundary; `dbt/manifest.yaml` owns transform SQL, not Python.
- Prefer existing Pydantic models / adapter interfaces over dicts. Run `ruff check` before PR.
- `airflow/dags` task names must stay in sync with `STAGES` in `pipeline.py`.

## Security & invariants to preserve

- `config.yaml` is the only config; secrets only in `.env` (see `.env.example`), never committed. `.gitignore` covers `data/`, `.env`, `.claude/`.
- Do not weaken `rag.require_provenance` and do not emit quantitative claims without `[E#]` — CI and `report.json` enforce it.
- `detect-secrets` baseline `.secrets.baseline` has one allowlisted regex literal in `nlake/ingest/base.py:25` — do not add real secrets to suppress it.
- `requirements.lock` is the deploy closure; refresh via `make lock`. `pip-audit --strict` is blocking in CI.
- `data/` is regenerable and `.gitignore`d — `make clean` deletes it deliberately.
