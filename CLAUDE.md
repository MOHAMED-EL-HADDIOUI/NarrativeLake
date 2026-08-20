# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

NarrativeLake — "big data in, documentary out": continuously ingests job postings, labour statistics and news, mines them for trends, and weekly auto-produces a narrated video report in which **every claim is traceable back to ingested data**. The running topic is AI-and-jobs, but the platform is topic-agnostic.

## Commands

```bash
pip install -e ".[dev]"              # install (CI matrix: Python 3.11/3.12)
python -m nlake run all              # full pipeline (~4 min offline)
python -m nlake run ingest model     # any subset; stages: ingest transform model trend report episode
python -m nlake -v run ingest        # -v/--verbose → DEBUG logging; -h on any subcommand for help
python -m nlake status               # last run summary + lakehouse table row counts
pytest -q                            # all tests (offline, temp lakehouses)
pytest tests/test_rag.py::test_verify_claims_counts   # single test
ruff check nlake dashboard tests     # lint (non-blocking in CI)
streamlit run dashboard/app.py       # dashboard on :8501
make pipeline | test | dashboard | clean   # Makefile wrappers (clean wipes data/)
docker compose up -d                 # full prod stack (MinIO, Redpanda, Qdrant, ClickHouse, Airflow, Prometheus, Grafana)
```

`python -m nlake` and the installed console entry point `nlake` are equivalent (`[project.scripts] nlake = "nlake.cli:main"`). Requires Python 3.10+ (CI matrix: 3.11/3.12).

Optional extras: `[streaming]` kafka-python · `[providers]` anthropic/openai · `[voice]` elevenlabs · `[ui]` streamlit · `[airflow]`, `[spark]`. Pillow comes in transitively via matplotlib — `nlake/creative` imports PIL directly.

## Offline-first design

Default config is fully offline: `ingestion.mode: offline` (deterministic synthetic firehose, seed 42), `llm.provider: local`, `tts.provider: local` — zero network, zero keys. Online mode (`ingestion.mode: online` in `config.yaml` + keys in `.env`, see `.env.example`) hits Adzuna/ONS/RSS with **per-source synthetic fallback**. The rule: a missing key, offline machine, or absent binary must degrade the pipeline, never break it.

## Architecture

Six stages in `nlake/pipeline.py::Pipeline`: `ingest → transform → model → trend → report → episode`. Runs stop on first failure; every run appends to `data/manifest.json` (rolling last-20), which `nlake status` and the dashboard read.

### Lakehouse (`nlake/lakehouse/`)
- `storage.py::LakeTable` implements Delta/Iceberg semantics on plain disk: immutable parquet part files + append-only `_log.json` JSONL transaction log + `_current.json` pointer + Arrow schema pinned at first write. Commits are atomic (`_current.json` written last); `read(version=n)` gives time travel; writes are coerced to the pinned schema (`SchemaError` on missing column).
- Bronze (`data/bronze`: append-only, stamped `source`/`batch_id`/`landed_at`) and silver/gold (`data/silver`) are **separate lakehouse roots**; `nlake status` enumerates both. Gold marts are plain tables in the silver/gold root, read as DataFrames through `gold.py::GoldLayer` (`read(name)`/`read_all()` over the `GOLD_TABLES` whitelist) by the trend engine, RAG retriever, and dashboard.
- `dbt/manifest.yaml` declares versioned silver/gold SQL models with `{{ source('x') }}` / `{{ ref('x') }}`; `transforms.py` resolves deps, topologically sorts, executes in DuckDB, materializes with **overwrite semantics** (models are idempotent rebuilds; bronze stays the immutable record).
- **2-pass execution**: gold models that join NLP outputs (`skill_demand_weekly`, `topic_heat_weekly` need `posting_skills`/`posting_topics`) are deferred on pass 1 and rebuilt right after the `model` stage — this is why `pipeline.py` invokes the transform runner twice.

### Grounding gate (`nlake/rag/`) — the core invariant
`EvidenceRetriever` assembles an `EvidencePack` per story (gold aggregates + latest weekly rows + top-k vector-store exemplars); every chunk gets a stable `[E#]` handle with provenance. The writer (local template or LLM) must cite `[E#]` for every quantitative claim; `verify_claims` re-checks each citation exists **and contains the number quoted**, and failing claims are **cut, not kept** when `rag.require_provenance: true` (the default). Packs with no evidence are dropped before writing. Coverage (verified ÷ total claims) is stamped into report JSON, the episode manifest, and the dashboard. Never weaken this gate or emit numbers without citations.

### Trend engine (`nlake/analytics/`)
`detect_trends` scores every gold weekly series: growth_pct (2nd vs 1st half of window), Kendall τ-b (monotonicity), robust MAD z-score (latest-week anomaly) → classify rising/falling/spike/stable → newsworthiness score → `agenda.py::select_agenda` picks top-k `Story` objects. **Invariant**: `Story` carries only headline fields; full metrics live on `TrendRecord` in `TrendsReport.records`; downstream stages match back by `(kind, name)` via `pipeline.py::_records_for`.

### NLP (`nlake/nlp/`)
Gazetteer skill extraction → `posting_skills`; lightweight entity extraction; TF-IDF + seeded NMF topics (`n_topics: 8`) → `posting_topics`; `HashingEmbedder` (256-d, deterministic, zero-model) into parquet-backed vector stores (`data/vectors/{postings,news}`, brute-force cosine). All behind adapter interfaces the hosted versions (sentence-transformers, Qdrant) would implement.

### Creative (`nlake/creative/`)
Script (fixed grammar: `cold_open` → one scene per agenda story → `sign_off`) → local TTS WAV per scene with per-word timings (drive `captions.srt`) → PIL motion-graphics frames with animated charts of the cited gold series → ffmpeg H.264 MP4 with **MJPEG-AVI fallback**. Episode bundle: `data/episodes/ep-<ts>/` (video, narration, captions, script.json, report.md|json, manifest.json with provenance + grounding coverage).

## Configuration

Single source of truth: `config.yaml`, with `${ENV_VAR:default}` expansion from environment/`.env` (`nlake/config.py`, which also loads `.env`). Read via `load_config()` → `cfg.get("rag.top_k")`, `cfg.section("ingestion")`, `cfg.path("storage.silver")`, `cfg.ensure(...)`. Paths are relative to repo root.

## Testing

Tests run offline and build throwaway lakehouses via `tests/conftest.py` fixtures (`lake` = temp Lakehouse; `gold_weeks` = 8 weekly marts with one planted rising and one falling skill). Determinism is a requirement: seeded NMF, the deterministic hashing embedder, and `seed: 42` must keep reruns byte-identical — any change that touches synthetic ingestion, NMF/embeddings, or trend detection must preserve that property.

## Repo notes

- Heavyweight stack is deliberately substituted with local equivalents behind the same adapter interfaces (pandas/Arrow ↔ Spark, DuckDB ↔ ClickHouse, parquet vector store ↔ Qdrant); `docker-compose.yml` wires the production infra around the *same* code.
- `md.md` is the original project brief; `docs/ARCHITECTURE.md` is the detailed architecture reference.
- CI (`.github/workflows/ci.yml`): lint + tests + **full offline end-to-end run**, asserting an episode bundle and `data/report/report.md` exist afterwards.
- `airflow/dags/narrative_lake_dag.py` mirrors the six stage names exactly; keep task names in sync if stages change.
