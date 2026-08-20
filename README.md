# NarrativeLake

**Big data in, documentary out.** An end-to-end platform that continuously ingests
job postings, labour statistics and news, mines them for real trends, and every
week auto-produces a short narrated video reporting what is actually happening —
with **every claim traceable back to the ingested data**, never the model making
it up.

The running topic: *"Is AI actually replacing jobs — and where, right now?"*
Swap the topic later and the system still works the same way: it's a platform,
not a one-off video.

---

## What it does

```
job postings / labour stats / news RSS / synthetic firehose
        │                     (Kafka-optional streaming)
        ▼
┌─────────────── LAKEHOUSE (Delta/Iceberg-style) ───────────────┐
│  bronze (immutable landings) → silver (cleaned, typed) →      │
│  gold (analytics marts)   + dbt-style versioned transforms    │
│  + DuckDB analytics warehouse + time-travel snapshots         │
└──────────────────────────────┬────────────────────────────────┘
                               ▼
┌─────────────────────────── AI LAYER ──────────────────────────┐
│  skills/entities extraction · NMF topic modelling ·           │
│  embeddings + vector store (RAG) · time-series trend          │
│  detection (growth, Kendall τ, robust z-scores) → agenda      │
└──────────────────────────────┬────────────────────────────────┘
                               ▼
┌───────────────────────── CREATIVE LAYER ──────────────────────┐
│  evidence retriever → grounding (every claim cites [E#]) →    │
│  LLM report writer → documentary script → TTS narration →     │
│  programmatic motion graphics → MP4 episode + captions        │
└───────────────────────────────────────────────────────────────┘
```

Each week's run produces, under `data/`:

| Artifact | Where | What |
|---|---|---|
| Trend report | `data/trends/` | `trends.csv/json`, scored agenda |
| Written report | `data/report/` | `report.md/json` with machine-verified citations |
| Episode bundle | `data/episodes/ep-YYYYMMDD-HHMMSS/` | `video.mp4`, `narration.wav`, `captions.srt`, `script.json`, `report.md`, `manifest.json` (full provenance) |

## Quickstart (offline, no keys, no network)

```bash
pip install -e ".[dev]"        # Python 3.11+
python -m nlake run all        # ingest → transform → model → trend → report → episode
python -m nlake status         # last run summary + table stats
streamlit run dashboard/app.py # analytics + episode archive (port 8501)
```

That's it: the default config (`ingestion.mode: offline`) generates a
deterministic 28-day synthetic firehose — job postings with a planted AI-diffusion
signal, labour series and news articles — so the whole platform runs with zero
external dependencies. A full run takes ~4 minutes and ends with a narrated
7-scene MP4.

```bash
pytest -q                      # 34 tests: lakehouse, trends, RAG, creative, ingest, adversarial
```

### Going online

Set `ingestion.mode: online` in `config.yaml` and provide keys via `.env`
(see `.env.example`):

- `ADZUNA_APP_ID` / `ADZUNA_APP_KEY` — live job postings (Adzuna GB)
- `ONSG_SERIES` — ONS labour-market time series (defaults to LF24)
- BBC/Guardian business RSS feeds — real news

Each real source falls back to the synthetic generator per-source on failure,
so a missing key never breaks the pipeline.

### Real LLM / TTS (optional)

Defaults are fully local (`llm.provider: local`, `tts.provider: local`). The
provider adapters plug in Anthropic/OpenAI for the script writer and ElevenLabs
for narration — set `llm.provider: anthropic` + `ANTHROPIC_API_KEY`, or
`tts.provider: elevenlabs` + `ELEVENLABS_API_KEY`. The local fallbacks mean the
pipeline is never blocked on an API.

## Pipeline stages

Run any subset: `python -m nlake run ingest model`, or all: `run all`.

| Stage | Module | What it does |
|---|---|---|
| `ingest` | `nlake/ingest/` | Pull from every enabled source, land raw rows in **bronze** (immutable, stamped `source`/`batch_id`/`landed_at`), optionally publish to Kafka |
| `transform` | `nlake/lakehouse/transforms.py` | Execute the versioned SQL in `dbt/manifest.yaml` against DuckDB → silver/gold tables (2-pass: models waiting on NLP outputs are deferred) |
| `model` | `nlake/nlp/` | Skills + entity extraction, NMF topic modelling, build embeddings into the vector store; then finish deferred gold models |
| `trend` | `nlake/analytics/` | Score every weekly series (growth %, Kendall τ-b, robust MAD z-scores) → newsworthiness-ranked agenda, writes `data/trends/` |
| `report` | `nlake/rag/` | Retrieve evidence packs per agenda story → grounding gate (`require_provenance: true` cuts any claim without a citation) → written report |
| `episode` | `nlake/creative/` | Script → TTS narration → motion-graphics frames → MP4 encode + SRT captions + provenance manifest |

State of every run is recorded in `data/manifest.json` — the dashboard and
`nlake status` read it.

## Lakehouse design (in a glance)

`nlake/lakehouse/storage.py` implements Delta/Iceberg semantics without a
cluster: each table is a directory of immutable parquet part files plus an
append-only JSONL transaction log (`_log.json`), a `_current.json` pointer and
an Arrow-serialized schema pinned at creation. That buys **append-only history,
atomic commits, schema enforcement and time travel** (`table.read(version=n)`)
— the semantics the spec asks for, running on plain local disk. Bronze is one
lakehouse root; silver/gold are another; both are registered as DuckDB views so
dbt-style SQL runs across zones. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Anti-hallucination: the grounding story

This is the heart of the project. The report writer **cannot say anything the
data doesn't support**:

1. The evidence retriever assembles an `EvidencePack` per agenda story —
   aggregate metrics from gold marts, weekly series rows, and the top-k
   semantically similar postings/news from the vector store. Each chunk gets an
   `[E#]` handle with full provenance (table, keys, values).
2. The writer (local template or a real LLM) drafts prose that cites `[E#]`
   for every quantitative claim.
3. The grounding verifier re-checks each citation against the evidence pack:
   does the cited chunk exist, does it actually contain the number the claim
   quotes? Claims that fail are **cut, not kept**, when
   `rag.require_provenance` is true.
4. Grounding coverage (verified ÷ total claims) is stamped into the report,
   the episode manifest and the dashboard. The reference run ships at
   **47/47 claims verified, coverage 1.0**.

## Repository layout

```
nlake/
  ingest/        sources (Adzuna, ONS, RSS, synthetic), bronze landing, Kafka emitter
  lakehouse/     storage (tables, snapshots, time travel), bronze layer, gold reader,
                 dbt-style transform runner
  nlp/           skill gazetteer, entity extraction, NMF topics, hashing embeddings,
                 vector store
  analytics/     trend detection, newsworthiness scoring, agenda selection
  rag/           evidence retriever, grounding/verification, LLM adapters, report writer
  creative/      script writer, local TTS synth, visuals, video encoder, captions,
                 episode producer
  pipeline.py    stage orchestration + run state (data/manifest.json)
  cli.py         python -m nlake run|status
dbt/manifest.yaml       versioned silver/gold SQL models
dashboard/app.py        Streamlit: trends, series explorer, skills/topics,
                        episode archive, pipeline provenance
airflow/dags/           weekly DAG mirroring the stage names
observability/          Prometheus scrape config + provisioned Grafana dashboard
docker-compose.yml      full prod stack (below)
tests/                  34 tests across all layers (incl. adversarial reliability
                        + grounding regression)
```

## Production stack (Docker Compose)

```bash
docker compose up -d
```

Brings up the full production shape: **MinIO** (lakehouse object store),
**Redpanda** (Kafka-compatible streaming), **Qdrant** (vector DB),
**ClickHouse** (warehouse), the **pipeline worker**, **Airflow** (weekly
scheduling, mounts `airflow/dags/`), the **Streamlit dashboard** on :8501,
and **Prometheus + Grafana** with a pre-provisioned stack-health dashboard.
All services share a `lake-data` volume and read the same `config.yaml`.

The local quickstart and the containerised stack run the *same* code — the
compose file only swaps infrastructure adapters, not logic.

## CI

`.github/workflows/ci.yml`: on every push/PR — matrix Python 3.11/3.12,
`pip install -e ".[dev]"`, ruff lint, `pytest -q`, then a **full end-to-end
run** (`python -m nlake run all`) with artifact verification that an episode
bundle and `data/report/report.md` actually got produced; artifacts are
uploaded. Docker image build on push to main.

## Spec phase mapping

From the build-in-phases plan (`md.md`):

| Phase | Spec ask | Delivered |
|---|---|---|
| 1 — MVP | one source, local transforms, written RAG report, Streamlit dashboard | ✅ synthetic + 3 real sources, dbt-style transforms, grounded report, dashboard |
| 2 — streaming | Kafka, lakehouse, trend detection, Airflow | ✅ optional Kafka emitter, Delta-style lakehouse on disk/MinIO, trend engine, weekly DAG |
| 3 — creative | script generation, AI voice, AI visuals → first episode | ✅ script writer, local/ElevenLabs TTS, programmatic motion graphics, MP4 + captions |
| 4 — polish | containers, CI/CD, monitoring, deploy | ✅ Dockerfile + compose stack, GitHub Actions, Grafana/Prometheus |

Stack substitutions (chosen for a cluster-free, fully runnable repo, with the
production path wired in compose): pandas/Arrow in place of Spark · DuckDB in
place of ClickHouse · custom hashing embedder + parquet vector store in place
of a hosted DB · local template/NMF in place of hosted LLM/BERTopic — each
behind the same adapter interface the spec names.

## Configuration

Everything lives in [`config.yaml`](config.yaml) — storage paths, ingestion
mode + sources, Kafka toggle, NLP dims/topics, trend thresholds, RAG top-k /
provenance gate, LLM/TTS providers, video geometry. `${ENV_VAR:default}`
expansion from the environment or `.env`.

## What it proves

- Streaming and batch data pipelines (Kafka-optional ingestion, batch DAG)
- Lakehouse architecture and data modelling (Delta/Iceberg semantics, dbt-style versioned transforms)
- RAG and LLM orchestration grounded in real data — verified citations, not vibes
- NLP (skill/entity extraction, topic modelling) and time-series trend detection
- Multimodal generative AI: text → speech → video
- MLOps: containers, CI/CD, monitoring, orchestration
- End-to-end product thinking — from raw data to something people actually watch

## License

MIT.
