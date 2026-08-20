# NarrativeLake — Architecture

Big data in, documentary out. This document describes how raw job-market data
becomes a verified, narrated video episode.

```
                 ┌──────────────────────────── sources ─────────────────────────┐
                 │ adzuna jobs · ONS labour series · BBC/Guardian RSS ·         │
                 │ synthetic firehose (deterministic, seed=42)                  │
                 └───────────────┬──────────────────────────────────────────────┘
                                 │  (kafka.emit optional: nlake.raw topic)
                                 ▼
                    ┌── BRONZE lakehouse (data/bronze) ──┐
                    │ raw_postings · raw_news · raw_labour│  immutable landings
                    └───────────────┬─────────────────────┘
                                    │  dbt-style transforms (dbt/manifest.yaml,
                                    │  executed in DuckDB, 2-pass topo order)
                                    ▼
          ┌── SILVER (data/silver) ──┐     ┌── GOLD (data/silver, gold models) ──┐
          │ postings · news · labour │ ──▶ │ demand_weekly · role_demand_weekly  │
          │ (dedup, typed, flags:    │     │ skill_demand_weekly ·               │
          │  role_family,            │     │ topic_heat_weekly · news_ai_weekly  │
          │  ai_mentioned, …)        │     └────────┬────────────────────────────┘
          └───────────┬──────────────┘              │
                      │ NLP (nlake/nlp)             ▼
                      │ skills·entities·NMF topics  TREND ENGINE (nlake/analytics)
                      ▼                             growth% + Kendall τ + robust z
          VECTOR STORES (data/vectors)              → newsworthiness score
          postings/ · news/  (embeddings)           → Agenda: top-k stories
                      │                             │
                      └────────────┬────────────────┘
                                   ▼
                    EVIDENCE RETRIEVER (nlake/rag)
                    aggregate + series_row + exemplar postings/news per story
                                   ▼
                    GROUNDING GATE — writer cites [E#]; verifier re-checks
                    every citation; ungrounded claims CUT (coverage stamped)
                                   ▼
                    REPORT (data/report/report.md|json)
                                   ▼
                    CREATIVE (nlake/creative): script → TTS → frames → MP4
                    data/episodes/ep-*/  (video, narration, captions, manifest)
```

## 1. Lakehouse (`nlake/lakehouse/`)

### Table format — Delta/Iceberg semantics, cluster-free

`storage.py::LakeTable` is the whole format in ~300 lines:

```
data/silver/<table>/
  _log.json        append-only JSONL transaction log — one Snapshot per commit
  _current.json    pointer to the latest snapshot version
  _schema.arrow    schema pinned on first write (Arrow IPC stream bytes)
  part-<uuid>.parquet   immutable data files
```

- **`Snapshot`** = `{version, timestamp, message, files[], row_count}`.
- **`append(df)`** writes new part files and appends one log line; the commit
  is atomic because `_current.json` is the only mutable thing and is written
  last. Readers always see a complete snapshot or none.
- **`overwrite(df)`** writes a fresh snapshot that replaces the file list —
  but old part files are only pruned if *no* remaining snapshot references
  them, so **time travel survives overwrites**.
- **`read(version=n)`** reconstructs any historical snapshot — full time travel
  over the transaction log.
- **Schema enforcement**: the Arrow schema is serialized on first write and
  every later write is coerced to it; a missing required column raises
  `SchemaError` instead of silently drifting.
- **`register(con)`** exposes the table's *current* parquet files as a DuckDB
  `CREATE OR REPLACE VIEW` over `read_parquet([...])` — the warehouse layer.

`Lakehouse(root, warehouse_path)` groups tables under one root and hands out a
single DuckDB session with every table registered.

### Zones

| Zone | Root | Writer | Contents |
|---|---|---|---|
| bronze | `data/bronze` | `bronze.py::BronzeLayer` | `raw_postings`, `raw_news`, `raw_labour` — append-only, stamped with `source`, `batch_id`, `landed_at` |
| silver | `data/silver` | transform runner | `postings`, `news`, `labour` — deduped, typed, flagged |
| gold | `data/silver` (gold models) | transform runner | weekly aggregates feeding trends/RAG |

Bronze and silver are **separate lakehouse roots**. The transform runner takes
`sources_lakehouse=bronze` and registers bronze tables as views inside the
silver DuckDB session, so `{{ source('raw_postings') }}` SQL runs across zones
without copying data.

### dbt-style transforms (`transforms.py`)

`dbt/manifest.yaml` declares models as named, versioned SQL with
`{{ source('x') }}` / `{{ ref('x') }}` references. The runner:

1. renders templates, resolves the dependency graph, topologically sorts it;
2. executes each model against DuckDB;
3. materializes results as lakehouse tables (overwrite semantics — models are
   idempotent rebuilds, bronze stays the immutable record);
4. **2-pass execution**: gold models that need NLP outputs
   (`skill_demand_weekly`, `topic_heat_weekly` — they join `posting_skills` /
   `posting_topics`) are *deferred* on the first pass and rebuilt right after
   the `model` stage. That's why `pipeline.py` runs the transform runner twice.

Silver models add the analytical vocabulary the rest of the platform speaks:
`role_family` (11 regex-classified families), `ai_mentioned` /
`automation_mentioned` flags on every posting, `ai_jobs_related` on news.

## 2. NLP (`nlake/nlp/`)

- **Skills** (`skills.py`): gazetteer + alias-normalized extraction from titles
  and descriptions → `posting_skills` (skill, skill_group per posting).
- **Entities** (`entities.py`): lightweight company/location/qualification
  extraction feeding exemplar evidence.
- **Topics** (`topics.py`): TF-IDF + **NMF** (fast, deterministic, seeded)
  with a BERTopic-style interface → `posting_topics` (topic_id, topic_label,
  weight per posting). `n_topics: 8`.
- **Embeddings** (`embeddings.py`): `HashingEmbedder` — token → double-hash
  into a 256-d signed vector, L2-normalized. Zero-model, offline,
  deterministic. Same `Embedder` interface a sentence-transformer or API
  embedder would implement.
- **Vector store**: parquet-backed `VectorStore` (vectors + payload +
  JSON meta), brute-force cosine `search(query, k, min_score)`. One store per
  corpus: `data/vectors/postings`, `data/vectors/news`.

Production swap path: Qdrant (in docker-compose) implements the same
upsert/search contract.

## 3. Trend engine (`nlake/analytics/`)

`trends.py::detect_trends` walks every gold weekly series
(`skill_demand_weekly`, `role_demand_weekly`, `news_ai_weekly`, headline
columns of `demand_weekly`, topic heat) and per-series computes:

- **growth_pct** — second half of the window vs first half (level-normalized);
- **Kendall τ-b** (`kendall_tau`) — rank correlation against time: is the move
  monotonic or noise?
- **robust z** (`robust_z`) — latest week vs trailing median/MAD: is *right
  now* anomalous?
- **classify()** → `rising / falling / spike / collapse / steady`.

`score_series` blends those with market share into a **newsworthiness score**;
`agenda.py::select_agenda` picks the top-k into `Story` objects (headline,
kind, name, direction, metrics) — the episode's running order. Artifacts:
`data/trends/trends.csv|json`, `agenda.json`.

**Key invariant**: `Story` carries only headline fields. The full metric set
lives on `TrendRecord` in `TrendsReport.records`; downstream stages match back
by `(kind, name)` (`pipeline.py::_records_for`).

## 4. RAG + grounding (`nlake/rag/`) — the anti-hallucination core

```
TrendRecord ──▶ EvidenceRetriever.gather() ──▶ EvidencePack
                  │
                  ├─ aggregate:  gold mart metrics for the series (dict, cited verbatim)
                  ├─ series_row: latest weekly rows (exact values from gold)
                  └─ exemplars:  top-k vector-similar postings/news, each with
                                 title/company/date/similarity + provenance keys
```

Every `Evidence` chunk gets a stable handle `E1, E2, …` plus provenance
(source table/corpus, lookup keys, exact values). A pack with no evidence
(`has_grounding == False`) is dropped before writing — stories without data
never reach the page.

**Writer** (`report.py::write_report`):

- `LocalWriter` (default, offline): deterministic template prose that quotes
  numbers straight out of the evidence dict, citing `[E#]`.
- `anthropic` / `openai` providers: the LLM is given the evidence pack as
  numbered facts and instructed to cite `[E#]` for every number.

**Verifier** (`verify_claims`): parses every `[E#]` citation from the draft,
checks the cited chunk exists *and* contains the numeric value the claim
quotes. Failures → claim is **cut** when `rag.require_provenance: true`
(the default). `GroundingReport` = {n_claims, n_verified, coverage}; coverage
is stamped into the report JSON, the episode manifest and the dashboard.

Reference run: **47/47 claims verified, coverage 1.0**.

## 5. Creative layer (`nlake/creative/`)

`EpisodeProducer.produce(report, gold)`:

1. **Script** (`script.py`): report sections → scenes. Fixed documentary
   grammar: `cold_open` → one scene per agenda story → `sign_off`. Narration
   length-capped per scene; visuals spec (chart kind, series data) attached
   per scene.
2. **TTS** (`tts.py`): `LocalTTS` synthesizes a 22.05 kHz mono WAV per scene
   with per-word timing (formant-ish tone shaped by punctuation/pacing);
   `elevenlabs` provider streams through the same interface. Word timings
   drive captions.
3. **Frames** (`visuals.py` + `video.py`): PIL-rendered motion graphics per
   scene — headline cards, animated line/bar charts of the cited gold series,
   lower-thirds with the evidence handle — at `video.width × height @ fps`.
4. **Encode**: `ffmpeg` (H.264 MP4) when available, with a pure-Python
   MJPEG-AVI fallback that engages whether ffmpeg is absent *or* fails
   mid-encode, so the pipeline never dies on a missing or broken codec.
5. **Bundle**: `data/episodes/ep-<ts>/` gets `video.mp4`, `narration.wav`
   (concatenated scenes), `captions.srt`, `script.json`, `report.md|json`
   (the grounded report the episode was read from) and `manifest.json` —
   episode metadata **plus provenance**: period, grounding coverage, claims
   verified, pipeline identity.

## 6. Orchestration & ops

- **`pipeline.py::Pipeline`** runs `ingest → transform → model → trend →
  report → episode` (or any subset), records each run's stages/durations/
  details in `data/manifest.json` (rolling last-20), stops on first failure.
- **CLI**: `python -m nlake run <stages…>`, `python -m nlake status`.
- **Airflow**: `airflow/dags/narrative_lake_dag.py` — weekly DAG whose tasks
  mirror the stage names exactly, mounted into the compose stack.
- **Kafka** (`kafka.enabled`): ingestion can emit raw landings to
  `nlake.raw` on Redpanda/Kafka; off by default so the offline path has zero
  service dependencies.
- **Observability**: `observability/prometheus.yml` scrapes Redpanda/MinIO/
  Qdrant; Grafana is auto-provisioned with the Prometheus datasource and a
  stack-health dashboard.
- **Dashboard**: `dashboard/app.py` (Streamlit) — headline trends with
  ai_mention_pct chart, weekly-series explorer over all gold tables,
  skills/topics, episode archive (script + grounding + video per episode),
  pipeline provenance from `data/manifest.json`.
- **CI**: GitHub Actions — lint + tests + a **full end-to-end run** with
  artifact verification + docker image build.

## 7. Configuration & environments

Single source of truth: `config.yaml` (`${ENV_VAR:default}` expansion,
`.env` supported). Two profiles by convention:

- **offline** (default): synthetic firehose, local LLM/TTS, disk lakehouse —
  zero network, zero keys, deterministic for a fixed anchor date (`seed: 42`;
  the synthetic window follows today's date, so record ids shift by a day
  across rerun days).
- **online / production**: real Adzuna/ONS/RSS sources with per-source
  synthetic fallback, optional Kafka, Anthropic/OpenAI writer, ElevenLabs
  voice, and the compose stack's MinIO/Redpanda/Qdrant/ClickHouse adapters.

## 8. Failure & fallback philosophy

Every external dependency has a local fallback chosen so a missing key,
offline machine or absent binary degrades the pipeline gracefully instead of
breaking it: real API → synthetic per-source; hosted LLM → local writer;
ElevenLabs → local TTS; ffmpeg H.264 → MJPEG-AVI; hosted vector DB → parquet
store. Coverage and provenance are stamped either way, so the grounding
guarantee holds in every mode.
