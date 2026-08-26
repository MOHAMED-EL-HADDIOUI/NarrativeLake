<p align="center">
  <img src="assets/logo.svg" width="640" alt="NarrativeLake — Big data in, documentary out" />
</p>

<p align="center">
  <a href="https://github.com/MOHAMED-EL-HADDIOUI/NarrativeLake"><img src="https://img.shields.io/badge/repo-NarrativeLake-0E1116?style=for-the-badge&logo=github&logoColor=white" alt="repo"/></a>
  <img src="https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-4FA3E3?style=for-the-badge&logo=python&logoColor=white" alt="python"/>
  <img src="https://img.shields.io/badge/license-MIT-3ECF8E?style=for-the-badge" alt="MIT"/>
  <img src="https://img.shields.io/badge/offline--first-true-F2A93B?style=for-the-badge" alt="offline-first"/>
  <img src="https://img.shields.io/badge/grounded-47%2F47%20verified-161B22?style=for-the-badge" alt="grounded"/>
</p>

<h3 align="center">Big data in, <em>documentary out.</em></h3>

<p align="center">
  An end-to-end platform that ingests job postings · labour stats · news,<br/>
  mines them for <strong>real</strong> trends, and every week auto-produces a <strong>short narrated video</strong><br/>
  with <strong>every claim traceable back to the data</strong> — never the model.
</p>

<p align="center">
  <em>Running topic: “Is AI actually replacing jobs — and where, right now?”</em><br/>
  Swap the topic — the system still works. It’s a platform, not a one-off video.
</p>

<p align="center">
  <a href="#-quickstart-offline-zero-keys"><strong>Quickstart</strong></a> ·
  <a href="#-how-it-works">How it works</a> ·
  <a href="#-pipeline-stages">Pipeline</a> ·
  <a href="#-anti-hallucination-grounding">Grounding</a> ·
  <a href="#-production-stack">Production</a> ·
  <a href="docs/ARCHITECTURE.md">Architecture</a>
</p>

---

### ✨ Why it’s different

<table>
<tr>
<td width="33%">

**🎬 Data → Documentary**
Synthetic firehose → lakehouse → NLP → trends → grounded script → TTS → motion-graphics → `video.mp4` + `captions.srt`. One command.

</td>
<td width="33%">

**🔍 Nothing invented**
Every number carries an `[E#]` citation. Verifier checks citation exists *and* contains the number. Unverified = cut. Coverage = 1.0.

</td>
<td width="33%">

**📦 Offline by default**
No keys, no network, no cluster. Deterministic seed `42` → same 28-day firehose, same NMF, same embeddings → byte-identical reruns.

</td>
</tr>
</table>

---

### 🧭 How it works

```text
  job postings / labour stats / news RSS / synthetic firehose
          │                     (Kafka-optional)
          ▼
  ┌──────────────── LAKEHOUSE (Delta/Iceberg on disk) ────────────────┐
  │  bronze  (immutable landings) → silver (cleaned, typed) →        │
  │  gold    (analytics marts)  +  dbt-style versioned transforms    │
  │  DuckDB warehouse + time-travel  table.read(version=n)            │
  └──────────────────────────────┬────────────────────────────────────┘
                                ▼
  ┌─────────────────────────── AI LAYER ──────────────────────────────┐
  │  gazetteer skills · NMF topics · HashingEmbedder 256-d ·          │
  │  vector store (parquet, cosine) · trend detection                 │
  │  growth % · Kendall τ-b · robust MAD z → agenda                   │
  └──────────────────────────────┬────────────────────────────────────┘
                                ▼
  ┌──────────────────────── CREATIVE LAYER ───────────────────────────┐
  │  EvidencePack [E#] → grounding gate → LLM report writer →         │
  │  script (cold_open → scenes → sign_off) → TTS → PIL visuals →    │
  │  ffmpeg H.264 (AVI fallback) → episode bundle + provenance        │
  └──────────────────────────────────────────────────────────────────┘
```

**Each run (`python -m nlake run all`) leaves:**

| Artifact | Path | What you get |
|---|---|---|
| 📈 Trends | `data/trends/trends.{csv,json}` | Scored agenda + weekly series |
| 📄 Report | `data/report/report.{md,json}` | Human + machine-readable report, 47/47 citations verified |
| 🎞️ Episode | `data/episodes/ep-YYYYMMDD-HHMMSS/` | `video.mp4` · `narration.wav` · `captions.srt` · `script.json` · `manifest.json` |

---

### 🚀 Quickstart — offline, zero keys

```bash
pip install -e ".[dev]"          # Python 3.10+ (CI: 3.11 / 3.12)
python -m nlake run all          # ingest → transform → model → trend → report → episode (~4 min)
python -m nlake status           # last run + lakehouse row counts
streamlit run dashboard/app.py   # dashboard at http://localhost:8501
pytest -q                        # 34 tests — lakehouse · trends · RAG · creative · adversarial
```

> [!TIP]
> That’s it. Offline mode (`ingestion.mode: offline`) generates a **deterministic 28-day synthetic firehose** — postings with a planted AI-diffusion signal, labour series, news — so the full platform runs with zero external dependencies and ends with a narrated 7-scene MP4.

<details>
<summary><strong>🌐 Going online (optional)</strong></summary>

Set `ingestion.mode: online` in `config.yaml` + add keys to `.env` (see `.env.example`):

- `ADZUNA_APP_ID` / `ADZUNA_APP_KEY` — Adzuna GB jobs
- `ONSG_SERIES` (default `LF24`) — ONS labour time series
- BBC / Guardian business RSS — real news

Per-source synthetic fallback → missing key never breaks the pipeline.

</details>

<details>
<summary><strong>🧠 Real LLM / TTS (optional)</strong></summary>

Defaults are `llm.provider: local` / `tts.provider: local`. Plug in hosted adapters:

```bash
# config.yaml
llm.provider: anthropic   # + ANTHROPIC_API_KEY
tts.provider: elevenlabs  # + ELEVENLABS_API_KEY
```

Local fallbacks always win if keys are absent — pipeline never blocks.

</details>

---

### 🔧 Pipeline stages

Run any slice: `python -m nlake run ingest model` or `run all`.

| Stage | Module | What it does |
|---|---|---|
| `ingest` | `nlake/ingest/` | Pull all sources → land immutable bronze rows (`source`/`batch_id`/`landed_at`), optionally emit to Kafka |
| `transform` | `nlake/lakehouse/transforms.py` | Run versioned SQL in `dbt/manifest.yaml` on DuckDB → silver/gold (2-pass: NLP-dependent models deferred) |
| `model` | `nlake/nlp/` | Gazetteer `posting_skills` · seeded NMF `posting_topics` · `HashingEmbedder` → `data/vectors/{postings,news}`, then finish deferred gold |
| `trend` | `nlake/analytics/` | Score every weekly series (growth %, Kendall τ-b, MAD z) → ranked `Story` agenda → `data/trends/` |
| `report` | `nlake/rag/` | `EvidenceRetriever` per story → grounding gate (`require_provenance: true` cuts unproven) → `data/report/` |
| `episode` | `nlake/creative/` | Script → TTS + word timings → `captions.srt` → PIL charts → ffmpeg MP4 → `data/episodes/ep-*/` |

Run state lives in `data/manifest.json` (last 20 runs) — read by `nlake status` and the dashboard.

---

### 🛡️ Anti-hallucination — the grounding story

> This is the core invariant. The writer **cannot say anything the data doesn’t support**.

1. **Retrieve** — per-story `EvidencePack`: gold aggregates + latest weekly rows + top-k vector hits. Each chunk gets a stable `[E#]` with provenance.
2. **Write** — local template or hosted LLM drafts prose, *every* quantitative claim ends with `[E#]`.
3. **Verify** — `verify_claims` checks: does the cited `[E#]` exist? Does it actually contain the number quoted? If not → **cut, not kept**.
4. **Stamp** — coverage `verified ÷ total` written to `report.json`, `episode/manifest.json`, and the dashboard.

Reference run: **47/47 verified · coverage 1.0**. Promotion of `rag.require_provenance` is never allowed to weaken — CI and artefact checks enforce it.

---

### 🗄️ Lakehouse in a glance

`nlake/lakehouse/storage.py::LakeTable` — Delta/Iceberg semantics on plain disk:

- **Layout** per table: `data/<table>/data/part-*.parquet` + `_log.json` (JSONL) + `_current.json` (pointer) + `_schema.arrow` (pinned at first write)
- **Semantics**: append-only history, atomic commits, schema enforcement, `read(version=n)` time travel
- **Zones**: `data/bronze` (append-only) and `data/silver` (silver+gold share this root; `config.yaml: storage.gold` is historical)
- **Engine**: DuckDB views over parquet; dbt-style `{{ source() }}` / `{{ ref() }}` in `dbt/manifest.yaml`, topo-sorted, idempotent `overwrite` rebuilds
- **Gotcha**: `skill_demand_weekly` / `topic_heat_weekly` require NLP outputs → built on the 2nd transform pass after `model`

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the full design.

---

### 🏗️ Production stack

```bash
docker compose up -d
# or one-shot: docker compose run pipeline python -m nlake run all
```

| Service | Image | What it replaces locally |
|---|---|---|
| **MinIO** | lakehouse object store | local `data/` |
| **Redpanda** | Kafka | optional `kafka-python` |
| **Qdrant** | vector DB | parquet vector store |
| **ClickHouse** | warehouse | DuckDB |
| **Pipeline** | `pipeline` worker | `python -m nlake run all` |
| **Airflow** | weekly DAG (`airflow/dags/narrative_lake_dag.py`) | local runner |
| **Dashboard** | Streamlit `:8501` + **Gateway** `:8500` | `streamlit run dashboard/app.py` |
| **Prometheus + Grafana** | pre-provisioned stack-health | `observability/` |

All services share the `lake-data` volume and read the same `config.yaml`. Compose only swaps adapters — logic stays identical. Every published port is `127.0.0.1`-bound; secrets come from `.env` (see `.env.example`), never hard-coded.

---

### ⚙️ Configuration

Everything in [`config.yaml`](config.yaml) — `storage.*`, `ingestion.*`, `nlp.*`, `trends.*`, `rag.*`, `llm.*`, `tts.*`, `video.*`. Values support `${ENV_VAR:default}` expansion from `.env` / environment via `nlake/config.py::load_config()`.

```yaml
ingestion.mode: offline   # online → per-source fallback, never breaks
llm.provider: local       # local | anthropic | openai
tts.provider: local       # local | elevenlabs
rag.require_provenance: true  # ← do not weaken
```

---

### 🧪 Testing & CI

```bash
pytest -q                                    # all 34 offline, temp lakehouses
pytest tests/test_rag.py -k test_verify_claims -v
ruff check nlake dashboard tests             # lint (non-blocking in CI)
```

- Fixtures in `tests/conftest.py`: `lake` (temp `Lakehouse`), `gold_weeks` (8 weeks, one rising + one falling skill) — never touch repo `data/`.
- Determinism is a hard requirement: synthetic seed `42` + seeded NMF + deterministic `HashingEmbedder` must keep reruns byte-identical.

**CI** (`.github/workflows/ci.yml`, matrix 3.11/3.12): `ruff` → `detect-secrets` (blocking) → `semgrep` → `pytest` → `pip-audit --strict` → `python -m nlake run all` → verify `report.{md,json}` + `episodes/ep-*/manifest.json` + playable `video.mp4` → upload artifacts + CycloneDX SBOM from `requirements.lock`.

---

### 📚 Repository layout

```
nlake/ingest/         sources (Adzuna/ONS/RSS/synthetic), bronze, Kafka emitter
nlake/lakehouse/      storage.py (LakeTable), bronze.py, gold.py, transforms.py
nlake/nlp/            skills · entities · topics (NMF) · embeddings · vector store
nlake/analytics/      trends.py · agenda.py (select_agenda)
nlake/rag/            retriever.py · report.py (verify_claims) · llm.py adapters
nlake/creative/       script · TTS · visuals · video · episode.py
nlake/pipeline.py     stage orchestration + manifest
nlake/cli.py          python -m nlake run|status  (also `nlake` binary)
nlake/gateway.py      auth gateway :8500 → dashboard :8501
dbt/manifest.yaml     versioned SQL models ({{ source }}/{{ ref }}, topo-sorted)
dashboard/app.py      Streamlit control-room archive (read-only)
airflow/dags/         weekly DAG — task_ids mirror STAGES exactly
observability/        Prometheus + Grafana provisioning
docker-compose.yml    full prod shape (all 127.0.0.1-bound, lake-data volume)
tests/                34 tests + adversarial & security suites
```

Conventions: keep stage code inside its package; `dbt/manifest.yaml` owns SQL; prefer Pydantic models / adapter interfaces over dicts; Airflow task names must stay in sync with `STAGES`.

---

### 🗺️ Spec phases — delivered

| Phase | Spec ask | Status |
|---|---|---|
| 1 — MVP | one source, local transforms, RAG report, dashboard | ✅ 3 real + synthetic, dbt transforms, grounded report, dashboard |
| 2 — streaming | Kafka, lakehouse, trend detection, Airflow | ✅ optional Kafka, Delta-style lakehouse, trend engine, weekly DAG |
| 3 — creative | script, AI voice, AI visuals → first episode | ✅ templated/LLM script, local/ElevenLabs TTS, PIL motion-graphics, MP4 + captions |
| 4 — polish | containers, CI/CD, monitoring, deploy | ✅ Dockerfile + compose, Actions, Grafana/Prometheus |

Local substitutions behind the same interfaces: pandas/Arrow ↔ Spark · DuckDB ↔ ClickHouse · hashing embedder + parquet ↔ hosted DB · local NMF/template ↔ hosted LLM/BERTopic.

---

### 👤 Author

<p align="left">
  <strong>Mohamed El Haddioui</strong> — Data / AI Engineer · building grounded GenAI systems
</p>

<p>
  <a href="https://github.com/MOHAMED-EL-HADDIOUI/NarrativeLake.git"><img src="https://img.shields.io/badge/GitHub-NarrativeLake-0E1116?style=for-the-badge&logo=github&logoColor=white" alt="GitHub"/></a>
  <a href="https://www.linkedin.com/in/mohamed-el-haddioui-ba8ba8170/"><img src="https://img.shields.io/badge/LinkedIn-Mohamed_El_Haddioui-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white" alt="LinkedIn"/></a>
  <a href="mailto:mohamedelhaddioui99@gmail.com"><img src="https://img.shields.io/badge/Email-mohamedelhaddioui99@gmail.com-EA4335?style=for-the-badge&logo=gmail&logoColor=white" alt="Email"/></a>
  <a href="https://mohamedelhaddioui.netlify.app/"><img src="https://img.shields.io/badge/Portfolio-mohamedelhaddioui.netlify.app-00C7B7?style=for-the-badge&logo=netlify&logoColor=white" alt="Portfolio"/></a>
</p>

- **GitHub:** https://github.com/MOHAMED-EL-HADDIOUI/NarrativeLake.git
- **LinkedIn:** https://www.linkedin.com/in/mohamed-el-haddioui-ba8ba8170/
- **Email:** mohamedelhaddioui99@gmail.com
- **Portfolio:** https://mohamedelhaddioui.netlify.app/

> Open to collaborations on data platforms, lakehouses, and grounded GenAI. If NarrativeLake is useful, a ⭐ on GitHub helps others find it.

---

### 📄 License

MIT — see [LICENSE](LICENSE) (or `pyproject.toml`). `data/` is regenerable and `.gitignore`d — `make clean` wipes it intentionally.

<p align="center"><sub>Built with grounded evidence, not vibes. Every number cites [E#].</sub></p>
