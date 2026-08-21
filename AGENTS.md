# Repository Guidelines

## Project Structure & Module Organization

`nlake/` contains the application. Keep stage-specific code in its existing package: `ingest/`, `lakehouse/`, `nlp/`, `analytics/`, `rag/`, or `creative/`. `pipeline.py` coordinates the six stages and `cli.py` exposes the command line interface. Put Streamlit changes in `dashboard/app.py`; versioned transformation definitions belong in `dbt/manifest.yaml`. Airflow, monitoring, and container assets live in `airflow/`, `observability/`, and the root Docker files. Tests mirror domain areas under `tests/`.

## Build, Test, and Development Commands

- `pip install -e ".[dev]"`: install the editable package with test, lint, and dashboard dependencies.
- `python -m nlake run all`: run the offline pipeline end to end.
- `python -m nlake run ingest model`: run selected stages; use `python -m nlake status` to inspect the latest run.
- `pytest -q` or `make test`: execute the test suite.
- `ruff check nlake dashboard tests`: lint Python code. CI reports lint issues but does not fail on them.
- `streamlit run dashboard/app.py`: start the dashboard on port 8501.
- `docker compose up -d`: start the production-shaped local stack. `make clean` deletes `data/`; use it deliberately.

## Coding Style & Naming Conventions

Target Python 3.10+ and use four-space indentation, type annotations where they clarify interfaces, `snake_case` for functions and variables, `PascalCase` for classes, and `UPPER_SNAKE_CASE` for constants. Keep modules focused on their pipeline boundary. Prefer existing Pydantic models and adapter interfaces over unstructured dictionaries. Run Ruff before opening a pull request.

## Testing Guidelines

Use pytest. Name modules `test_<area>.py` and tests `test_<behavior>`. Tests must remain offline and deterministic; use the temporary lakehouse fixtures in `tests/conftest.py` rather than repository `data/`. Add regression coverage for changed behavior, especially lakehouse schemas, trend calculations, and RAG citations. A full pipeline run must still produce a report and an episode bundle.

## Security & Configuration

`config.yaml` is the configuration source of truth; use `.env` and `.env.example` for credentials. Do not commit secrets. Preserve the offline defaults and per-source fallbacks. Do not weaken `rag.require_provenance`: quantitative report claims must retain verifiable evidence citations.

## Commits & Pull Requests

The repository history currently contains only an initial commit, so no established commit convention exists. Use concise imperative subjects, for example `Add citation regression coverage`. Keep commits scoped. Pull requests should describe the behavior change, list validation commands, link relevant issues, and include screenshots for dashboard changes or sample output paths for pipeline changes.
