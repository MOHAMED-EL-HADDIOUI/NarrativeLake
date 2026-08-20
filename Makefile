.PHONY: install ingest transform model trend report episode pipeline dashboard test clean

install:
	pip install -e ".[dev]"

# --- pipeline stages (all support `STAGE_ARGS=--mode online` etc.) ---
ingest:
	python -m nlake run ingest

transform:
	python -m nlake run transform

model:
	python -m nlake run model

trend:
	python -m nlake run trend

report:
	python -m nlake run report

episode:
	python -m nlake run episode

pipeline:
	python -m nlake run all

dashboard:
	streamlit run dashboard/app.py

test:
	pytest

clean:
	rm -rf data
	mkdir -p data
