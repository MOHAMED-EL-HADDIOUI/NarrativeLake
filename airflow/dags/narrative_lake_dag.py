"""Airflow DAG for NarrativeLake (mirrors nlake.pipeline stages).

Deploy: mount this file into the Airflow scheduler (see docker-compose.yml)
and make sure the `nlake` package + config are on the image's path. Each
task shells out to the CLI so the DAG and the local runner can never drift
apart — same stage implementations, one code path.
"""
from __future__ import annotations

from datetime import timedelta

try:
    from airflow import DAG
    from airflow.operators.bash import BashOperator
    from airflow.utils.dates import days_ago
    HAS_AIRFLOW = True
except ImportError:  # importing this file outside Airflow shouldn't crash
    HAS_AIRFLOW = False

if HAS_AIRFLOW:
    default_args = {
        "owner": "narrativelake",
        "retries": 1,
        "retry_delay": timedelta(minutes=5),
    }

    with DAG(
        dag_id="narrative_lake_weekly",
        description="Ingest labour-market data, model it, detect trends, "
                    "produce a grounded narrated episode.",
        default_args=default_args,
        schedule_interval="@weekly",
        start_date=days_ago(7),
        catchup=False,
        tags=["narrativelake", "genai"],
    ) as dag:

        ingest = BashOperator(
            task_id="ingest",
            bash_command="python -m nlake run ingest",
        )
        transform = BashOperator(
            task_id="transform",
            bash_command="python -m nlake run transform",
        )
        model = BashOperator(
            task_id="model",  # NLP + second transform pass
            bash_command="python -m nlake run model",
        )
        trend = BashOperator(
            task_id="trend",
            bash_command="python -m nlake run trend",
        )
        report = BashOperator(
            task_id="report",
            bash_command="python -m nlake run report",
        )
        episode = BashOperator(
            task_id="episode",
            bash_command="python -m nlake run episode",
        )

        ingest >> transform >> model >> trend >> report >> episode
