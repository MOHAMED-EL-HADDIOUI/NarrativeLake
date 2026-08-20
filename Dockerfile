# NarrativeLake runtime image.
# Used by docker-compose for the pipeline worker, Airflow and Streamlit.
FROM python:3.12-slim

WORKDIR /app

# system deps (curl for healthchecks; nothing else is heavy)
RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml README.md ./
COPY nlake ./nlake
COPY dbt ./dbt
COPY dashboard ./dashboard
COPY config.yaml .
RUN pip install --no-cache-dir -e .

# pipeline data lives in a volume mount in compose
VOLUME /app/data

ENV PYTHONUNBUFFERED=1
CMD ["python", "-m", "nlake", "status"]
