"""Skills taxonomy + extractor.

A curated taxonomy of labour-market skills, grouped by capability family,
with surface-form aliases. Extraction matches the lowercased text against
each skill's alias set. This mirrors what a spaCy/PhraseMatcher pipeline
would do, but is deterministic, testable and dependency-free.
"""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Skill:
    name: str              # canonical lowercase label
    group: str             # capability family
    aliases: tuple[str, ...] = ()

    @property
    def patterns(self) -> tuple[str, ...]:
        return (self.name, *self.aliases)


# Canonical taxonomy. Groups align with the gold skill_demand_weekly mart.
TAXONOMY: list[Skill] = [
    # ---- AI / ML ----
    Skill("machine learning", "ai_ml", ("ml",)),
    Skill("deep learning", "ai_ml", ("neural network", "neural networks", "transformer models")),
    Skill("llm", "ai_ml", ("large language model", "large language models", "gpt", "llms")),
    Skill("rag", "ai_ml", ("retrieval-augmented generation", "retrieval augmented generation")),
    Skill("prompt engineering", "ai_ml", ("prompting",)),
    Skill("fine-tuning", "ai_ml", ("finetuning", "fine tuning", "rlhf")),
    Skill("pytorch", "ai_ml",),
    Skill("tensorflow", "ai_ml", ("keras",)),
    Skill("mlops", "ai_ml", ("model deployment", "model serving")),
    Skill("vector databases", "ai_ml", ("vector database", "vector search", "qdrant", "pinecone", "weaviate", "pgvector")),
    Skill("nlp", "ai_ml", ("natural language processing",)),
    Skill("computer vision", "ai_ml", ("cv", "image recognition", "object detection")),
    Skill("generative ai", "ai_ml", ("genai", "generative", "text-to-image")),
    Skill("reinforcement learning", "ai_ml", ("rl",)),
    # ---- Data ----
    Skill("sql", "data",),
    Skill("python", "data", ("pandas", "numpy")),
    Skill("spark", "data", ("pyspark", "apache spark")),
    Skill("airflow", "data", ("apache airflow",)),
    Skill("dbt", "data",),
    Skill("snowflake", "data",),
    Skill("data modelling", "data", ("data modeling", "dimensional modelling")),
    Skill("etl", "data", ("elt", "data integration")),
    Skill("data warehousing", "data", ("data warehouse", "dwh")),
    Skill("bigquery", "data",),
    Skill("data visualization", "data", ("data visualisation", "tableau", "power bi", "looker")),
    # ---- Cloud / Infra ----
    Skill("aws", "cloud", ("amazon web services",)),
    Skill("azure", "cloud",),
    Skill("gcp", "cloud", ("google cloud",)),
    Skill("kubernetes", "cloud", ("k8s",)),
    Skill("docker", "cloud", ("containerisation", "containerization", "containers")),
    Skill("terraform", "cloud", ("infrastructure as code", "iac")),
    Skill("ci/cd", "cloud", ("continuous integration", "continuous delivery", "jenkins", "github actions")),
    Skill("microservices", "cloud",),
    Skill("linux", "cloud", ("bash",)),
    # ---- Software ----
    Skill("javascript", "software", ("node.js", "nodejs")),
    Skill("typescript", "software",),
    Skill("react", "software", ("reactjs",)),
    Skill("java", "software", ("spring",)),
    Skill("golang", "software",),
    Skill("rest apis", "software", ("rest api", "api design", "graphql", "microservices")),
    Skill("git", "software", ("version control",)),
    Skill("testing", "software", ("unit testing", "tdd", "test automation", "pytest", "junit")),
    Skill("agile", "software", ("scrum", "kanban",)),
    # ---- Business ----
    Skill("stakeholder management", "business",),
    Skill("excel", "business", ("spreadsheets",)),
    Skill("reporting", "business", ("mi reporting", "management reporting")),
    Skill("project management", "business", ("prince2", "pmp", "programme management")),
    Skill("communication", "business", ("written communication",)),
    Skill("negotiation", "business",),
    Skill("forecasting", "business", ("demand forecasting",)),
    Skill("budgeting", "business", ("financial planning",)),
    # ---- Operations ----
    Skill("inventory management", "ops",),
    Skill("scheduling", "ops", ("shift planning",)),
    Skill("logistics software", "ops", ("wms", "tms")),
    Skill("forklift certification", "ops", ("forklift licence", "forklift")),
    Skill("health and safety", "ops", ("h&s", "osha")),
    Skill("erp systems", "ops", ("sap", "erp")),
    # ---- Healthcare ----
    Skill("clinical skills", "healthcare", ("patient care", "clinical practice")),
    Skill("care planning", "healthcare",),
    Skill("safeguarding", "healthcare",),
    Skill("phlebotomy", "healthcare",),
]

_BY_NAME: dict[str, Skill] = {s.name: s for s in TAXONOMY}


def compile_index() -> dict[str, Skill]:
    """alias-pattern -> canonical skill, longest aliases first."""
    index: dict[str, Skill] = {}
    for skill in sorted(TAXONOMY, key=lambda s: -max(len(p) for p in s.patterns)):
        for pattern in skill.patterns:
            key = pattern.lower().strip()
            if key and key not in index:
                index[key] = skill
    return index


_INDEX = compile_index()


def extract_skills(text: str) -> list[Skill]:
    """Return canonical skills present in `text`, ordered by first appearance."""
    if not text:
        return []
    lowered = f" {text.lower()} "
    found: list[Skill] = []
    seen: set[str] = set()
    for pattern, skill in _INDEX.items():
        if skill.name in seen:
            continue
        # word-boundary match; tolerate hyphens/slashes in patterns
        escaped = re.escape(pattern)
        if re.search(rf"(?<![\w-]){escaped}(?![\w-])", lowered):
            seen.add(skill.name)
            found.append(skill)
    return found


def skill_names(text: str) -> list[str]:
    return [s.name for s in extract_skills(text)]


def get(name: str) -> Skill | None:
    return _BY_NAME.get(name.lower().strip())
