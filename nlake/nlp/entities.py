"""Lightweight entity extraction.

Extracts the entities that matter for the jobs-and-AI narrative:
organisations, locations and AI systems/products. Pattern + lexicon based,
deterministic. A spaCy NER model can replace this behind the same interface.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

AI_SYSTEMS = (
    "ChatGPT", "GPT-4", "GPT-5", "Claude", "Gemini", "Copilot", "Midjourney",
    "Stable Diffusion", "DALL-E", "Llama", "DeepSeek", "Mistral", "LLaMA",
    "GitHub Copilot", "Microsoft Copilot", "Amazon Q", "Siri", "Alexa",
)

# well-known employers seen in the domain; real ingestion adds more via caps
KNOWN_ORGS = {
    "DeepMind", "Anthropic", "OpenAI", "Stability AI", "Wayve", "Faculty",
    "Monzo", "Revolut", "Deliveroo", "Barclays", "HSBC", "Lloyds", "NatWest",
    "Amazon", "Google", "Microsoft", "Meta", "Apple", "IBM", "Accenture",
    "Deloitte", "PwC", "KPMG", "Capita", "Serco", "NHS", "BBC",
}


@dataclass(frozen=True)
class Entity:
    text: str
    label: str  # ORG | LOCATION | AI_SYSTEM


def extract_ai_systems(text: str) -> list[Entity]:
    found: list[Entity] = []
    seen: set[str] = set()
    for name in AI_SYSTEMS:
        if name.lower() in seen:
            continue
        if re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", text, flags=re.IGNORECASE):
            seen.add(name.lower())
            found.append(Entity(text=name, label="AI_SYSTEM"))
    return found


def extract_orgs(text: str) -> list[Entity]:
    found: list[Entity] = []
    for org in KNOWN_ORGS:
        if re.search(rf"(?<![\w-]){re.escape(org)}(?![\w-])", text, flags=re.IGNORECASE):
            found.append(Entity(text=org, label="ORG"))
    return found


def extract_locations(locations: list[str]) -> list[Entity]:
    """Normalize location strings into entities."""
    out: list[Entity] = []
    for loc in locations:
        loc = (loc or "").strip()
        if loc and loc.lower() != "unknown":
            out.append(Entity(text=loc, label="LOCATION"))
    return out
