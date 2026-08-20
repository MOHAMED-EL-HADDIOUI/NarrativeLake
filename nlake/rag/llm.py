"""LLM provider adapters behind one tiny interface.

    class LLM(Protocol):
        def complete(self, system: str, prompt: str) -> str: ...

Providers:
  * LocalWriter   — deterministic, template-driven; no network, no key.
                    This is what makes the whole platform demo-able offline.
  * AnthropicLLM  — uses the `anthropic` SDK if installed + API key.
  * OpenAILLM     — uses the `openai` SDK if installed + API key.

Selection is config-driven (llm.provider). The report writer only ever
sees the interface, so grounding/citation logic never knows which model
wrote the words.
"""
from __future__ import annotations

import logging
import os
from typing import Protocol

log = logging.getLogger(__name__)


class LLM(Protocol):
    name: str

    def complete(self, system: str, prompt: str) -> str: ...


# ----------------------------------------------------------------------
# deterministic local writer
# ----------------------------------------------------------------------
class LocalWriter:
    """Rule-based writer. Produces fluent, data-anchored prose from
    structured story inputs. No hallucination possible: every sentence is
    templated over numbers that came from evidence packs."""

    name = "local"

    def complete(self, system: str, prompt: str) -> str:
        # The report writer passes pre-structured instructions; the local
        # writer treats `prompt` as a small directive DSL it already built.
        return prompt  # identity: callers render locally

    # convenience helpers used by report.py -------------------------------
    @staticmethod
    def direction_phrase(direction: str) -> str:
        return {
            "rising": "climbing steadily",
            "falling": "sliding steadily",
            "spike": "spiking sharply",
            "collapse": "collapsing sharply",
        }.get(direction, "holding roughly level")

    @staticmethod
    def growth_clause(growth_pct: float) -> str:
        if growth_pct > 0:
            return f"up {abs(growth_pct):.0f}%"
        return f"down {abs(growth_pct):.0f}%"


# ----------------------------------------------------------------------
# hosted providers
# ----------------------------------------------------------------------
class AnthropicLLM:
    name = "anthropic"

    def __init__(self, model: str = "claude-sonnet-5", temperature: float = 0.3,
                 max_tokens: int = 4000):
        import anthropic  # noqa: F401 — raise if not installed
        self._client = anthropic.Anthropic()
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def complete(self, system: str, prompt: str) -> str:
        resp = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            system=system,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")


class OpenAILLM:
    name = "openai"

    def __init__(self, model: str = "gpt-4o", temperature: float = 0.3,
                 max_tokens: int = 4000):
        import openai  # noqa: F401
        self._client = openai.OpenAI()
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def complete(self, system: str, prompt: str) -> str:
        resp = self._client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
        )
        return resp.choices[0].message.content or ""


def build_llm(provider: str, model: str = "", temperature: float = 0.3,
              max_tokens: int = 4000) -> LLM:
    provider = (provider or "local").lower()
    if provider == "anthropic":
        if not os.environ.get("ANTHROPIC_API_KEY"):
            log.warning("llm.provider=anthropic but no ANTHROPIC_API_KEY; "
                        "falling back to the local writer")
            return LocalWriter()
        try:
            return AnthropicLLM(model=model or "claude-sonnet-5",
                                temperature=temperature, max_tokens=max_tokens)
        except Exception as exc:
            log.warning("anthropic SDK unavailable (%s); using local writer", exc)
            return LocalWriter()
    if provider == "openai":
        if not os.environ.get("OPENAI_API_KEY"):
            log.warning("llm.provider=openai but no OPENAI_API_KEY; "
                        "falling back to the local writer")
            return LocalWriter()
        try:
            return OpenAILLM(model=model or "gpt-4o",
                             temperature=temperature, max_tokens=max_tokens)
        except Exception as exc:
            log.warning("openai SDK unavailable (%s); using local writer", exc)
            return LocalWriter()
    return LocalWriter()
