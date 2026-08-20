"""Central configuration loader.

Loads config.yaml, expands ${ENV_VAR:default} placeholders from the
environment (optionally seeded from a .env file), and exposes typed path
helpers used by every pipeline stage.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
_ENV_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::([^}]*))?\}")


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader (no dependency): KEY=VALUE lines, # comments."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip())


def _expand(node: Any) -> Any:
    if isinstance(node, dict):
        return {k: _expand(v) for k, v in node.items()}
    if isinstance(node, list):
        return [_expand(v) for v in node]
    if isinstance(node, str):
        def _sub(m: re.Match) -> str:
            return os.environ.get(m.group(1), m.group(2) or "")
        return _ENV_RE.sub(_sub, node)
    return node


class Config:
    def __init__(self, raw: dict[str, Any], root: Path):
        self.raw = raw
        self.root = root

    # -- generic access ------------------------------------------------
    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self.raw
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def section(self, name: str) -> dict[str, Any]:
        node = self.raw.get(name, {})
        if not isinstance(node, dict):
            raise ValueError(f"config section {name!r} is not a mapping")
        return node

    # -- path helpers --------------------------------------------------
    def path(self, dotted: str, default: str | None = None) -> Path:
        value = self.get(dotted, default)
        if value is None:
            raise KeyError(f"no path configured at {dotted!r}")
        p = Path(str(value))
        return p if p.is_absolute() else self.root / p

    def ensure(self, dotted: str, default: str | None = None) -> Path:
        p = self.path(dotted, default)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def ingestion_mode(self) -> str:
        return str(self.get("ingestion.mode", "offline"))

    @property
    def is_offline(self) -> bool:
        return self.ingestion_mode == "offline"


def load_config(path: str | Path | None = None) -> Config:
    cfg_path = Path(path) if path else REPO_ROOT / "config.yaml"
    _load_dotenv(cfg_path.parent / ".env")
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    return Config(_expand(raw), cfg_path.parent)
