"""Deterministic text embeddings + a lightweight vector store.

Embedding model: hashed character n-gram TF (feature hashing). It is not a
neural embedding — but it is *stable, reproducible, dependency-free* and
captures lexical semantics well enough that RAG retrieval and topic
clustering behave correctly. The `Embedder` protocol matches what a
sentence-transformers model would expose, so swapping in a real encoder is
a one-line change in config.

Vector store: numpy arrays + a JSONL metadata sidecar, persisted to disk.
Retrieval is brute-force cosine similarity (fine at this scale; the
interface matches Qdrant/pgvector semantics so it can be swapped out).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray: ...


class HashingEmbedder:
    """Feature-hashing over word and char n-grams. Deterministic."""

    def __init__(self, dim: int = 256):
        self.dim = dim

    def _tokens(self, text: str) -> list[str]:
        text = text.lower()
        words = [w for w in "".join(
            c if c.isalnum() else " " for c in text).split() if len(w) > 1]
        grams: list[str] = list(words)
        # char trigrams per word capture sub-word signal
        for w in words:
            if len(w) >= 4:
                padded = f"#{w}#"
                grams.extend(padded[i:i + 3] for i in range(len(padded) - 2))
        return grams

    def _hash(self, token: str) -> tuple[int, int]:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % self.dim
        sign = 1 if digest[4] & 1 else -1
        return idx, sign

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for token in self._tokens(text):
                idx, sign = self._hash(token)
                out[i, idx] += sign
            norm = np.linalg.norm(out[i])
            if norm > 0:
                out[i] /= norm
        return out


@dataclass
class VectorHit:
    doc_id: str
    score: float
    text: str
    payload: dict = field(default_factory=dict)


class VectorStore:
    """Parquet/numpy-backed vector store with cosine retrieval."""

    def __init__(self, root: Path, embedder: Embedder | None = None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder or HashingEmbedder()
        self._vectors: np.ndarray | None = None
        self._records: list[dict] = []
        self._id_to_idx: dict[str, int] = {}
        self._load()

    # ------------------------------------------------------------------
    @property
    def _vec_path(self) -> Path:
        return self.root / "vectors.npy"

    @property
    def _meta_path(self) -> Path:
        return self.root / "meta.jsonl"

    def _load(self) -> None:
        if self._vec_path.exists() and self._meta_path.exists():
            self._vectors = np.load(self._vec_path)
            self._records = [
                json.loads(line)
                for line in self._meta_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            # first occurrence wins, exactly like the old linear scan:
            # if the sidecar ever holds duplicate ids, upsert() replaces the
            # same record it always replaced.
            self._id_to_idx = {}
            for i, r in enumerate(self._records):
                self._id_to_idx.setdefault(r["doc_id"], i)

    def save(self) -> None:
        if self._vectors is not None:
            np.save(self._vec_path, self._vectors)
        with self._meta_path.open("w", encoding="utf-8") as fh:
            for rec in self._records:
                fh.write(json.dumps(rec, default=str) + "\n")

    # ------------------------------------------------------------------
    def upsert(self, doc_id: str, text: str, payload: dict | None = None,
               vector: np.ndarray | None = None) -> None:
        """Insert or replace one document."""
        vec = vector if vector is not None else self.embedder.embed([text])[0]
        idx = self._id_to_idx.get(doc_id)     # O(1): indexing stays linear overall
        record = {"doc_id": doc_id, "text": text, "payload": payload or {}}
        if idx is None:
            idx = len(self._records)
            self._records.append(record)
            self._id_to_idx[doc_id] = idx
            self._vectors = vec.reshape(1, -1) if self._vectors is None else \
                np.vstack([self._vectors, vec.reshape(1, -1)])
        else:
            self._records[idx] = record
            assert self._vectors is not None
            self._vectors[idx] = vec

    def add_dataframe(self, df: pd.DataFrame, id_col: str, text_col: str,
                      payload_cols: list[str] | None = None, batch: int = 512) -> int:
        """Bulk-index a DataFrame. Returns number of docs indexed."""
        if df.empty:
            return 0
        texts = df[text_col].astype(str).tolist()
        payload_cols = payload_cols or []
        added = 0
        for start in range(0, len(texts), batch):
            chunk = texts[start:start + batch]
            vecs = self.embedder.embed(chunk)
            for j, (text, vec) in enumerate(zip(chunk, vecs)):
                row = df.iloc[start + j]
                self.upsert(str(row[id_col]), text,
                            payload={c: row[c] for c in payload_cols if c in df.columns},
                            vector=vec)
                added += 1
        return added

    # ------------------------------------------------------------------
    def search(self, query: str, k: int = 6, min_score: float = 0.0) -> list[VectorHit]:
        if self._vectors is None or not len(self._records):
            return []
        q = self.embedder.embed([query])[0]
        scores = self._vectors @ q  # vectors are unit-norm → cosine
        order = np.argsort(scores)[::-1][:k]
        hits = []
        for i in order:
            score = float(scores[i])
            if score < min_score:
                continue
            rec = self._records[int(i)]
            hits.append(VectorHit(doc_id=rec["doc_id"], score=score,
                                  text=rec["text"], payload=rec.get("payload", {})))
        return hits

    def __len__(self) -> int:
        return len(self._records)
