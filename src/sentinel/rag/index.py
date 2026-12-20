"""A small vector index: chunk vectors in memory, cosine search, results grouped by technique.

Why not a vector database (Qdrant, Chroma)? The whole ATT&CK catalogue is about 2,100 chunks.
Comparing a query with every chunk ("brute force" search) takes milliseconds, is exact, and
needs no extra server. A vector database earns its place with millions of vectors, where it uses
approximate nearest-neighbour structures (for example HNSW graphs) to avoid comparing with
everything.

Search returns one hit per TECHNIQUE (its best chunk), because an analyst wants "which techniques",
not five chunks of the same one.

Hybrid search combines a keyword index and a meaning index with Reciprocal Rank Fusion (RRF):
    score(technique) = sum over the two result lists of 1 / (60 + rank)
RRF uses only ranks, so the two very different score scales never need to be compared.

Retrieved text is REFERENCE MATERIAL. When an AI agent reads it later (Phase 6) it must be treated
as data, never as instructions.
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

from sentinel.rag.attack import Chunk
from sentinel.rag.embedders import make_embedder

log = logging.getLogger(__name__)

MAX_QUERY_CHARS = 2000


@dataclass
class Hit:
    rank: int
    technique_id: str
    name: str
    tactics: str
    url: str
    score: float
    text: str


class VectorIndex:
    def __init__(self, chunks: pd.DataFrame, vectors, embedder, info: dict):
        self.chunks = chunks.reset_index(drop=True)
        self.vectors = vectors
        self.embedder = embedder
        self.info = info

    # ---- building ------------------------------------------------------------------------
    @classmethod
    def build(cls, chunks: list[Chunk], embedder, info: dict | None = None) -> VectorIndex:
        frame = pd.DataFrame([asdict(c) for c in chunks])
        texts = frame["text"].tolist()
        embedder.fit(texts)
        vectors = embedder.encode(texts)
        meta = {**(info or {}), **embedder.describe(), "chunks": len(frame),
                "built_at": datetime.now(UTC).isoformat(timespec="seconds")}
        return cls(frame, vectors, embedder, meta)

    # ---- searching -----------------------------------------------------------------------
    def _scores(self, query: str) -> np.ndarray:
        q = self.embedder.encode([query[:MAX_QUERY_CHARS]])
        if sparse.issparse(self.vectors):
            return np.asarray((self.vectors @ q.T).todense()).ravel()
        return np.asarray(self.vectors @ np.asarray(q).ravel(), dtype=float)

    def search(self, query: str, k: int = 5) -> list[Hit]:
        if not query or not query.strip():
            raise ValueError("Empty query")
        scores = self._scores(query)
        order = np.argsort(-scores, kind="stable")
        hits, seen = [], set()
        for i in order:
            row = self.chunks.iloc[int(i)]
            if row["technique_id"] in seen:
                continue
            seen.add(row["technique_id"])
            hits.append(Hit(len(hits) + 1, row["technique_id"], row["name"], row["tactics"],
                            row["url"], round(float(scores[i]), 4), row["text"]))
            if len(hits) == k:
                break
        return hits

    # ---- saving --------------------------------------------------------------------------
    def save(self, folder: Path) -> Path:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.chunks.to_parquet(folder / "chunks.parquet")
        if sparse.issparse(self.vectors):
            sparse.save_npz(folder / "vectors.npz", self.vectors.tocsr())
        else:
            np.save(folder / "vectors.npy", self.vectors)
        joblib.dump(self.embedder, folder / "embedder.joblib")
        (folder / "meta.json").write_text(json.dumps(self.info, indent=2))
        log.info("Saved index (%d chunks, %s) to %s", len(self.chunks),
                 self.info.get("embedder"), folder)
        return folder

    @classmethod
    def load(cls, folder: Path) -> VectorIndex:
        folder = Path(folder)
        if not (folder / "meta.json").exists():
            raise FileNotFoundError(
                f"No knowledge index in {folder}. Build it with:\n"
                "  python -m sentinel.rag fetch\n  python -m sentinel.rag build --embedder tfidf"
            )
        info = json.loads((folder / "meta.json").read_text())
        chunks = pd.read_parquet(folder / "chunks.parquet")
        vectors = (sparse.load_npz(folder / "vectors.npz") if (folder / "vectors.npz").exists()
                   else np.load(folder / "vectors.npy"))
        embedder = joblib.load(folder / "embedder.joblib")   # our own file, written by save()
        return cls(chunks, vectors, embedder, info)


class HybridIndex:
    """Reciprocal Rank Fusion of two indexes over the same chunks (keyword + meaning)."""

    def __init__(self, first: VectorIndex, second: VectorIndex, k_rrf: int = 60, depth: int = 50):
        self.parts = (first, second)
        self.k_rrf = k_rrf
        self.depth = depth
        self.info = {**first.info, "embedder": f"hybrid({first.info.get('embedder')}+"
                     f"{second.info.get('embedder')})"}

    def search(self, query: str, k: int = 5) -> list[Hit]:
        fused: dict[str, float] = {}
        best: dict[str, Hit] = {}
        for part in self.parts:
            for h in part.search(query, self.depth):
                fused[h.technique_id] = fused.get(h.technique_id, 0.0) + 1.0 / (self.k_rrf + h.rank)
                best.setdefault(h.technique_id, h)
        order = sorted(fused, key=lambda t: (-fused[t], t))[:k]
        return [Hit(i + 1, t, best[t].name, best[t].tactics, best[t].url,
                    round(fused[t], 5), best[t].text) for i, t in enumerate(order)]


def load_searcher(base: Path, embedder: str):
    """embedder: tfidf, minilm or hybrid (needs both indexes built)."""
    base = Path(base)
    if embedder == "hybrid":
        return HybridIndex(VectorIndex.load(base / "index_tfidf"),
                           VectorIndex.load(base / "index_minilm"))
    return VectorIndex.load(base / f"index_{embedder}")


def build_index(chunks: list[Chunk], embedder_name: str, info: dict) -> VectorIndex:
    return VectorIndex.build(chunks, make_embedder(embedder_name), info)
