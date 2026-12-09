"""Hybrid retrieval: BM25 + dense vectors, fused with Reciprocal Rank Fusion.

    query ──► BM25 (exact words: `conf`, `InMemorySaver`, `ByteTrack`)  ─┐
          └─► dense (meaning: "make the tracker keep IDs longer")       ─┴─► RRF ─► page cap ─► token budget

Both rankers are filtered to the sources the learner selected. The result is a
short list of passages with title, heading and a deep link to the docs.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import numpy as np
from rank_bm25 import BM25Okapi

from tutor.index.build import index_dir
from tutor.index.embeddings import make_embedder
from tutor.settings import (
    CANDIDATES_PER_RETRIEVER,
    CHUNKS_FILE,
    CONTEXT_TOKEN_BUDGET,
    EMBEDDINGS,
    MAX_CHUNKS_PER_PAGE,
    RRF_K,
    SOURCES,
    TOP_K,
)
from tutor.textutil import tokenize

Mode = Literal["bm25", "dense", "hybrid"]


def rrf(rankings: list[list[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion: score(d) = sum over rankings of 1 / (k + rank(d))."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


@dataclass
class Passage:
    rank: int
    chunk_id: str
    page_id: str
    source: str
    title: str
    heading: str
    url: str
    text: str
    found_by: list[str]

    def as_dict(self) -> dict:
        return self.__dict__.copy()


class Retriever:
    def __init__(self, embeddings: str = EMBEDDINGS) -> None:
        self.chunks = [json.loads(line) for line in CHUNKS_FILE.open(encoding="utf-8")]
        self.by_id = {c["chunk_id"]: c for c in self.chunks}
        self.bm25 = BM25Okapi([tokenize(c["search_text"]) for c in self.chunks])

        folder = index_dir(embeddings)
        if not (folder / "vectors.npy").exists():
            raise FileNotFoundError(f"no index for {embeddings!r}; run: python -m tutor.index.build --embeddings {embeddings}")
        self.embedder = make_embedder(embeddings, folder)
        self.vectors = np.load(folder / "vectors.npy")
        ids = json.loads((folder / "chunk_ids.json").read_text())
        if ids != [c["chunk_id"] for c in self.chunks]:
            raise RuntimeError("chunks.jsonl changed since the index was built; rebuild the index")
        self.source_of = np.array([c["source"] for c in self.chunks])

    # -- rankers -----------------------------------------------------------------
    def _mask(self, sources: list[str] | None) -> np.ndarray:
        return np.isin(self.source_of, sources) if sources else np.ones(len(self.chunks), bool)

    def rank_bm25(self, query: str, sources: list[str] | None = None, k: int = CANDIDATES_PER_RETRIEVER) -> list[str]:
        scores = np.where(self._mask(sources), self.bm25.get_scores(tokenize(query)), -np.inf)
        order = np.argsort(-scores)[:k]
        return [self.chunks[i]["chunk_id"] for i in order if scores[i] > 0]

    def rank_dense(self, query: str, sources: list[str] | None = None, k: int = CANDIDATES_PER_RETRIEVER) -> list[str]:
        scores = np.where(self._mask(sources), self.vectors @ self.embedder.embed_query(query), -np.inf)
        order = np.argsort(-scores)[:k]
        return [self.chunks[i]["chunk_id"] for i in order]

    # -- full pipeline -------------------------------------------------------------
    def search(self, query: str, sources: list[str] | None = None, mode: Mode = "hybrid",
               top_k: int = TOP_K, token_budget: int = CONTEXT_TOKEN_BUDGET) -> list[Passage]:
        sources = [s for s in (sources or []) if s in SOURCES] or None
        lists: dict[str, list[str]] = {}
        if mode in ("bm25", "hybrid"):
            lists["keyword"] = self.rank_bm25(query, sources)
        if mode in ("dense", "hybrid"):
            lists["vector"] = self.rank_dense(query, sources)

        passages: list[Passage] = []
        per_page: dict[str, int] = {}
        used = 0
        for chunk_id, _score in rrf(list(lists.values())):
            chunk = self.by_id[chunk_id]
            if per_page.get(chunk["page_id"], 0) >= MAX_CHUNKS_PER_PAGE:
                continue
            if used + chunk["tokens"] > token_budget:
                continue
            per_page[chunk["page_id"]] = per_page.get(chunk["page_id"], 0) + 1
            used += chunk["tokens"]
            passages.append(Passage(
                rank=len(passages) + 1, chunk_id=chunk_id, page_id=chunk["page_id"], source=chunk["source"],
                title=chunk["title"], heading=chunk["heading"], url=chunk["url"], text=chunk["text"],
                found_by=[name for name, ranked in lists.items() if chunk_id in ranked],
            ))
            if len(passages) == top_k:
                break
        return passages


@lru_cache(maxsize=4)
def get_retriever(embeddings: str = EMBEDDINGS) -> Retriever:
    return Retriever(embeddings)
