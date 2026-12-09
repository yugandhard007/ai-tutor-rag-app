"""Embedding back-ends behind one tiny interface.

- "openai:<model>"  OpenAI embeddings (needs OPENAI_API_KEY). The default.
- "local:lsa"      TF-IDF + truncated SVD (latent semantic analysis). Runs offline with
                   no key. It is a weak "dense" baseline, used for CI and for comparing
                   against real neural embeddings in the evals.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    name: str

    def fit(self, texts: list[str]) -> None: ...
    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...
    def save(self, folder: Path) -> None: ...


def _normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return (matrix / np.clip(norms, 1e-12, None)).astype(np.float32)


class OpenAIEmbedder:
    def __init__(self, model: str) -> None:
        from openai import OpenAI

        self.name = f"openai:{model}"
        self.model = model
        self.client = OpenAI()

    def fit(self, texts: list[str]) -> None:  # nothing to learn
        pass

    def _embed(self, texts: list[str]) -> np.ndarray:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), 256):
            batch = [t[:24_000] for t in texts[start:start + 256]]  # stay under the 8k-token input cap
            response = self.client.embeddings.create(model=self.model, input=batch)
            vectors.extend(item.embedding for item in response.data)
        return _normalize(np.array(vectors))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts)

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([text])[0]

    def save(self, folder: Path) -> None:
        pass


class LSAEmbedder:
    def __init__(self, dims: int = 256) -> None:
        self.name = "local:lsa"
        self.dims = dims
        self.vectorizer = None
        self.svd = None

    def fit(self, texts: list[str]) -> None:
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vectorizer = TfidfVectorizer(sublinear_tf=True, min_df=2, max_df=0.5,
                                          token_pattern=r"[A-Za-z_][A-Za-z0-9_]+")
        tfidf = self.vectorizer.fit_transform(texts)
        self.svd = TruncatedSVD(n_components=self.dims, random_state=0).fit(tfidf)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return _normalize(self.svd.transform(self.vectorizer.transform(texts)))

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]

    def save(self, folder: Path) -> None:
        with (folder / "lsa.pkl").open("wb") as fh:
            pickle.dump({"vectorizer": self.vectorizer, "svd": self.svd}, fh)

    @classmethod
    def load(cls, folder: Path) -> LSAEmbedder:
        embedder = cls()
        with (folder / "lsa.pkl").open("rb") as fh:
            state = pickle.load(fh)  # our own artefact, written by build_index
        embedder.vectorizer, embedder.svd = state["vectorizer"], state["svd"]
        return embedder


def make_embedder(spec: str, folder: Path | None = None) -> Embedder:
    kind, _, model = spec.partition(":")
    if kind == "openai":
        return OpenAIEmbedder(model)
    if kind == "local" and model == "lsa":
        if folder is not None and (folder / "lsa.pkl").exists():
            return LSAEmbedder.load(folder)
        return LSAEmbedder()
    raise ValueError(f"unknown embeddings spec {spec!r}; use 'openai:<model>' or 'local:lsa'")
