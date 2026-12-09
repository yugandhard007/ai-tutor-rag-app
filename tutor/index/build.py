"""Step 3: embed every chunk and save the vector index to disk.

    python -m tutor.index.build                       # uses TUTOR_EMBEDDINGS
    python -m tutor.index.build --embeddings local:lsa

The index is a plain NumPy matrix of unit vectors (about 5k x 1536 floats for the
default corpus), so search is one matrix product: no vector database to run.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from tutor.index.embeddings import make_embedder
from tutor.settings import CHUNKS_FILE, EMBEDDINGS, INDEX_DIR


def index_dir(spec: str) -> Path:
    return INDEX_DIR / spec.replace(":", "__").replace("/", "_")


def build(spec: str) -> Path:
    chunks = [json.loads(line) for line in CHUNKS_FILE.open(encoding="utf-8")]
    texts = [c["search_text"] for c in chunks]
    folder = index_dir(spec)
    folder.mkdir(parents=True, exist_ok=True)

    started = time.time()
    embedder = make_embedder(spec)
    embedder.fit(texts)
    vectors = embedder.embed_documents(texts)
    embedder.save(folder)

    np.save(folder / "vectors.npy", vectors)
    (folder / "chunk_ids.json").write_text(json.dumps([c["chunk_id"] for c in chunks]))
    (folder / "meta.json").write_text(json.dumps({
        "embeddings": spec, "chunks": len(chunks), "dims": int(vectors.shape[1]),
        "build_seconds": round(time.time() - started, 1),
    }, indent=2))
    print(f"{spec}: {vectors.shape[0]} vectors x {vectors.shape[1]} dims -> {folder}")
    return folder


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--embeddings", default=EMBEDDINGS)
    build(parser.parse_args().embeddings)


if __name__ == "__main__":
    main()
