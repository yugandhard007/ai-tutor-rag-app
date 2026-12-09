"""Central configuration: corpus sources, paths, retrieval knobs and model choice.

Every module reads its settings from here, so adding a documentation source or
changing a model is a one-line change.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # optional: read a local .env when python-dotenv is installed
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

ROOT = Path(__file__).resolve().parent.parent
if load_dotenv is not None:
    load_dotenv(ROOT / ".env")


@dataclass(frozen=True)
class Source:
    """One documentation set the tutor can teach from."""

    key: str
    label: str
    repo: str
    commit: str  # pinned so the corpus (and the eval numbers) are reproducible
    docs_dirs: tuple[str, ...]  # folders to sparse-checkout
    docs_root: str  # folder whose files become pages
    url_base: str
    url_style: str  # "mkdocs" -> page/ ; "mintlify" -> page (no extension, no slash)
    exclude: tuple[str, ...] = ()
    extensions: tuple[str, ...] = (".md",)
    code_dir: str | None = None  # source package, used to expand API-reference stubs
    extra_dirs: tuple[str, ...] = field(default=())


SOURCES: dict[str, Source] = {
    s.key: s
    for s in (
        Source(
            key="ultralytics",
            label="Ultralytics YOLO",
            repo="https://github.com/ultralytics/ultralytics.git",
            commit="c1393ce4de85b88748b5c78e6ad9665deebad37c",
            docs_dirs=("docs/en",),
            docs_root="docs/en",
            url_base="https://docs.ultralytics.com/",
            url_style="mkdocs",
            # reference/ holds auto-generated API stubs; yolov5/ is a legacy product line.
            exclude=("reference/", "yolov5/", "platform/", "help/", "CNAME", "robots.txt"),
        ),
        Source(
            key="supervision",
            label="Roboflow Supervision",
            repo="https://github.com/roboflow/supervision.git",
            commit="07b9ea947d5c958a069e8b9740f9116b41b78245",
            docs_dirs=("docs", "src/supervision"),
            docs_root="docs",
            url_base="https://supervision.roboflow.com/latest/",
            url_style="mkdocs",
            exclude=("changelog", "deprecated.md", "code_of_conduct.md", "contact.md", "license.md",
                     "theme/", "stylesheets/", "javascripts/", "llms"),
            code_dir="src",
        ),
        Source(
            key="langgraph",
            label="LangGraph",
            repo="https://github.com/langchain-ai/docs.git",
            commit="c280da42e26e5788d8a1d977574a3ddfa226a18e",
            docs_dirs=("src/oss/langgraph",),
            docs_root="src/oss/langgraph",
            url_base="https://docs.langchain.com/oss/python/langgraph/",
            url_style="mintlify",
            exclude=("changelog-js.mdx",),
            extensions=(".mdx", ".md"),
        ),
    )
}

# --- paths --------------------------------------------------------------------
DATA_DIR = Path(os.getenv("TUTOR_DATA_DIR", ROOT / "data"))
CHECKOUT_DIR = DATA_DIR / "checkouts"
PAGES_DIR = DATA_DIR / "pages"  # cleaned markdown, one file per page (the agent can read these)
PAGES_FILE = DATA_DIR / "pages.jsonl"
CHUNKS_FILE = DATA_DIR / "chunks.jsonl"
INDEX_DIR = DATA_DIR / "index"

# --- chunking -----------------------------------------------------------------
CHUNK_MAX_TOKENS = 450
CHUNK_MIN_TOKENS = 80  # sections smaller than this are merged with their neighbour

# --- retrieval ----------------------------------------------------------------
CANDIDATES_PER_RETRIEVER = 20
RRF_K = 60
TOP_K = 6
CONTEXT_TOKEN_BUDGET = 3500
MAX_CHUNKS_PER_PAGE = 2  # keeps one long page from filling the whole context

# --- models -------------------------------------------------------------------
# Any LangChain chat-model id, e.g. "openai:gpt-5.4-mini" or "anthropic:claude-haiku-5-5".
CHAT_MODEL = os.getenv("TUTOR_CHAT_MODEL", "openai:gpt-5.4-mini")
JUDGE_MODEL = os.getenv("TUTOR_JUDGE_MODEL", CHAT_MODEL)
# "openai:text-embedding-3-small" (needs OPENAI_API_KEY) or "local:lsa" (no key, offline).
EMBEDDINGS = os.getenv("TUTOR_EMBEDDINGS", "openai:text-embedding-3-small")

# --- agent limits ---------------------------------------------------------------
MAX_TOOL_CALLS_PER_TURN = 8
DOC_TOOL_MAX_CHARS = 8000
