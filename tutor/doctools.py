"""Read-only documentation tools the agent can call.

Search alone is not enough for a tutor: a retrieved chunk often holds half of a
code example, and exact API names are easier to find with a literal search. So
the agent also gets three "browse" tools over the cleaned pages on disk.

They are plain Python functions, not a shell: no subprocess, no regex from the
model (literal matching only, so no catastrophic backtracking), every path is
resolved and must stay inside data/pages/, and every output is size-capped.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from tutor.settings import DOC_TOOL_MAX_CHARS, PAGES_DIR, PAGES_FILE, SOURCES


class DocToolError(ValueError):
    """A tool call the model should fix and retry (the message is returned to it)."""


@lru_cache(maxsize=1)
def page_index() -> dict[str, dict]:
    pages = {}
    for line in PAGES_FILE.open(encoding="utf-8"):
        record = json.loads(line)
        pages[record["page_id"]] = {k: record[k] for k in ("page_id", "source", "title", "url")}
    return pages


def resolve_page(page_id: str, root: Path = PAGES_DIR) -> Path:
    """Map a page id to its file, refusing anything outside the pages folder."""
    page_id = page_id.strip().lstrip("/")
    if not page_id.endswith(".md"):
        page_id += ".md"
    path = (root / page_id).resolve()
    if not path.is_relative_to(root.resolve()):
        raise DocToolError(f"'{page_id}' is outside the documentation folder")
    if not path.is_file():
        raise DocToolError(f"no page '{page_id}'. Use list_pages or find_in_docs to get a valid page id.")
    return path


def _cap(text: str, limit: int = DOC_TOOL_MAX_CHARS) -> str:
    return text if len(text) <= limit else text[:limit] + f"\n... [cut at {limit} characters]"


def read_page(page_id: str, start_line: int = 1, end_line: int = 150, root: Path = PAGES_DIR) -> str:
    """Return lines start_line..end_line of a page, numbered, plus how many lines it has."""
    if start_line < 1 or end_line < start_line:
        raise DocToolError("need 1 <= start_line <= end_line")
    end_line = min(end_line, start_line + 299)  # at most 300 lines per call
    lines = resolve_page(page_id, root).read_text(encoding="utf-8").split("\n")
    body = "\n".join(f"{n:4d}  {lines[n - 1]}" for n in range(start_line, min(end_line, len(lines)) + 1))
    more = f"\n[page has {len(lines)} lines; read more with start_line={end_line + 1}]" if end_line < len(lines) else ""
    return _cap(body) + more


def find_in_docs(text: str, source: str | None = None, max_hits: int = 20, root: Path = PAGES_DIR) -> str:
    """Case-insensitive literal search. Returns `page_id:line: content` hits."""
    needle = text.strip().lower()
    if not 2 <= len(needle) <= 100:
        raise DocToolError("search text must be 2-100 characters")
    if source and source not in SOURCES:
        raise DocToolError(f"unknown source '{source}'; choose from {', '.join(SOURCES)}")
    max_hits = max(1, min(max_hits, 50))
    folders = [root / source] if source else [root / s for s in SOURCES]
    hits: list[str] = []
    for folder in folders:
        for path in sorted(folder.rglob("*.md")):
            for n, line in enumerate(path.read_text(encoding="utf-8").split("\n"), start=1):
                if needle in line.lower():
                    hits.append(f"{path.relative_to(root).as_posix()}:{n}: {line.strip()[:200]}")
                    if len(hits) >= max_hits:
                        return _cap("\n".join(hits) + f"\n[stopped at {max_hits} hits; narrow the search]")
    return "\n".join(hits) if hits else f"no matches for '{text}'"


def list_pages(source: str, prefix: str = "") -> str:
    """List page ids and titles of one source, optionally under a folder prefix."""
    if source not in SOURCES:
        raise DocToolError(f"unknown source '{source}'; choose from {', '.join(SOURCES)}")
    rows = [f"{p['page_id']}  |  {p['title']}" for p in page_index().values()
            if p["source"] == source and p["page_id"].startswith(f"{source}/{prefix}")]
    return _cap("\n".join(rows) or "no pages under that prefix")
