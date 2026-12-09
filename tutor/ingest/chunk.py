"""Step 2b: split pages into heading-aware chunks for search.

Rules:
- split at markdown headings, and remember the heading path (## > ###);
- never split inside a fenced code block (a half code example is useless);
- split long sections at paragraph boundaries, merge tiny ones with a neighbour;
- prefix each chunk's search text with "source > page > heading" so a chunk
  that only says "set it to 0.25" still carries what it is about.

    python -m tutor.ingest.chunk
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass

from tutor.settings import CHUNK_MAX_TOKENS, CHUNK_MIN_TOKENS, CHUNKS_FILE, PAGES_FILE, SOURCES
from tutor.textutil import estimate_tokens

HEADING = re.compile(r"^(#{2,4})\s+(.+?)\s*#*\s*$")
FENCE = re.compile(r"^\s*(```|~~~)")


@dataclass
class Chunk:
    chunk_id: str
    page_id: str
    source: str
    title: str
    heading: str
    url: str
    text: str
    search_text: str
    tokens: int


def slugify(heading: str) -> str:
    """MkDocs / Mintlify style anchor for a heading."""
    slug = re.sub(r"[`*_]", "", heading.lower())
    slug = re.sub(r"[^\w\s-]", "", slug)
    return re.sub(r"[\s]+", "-", slug).strip("-")


def split_sections(text: str) -> list[tuple[list[str], str]]:
    """Return [(heading_path, body)] in page order; headings inside code are ignored."""
    sections: list[tuple[list[str], list[str]]] = [([], [])]
    path: list[tuple[int, str]] = []
    in_code = False
    for line in text.split("\n"):
        if FENCE.match(line):
            in_code = not in_code
        match = None if in_code else HEADING.match(line)
        if match:
            level = len(match.group(1))
            path = [(lvl, h) for lvl, h in path if lvl < level] + [(level, match.group(2))]
            sections.append(([h for _, h in path], [line]))
        else:
            sections[-1][1].append(line)
    return [(heads, "\n".join(body).strip()) for heads, body in sections if "\n".join(body).strip()]


def split_blocks(body: str) -> list[str]:
    """Paragraphs and whole code blocks: the units a long section may be cut between."""
    blocks, current, in_code = [], [], False
    for line in body.split("\n"):
        if FENCE.match(line):
            in_code = not in_code
        if not line.strip() and not in_code:
            if current:
                blocks.append("\n".join(current))
                current = []
            continue
        current.append(line)
    if current:
        blocks.append("\n".join(current))
    return blocks


def pack(blocks: list[str], max_tokens: int) -> list[str]:
    """Greedily pack blocks into pieces of at most max_tokens (a single oversized block stays whole)."""
    pieces, current = [], []
    for block in blocks:
        if current and estimate_tokens("\n\n".join(current + [block])) > max_tokens:
            pieces.append("\n\n".join(current))
            current = []
        current.append(block)
    if current:
        pieces.append("\n\n".join(current))
    return pieces


def chunk_page(page: dict, max_tokens: int = CHUNK_MAX_TOKENS, min_tokens: int = CHUNK_MIN_TOKENS) -> list[Chunk]:
    # 1. sections -> pieces no larger than max_tokens
    pieces: list[tuple[list[str], str]] = []
    for heads, body in split_sections(page["text"]):
        for piece in pack(split_blocks(body), max_tokens):
            pieces.append((heads, piece))

    # 2. merge a small piece into the previous one when both fit
    merged: list[tuple[list[str], str]] = []
    for heads, text in pieces:
        if merged and (estimate_tokens(text) < min_tokens or estimate_tokens(merged[-1][1]) < min_tokens) \
                and estimate_tokens(merged[-1][1] + text) <= max_tokens:
            merged[-1] = (merged[-1][0] or heads, merged[-1][1] + "\n\n" + text)
        else:
            merged.append((heads, text))

    label = SOURCES[page["source"]].label
    chunks = []
    for i, (heads, text) in enumerate(merged):
        heading = " > ".join(heads)
        url = page["url"] + (f"#{slugify(heads[-1])}" if heads else "")
        chunks.append(Chunk(
            chunk_id=f"{page['page_id']}#{i}",
            page_id=page["page_id"],
            source=page["source"],
            title=page["title"],
            heading=heading,
            url=url,
            text=text,
            search_text=f"{label} > {page['title']}" + (f" > {heading}" if heading else "") + f"\n{text}",
            tokens=estimate_tokens(text),
        ))
    return chunks


def main() -> None:
    pages = [json.loads(line) for line in PAGES_FILE.open(encoding="utf-8")]
    n = 0
    with CHUNKS_FILE.open("w", encoding="utf-8") as fh:
        for page in pages:
            for chunk in chunk_page(page):
                fh.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
                n += 1
    print(f"{len(pages)} pages -> {n} chunks -> {CHUNKS_FILE}")


if __name__ == "__main__":
    main()
