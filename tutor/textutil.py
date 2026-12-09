"""Small text helpers shared by ingestion, retrieval and evaluation."""

from __future__ import annotations

import re

WORD = re.compile(r"[a-z0-9_]+")


def estimate_tokens(text: str) -> int:
    """About four characters per token for English prose and code; exact counts are not needed."""
    return max(1, len(text) // 4)


def tokenize(text: str) -> list[str]:
    """Lower-case word tokens. Keeps snake_case identifiers (conf_thres, thread_id) whole and
    also emits their parts, so a query for "thread id" still matches `thread_id`."""
    tokens = []
    for tok in WORD.findall(text.lower()):
        tokens.append(tok)
        if "_" in tok:
            tokens.extend(p for p in tok.split("_") if p)
    return tokens
