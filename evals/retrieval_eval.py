"""Retrieval evaluation: does the search tool put a correct page in front of the model?

For every labelled question, each retrieval mode (BM25, dense, hybrid) returns its
top passages. A question is a hit at k when a gold page is among the first k
passages. Multi-source questions list one group of acceptable pages per part;
their score is the share of groups found (group recall).

    python -m evals.retrieval_eval --embeddings local:lsa
    python -m evals.retrieval_eval --embeddings openai:text-embedding-3-small

Writes evals/results/retrieval_<embeddings>.md and .json.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

from tutor.retrieve import Retriever
from tutor.settings import EMBEDDINGS, TOP_K

HERE = Path(__file__).parent
MODES = ("bm25", "dense", "hybrid")
KS = (1, 3, TOP_K)


def load_questions(path: Path = HERE / "questions.jsonl") -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def first_hit_rank(pages: list[str], gold: set[str]) -> int | None:
    return next((i for i, p in enumerate(pages, start=1) if p in gold), None)


def score_question(pages: list[str], groups: list[list[str]]) -> dict:
    ranks = [first_hit_rank(pages, set(g)) for g in groups]
    first = min((r for r in ranks if r), default=None)
    row = {f"hit@{k}": float(first is not None and first <= k) for k in KS}
    row["mrr"] = 1.0 / first if first else 0.0
    row["group_recall"] = sum(r is not None for r in ranks) / len(groups)
    return row


def evaluate(embeddings: str) -> dict:
    retriever = Retriever(embeddings)
    questions = [q for q in load_questions() if q["gold"]]
    results: dict[str, dict] = {}
    per_question = []
    for mode in MODES:
        rows, by_cat, latencies = [], defaultdict(list), []
        for q in questions:
            started = time.perf_counter()
            passages = retriever.search(q["question"], mode=mode)
            latencies.append((time.perf_counter() - started) * 1000)
            row = score_question([p.page_id for p in passages], q["gold"])
            rows.append(row)
            by_cat[q["category"]].append(row)
            per_question.append({"id": q["id"], "mode": mode, **row, "pages": [p.page_id for p in passages]})

        def mean(rs: list[dict]) -> dict:
            return {key: round(statistics.mean(r[key] for r in rs), 3) for key in rs[0]}

        results[mode] = {
            "overall": mean(rows),
            "by_category": {cat: mean(rs) | {"n": len(rs)} for cat, rs in sorted(by_cat.items())},
            "latency_ms_p50": round(statistics.median(latencies), 1),
        }
    return {"embeddings": embeddings, "n_questions": len(questions), "top_k": TOP_K,
            "modes": results, "per_question": per_question}


def to_markdown(report: dict) -> str:
    keys = [f"hit@{k}" for k in KS] + ["mrr"]
    lines = [f"# Retrieval eval: `{report['embeddings']}`", "",
             f"{report['n_questions']} labelled questions, top-{report['top_k']} passages, page-level match.", "",
             "| mode | " + " | ".join(keys) + " | p50 latency |", "|---" * (len(keys) + 2) + "|"]
    for mode, res in report["modes"].items():
        o = res["overall"]
        lines.append(f"| {mode} | " + " | ".join(f"{o[k]:.2f}" for k in keys) + f" | {res['latency_ms_p50']} ms |")
    cats = list(next(iter(report["modes"].values()))["by_category"])
    lines += ["", f"Hit@{TOP_K} by question type (multi-source: share of parts found):", "",
              "| mode | " + " | ".join(f"{c} (n={report['modes']['hybrid']['by_category'][c]['n']})" for c in cats) + " |",
              "|---" * (len(cats) + 1) + "|"]
    for mode, res in report["modes"].items():
        cells = [res["by_category"][c]["group_recall" if c == "multi" else f"hit@{TOP_K}"] for c in cats]
        lines.append(f"| {mode} | " + " | ".join(f"{v:.2f}" for v in cells) + " |")
    misses = sorted({r["id"] for r in report["per_question"] if r["mode"] == "hybrid" and not r[f"hit@{TOP_K}"]})
    lines += ["", f"Hybrid misses at {TOP_K}: {', '.join(misses) or 'none'}"]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--embeddings", default=EMBEDDINGS)
    args = parser.parse_args()
    report = evaluate(args.embeddings)
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    stem = "retrieval_" + args.embeddings.replace(":", "_").replace("/", "_")
    (out / f"{stem}.json").write_text(json.dumps(report, indent=1))
    markdown = to_markdown(report)
    (out / f"{stem}.md").write_text(markdown)
    print(markdown)


if __name__ == "__main__":
    main()
