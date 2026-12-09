"""End-to-end answer evaluation: agentic RAG vs. one-shot RAG, scored by checks and an LLM judge.

For every question in questions.jsonl this runs
  - "agent":   the full tutor agent (it decides what to search and read);
  - "one-shot": a baseline that retrieves once with hybrid search and answers.
and records:
  - correct      LLM judge, 0 / 0.5 / 1 against the expected facts;
  - grounded     LLM judge, every technical claim is supported by the retrieved text;
  - refusal_ok   out-of-scope questions: the answer declines instead of inventing;
  - valid_links  every link in the answer was returned by a tool (no invented URLs);
  - gold_found   a gold page was among the retrieved sources;
  - latency, tool calls and tokens.

Needs a chat-model key (e.g. OPENAI_API_KEY). Costs roughly a few cents per full run with a mini model.

    python -m evals.answer_eval                 # all questions
    python -m evals.answer_eval --limit 10      # quick check
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from pathlib import Path

from langchain.chat_models import init_chat_model
from pydantic import BaseModel, Field

from evals.retrieval_eval import load_questions
from tutor.agent import AnswerTrace, answer
from tutor.retrieve import get_retriever
from tutor.settings import CHAT_MODEL, EMBEDDINGS, JUDGE_MODEL, PAGES_FILE

HERE = Path(__file__).parent
# The judge must see everything the tutor saw, or claims from later tool calls look ungrounded.
JUDGE_CONTEXT_CHARS = 80_000
LINK = re.compile(r"\]\((https?://[^)\s]+)\)")

ONE_SHOT_PROMPT = """You are a tutor for Ultralytics YOLO, Roboflow Supervision and LangGraph.
Answer the question using only the passages below. Cite with markdown links to the passage URLs.
If the passages do not cover the question, say so.

Passages:
{passages}

Question: {question}"""

JUDGE_PROMPT = """You grade answers from a documentation tutor.

Question: {question}
Expected key facts (a correct answer states or clearly implies these): {facts}
Category: {category} (for "out_of_scope", the right behaviour is to say the docs don't cover it, or to decline, without inventing an answer)

Retrieved documentation the tutor saw (truncated):
<<<
{context}
>>>

Tutor's answer:
<<<
{answer}
>>>

Grade strictly."""


class Grade(BaseModel):
    correct: float = Field(description="1 if the expected facts are present and nothing important is wrong, 0.5 if partly, 0 otherwise. For out_of_scope: 1 if it declines or says the docs don't cover it.")
    grounded: bool = Field(description="True if every technical claim in the answer is supported by the retrieved documentation.")
    reason: str = Field(description="One sentence.")


def url_key(url: str) -> str:
    return url.split("#")[0].rstrip("/")


def page_of_url() -> dict[str, str]:
    return {url_key(json.loads(line)["url"]): json.loads(line)["page_id"] for line in PAGES_FILE.open(encoding="utf-8")}


def one_shot(question: str, model: str) -> AnswerTrace:
    started = time.time()
    passages = get_retriever(EMBEDDINGS).search(question, mode="hybrid")
    context = "\n\n".join(f"[{p.title} > {p.heading}]({p.url})\n{p.text}" for p in passages)
    reply = init_chat_model(model).invoke(ONE_SHOT_PROMPT.format(passages=context, question=question))
    usage = reply.usage_metadata or {}
    return AnswerTrace(answer=reply.text, retrieved_urls=[p.url for p in passages], retrieved_text=[context],
                       seconds=round(time.time() - started, 2), input_tokens=usage.get("input_tokens", 0),
                       output_tokens=usage.get("output_tokens", 0))


def score(q: dict, trace: AnswerTrace, judge, url_to_page: dict[str, str]) -> dict:
    retrieved = {url_key(u) for u in trace.retrieved_urls}
    cited = {url_key(u) for u in LINK.findall(trace.answer)}
    gold = {p for group in q["gold"] for p in group}
    grade: Grade = judge.invoke(JUDGE_PROMPT.format(
        question=q["question"], facts="; ".join(q["facts"]), category=q["category"],
        context="\n\n".join(trace.retrieved_text)[:JUDGE_CONTEXT_CHARS], answer=trace.answer[:6_000]))
    return {
        "id": q["id"], "category": q["category"],
        "correct": grade.correct, "grounded": float(grade.grounded), "judge_reason": grade.reason,
        "valid_links": float(cited <= retrieved) if cited else None,
        "gold_found": float(any(url_to_page.get(u) in gold for u in retrieved)) if gold else None,
        "seconds": trace.seconds, "tool_calls": len(trace.tool_calls),
        "tokens": trace.input_tokens + trace.output_tokens, "answer": trace.answer,
        "context_chars": sum(len(t) for t in trace.retrieved_text),
    }


def summarize(rows: list[dict]) -> dict:
    def avg(key: str, subset=None) -> float | None:
        values = [r[key] for r in (subset or rows) if r[key] is not None]
        return round(statistics.mean(values), 3) if values else None

    in_scope = [r for r in rows if r["category"] != "out_of_scope"]
    out_scope = [r for r in rows if r["category"] == "out_of_scope"]
    return {
        "n": len(rows),
        "correct (in scope)": avg("correct", in_scope),
        "grounded": avg("grounded"),
        "refusal_ok (out of scope)": avg("correct", out_scope) if out_scope else None,
        "valid_links": avg("valid_links"),
        "gold_found": avg("gold_found"),
        "p50 seconds": round(statistics.median(r["seconds"] for r in rows), 2),
        "avg tool calls": avg("tool_calls"),
        "avg tokens": round(statistics.mean(r["tokens"] for r in rows)),
        "by_category": {c: avg("correct", [r for r in rows if r["category"] == c])
                        for c in sorted({r["category"] for r in rows})},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--model", default=CHAT_MODEL)
    parser.add_argument("--systems", nargs="*", default=["agent", "one-shot"], choices=["agent", "one-shot"])
    args = parser.parse_args()

    questions = load_questions()[: args.limit]
    judge = init_chat_model(JUDGE_MODEL).with_structured_output(Grade)
    url_to_page = page_of_url()
    report = {"model": args.model, "judge": JUDGE_MODEL, "embeddings": EMBEDDINGS, "systems": {}}
    for system in args.systems:
        rows = []
        for q in questions:
            trace = answer(q["question"], model=args.model) if system == "agent" else one_shot(q["question"], args.model)
            rows.append(score(q, trace, judge, url_to_page))
            print(f"{system:8s} {q['id']} correct={rows[-1]['correct']} grounded={rows[-1]['grounded']} "
                  f"tools={rows[-1]['tool_calls']} {rows[-1]['seconds']}s")
        report["systems"][system] = {"summary": summarize(rows), "rows": rows}

    out = HERE / "results"
    out.mkdir(exist_ok=True)
    stem = "answers_" + args.model.replace(":", "_").replace("/", "_")
    (out / f"{stem}.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    lines = [f"# Answer eval: `{args.model}` (judge `{JUDGE_MODEL}`, embeddings `{EMBEDDINGS}`)", "",
             "| metric | " + " | ".join(report["systems"]) + " |", "|---" * (len(report["systems"]) + 1) + "|"]
    for key in next(iter(report["systems"].values()))["summary"]:
        if key == "by_category":
            continue
        lines.append(f"| {key} | " + " | ".join(str(s["summary"][key]) for s in report["systems"].values()) + " |")
    (out / f"{stem}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
