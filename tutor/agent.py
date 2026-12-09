"""The tutor agent: a tool-calling chat model over the documentation tools.

This is agentic RAG. Instead of "retrieve once, then answer", the model decides
whether to search, what to search for, whether to search several angles in
parallel, and when to open a page to read the rest of an example.

    learner question
          │
          ▼
    ┌────────────┐  tool calls   ┌───────────────────────────────────────────┐
    │ chat model │ ────────────► │ search_docs · find_in_docs · read_page ·  │
    │            │ ◄──────────── │ list_pages        (read-only, size-capped) │
    └────────────┘  tool results └───────────────────────────────────────────┘
          │  loop until the model answers (tool-call limit per turn)
          ▼
    streamed answer + deduplicated citations

Built on LangChain's create_agent (a LangGraph graph). Conversation memory is a
LangGraph checkpointer keyed by thread_id. The model is any LangChain chat-model
id, so the same code runs on OpenAI, Anthropic or another provider.
"""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from functools import lru_cache

from langchain.agents import create_agent
from langchain.agents.middleware import ModelRequest, ToolCallLimitMiddleware, dynamic_prompt
from langchain.chat_models import init_chat_model
from langchain.tools import ToolRuntime, tool
from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from tutor import doctools
from tutor.prompts import build_prompt
from tutor.retrieve import get_retriever
from tutor.settings import CHAT_MODEL, MAX_TOOL_CALLS_PER_TURN, SOURCES


@dataclass(frozen=True)
class TutorContext:
    sources: tuple[str, ...] = tuple(SOURCES)


# ----------------------------------------------------------------------------
# Tools: (text for the model, citations for the UI)
# ----------------------------------------------------------------------------
@tool(response_format="content_and_artifact")
def search_docs(query: str, runtime: ToolRuntime[TutorContext]) -> tuple[str, list[dict]]:
    """Hybrid keyword + semantic search over the selected documentation.
    Returns the best passages with page_id, heading and URL. One focused query per call."""
    passages = get_retriever().search(query, list(runtime.context.sources))
    if not passages:
        return "No passages found. Try different words or find_in_docs.", []
    payload = [{k: p.as_dict()[k] for k in ("page_id", "title", "heading", "url", "text")} for p in passages]
    citations = [{"title": p.title, "url": p.url, "source": p.source} for p in passages]
    return json.dumps(payload, ensure_ascii=False, indent=1), citations


@tool(response_format="content_and_artifact")
def find_in_docs(text: str, source: str | None = None) -> tuple[str, list[dict]]:
    """Case-insensitive literal search for an exact name, parameter or error message.
    Optionally limit to one source: ultralytics, supervision or langgraph."""
    try:
        hits = doctools.find_in_docs(text, source)
    except doctools.DocToolError as err:
        return f"error: {err}", []
    pages = doctools.page_index()
    hit_ids = dict.fromkeys(line.split(":", 1)[0] for line in hits.splitlines() if line.split(":", 1)[0] in pages)
    urls = "\n".join(f"{pid} -> {pages[pid]['url']}" for pid in hit_ids)
    citations = [{"title": pages[pid]["title"], "url": pages[pid]["url"], "source": pages[pid]["source"]} for pid in hit_ids]
    return (hits + (f"\n\nPage URLs:\n{urls}" if urls else "")), citations


@tool(response_format="content_and_artifact")
def read_page(page_id: str, start_line: int = 1, end_line: int = 150) -> tuple[str, list[dict]]:
    """Read numbered lines of one documentation page (page_id as returned by the other tools)."""
    try:
        text = doctools.read_page(page_id, start_line, end_line)
    except doctools.DocToolError as err:
        return f"error: {err}", []
    page = doctools.page_index().get(page_id if page_id.endswith(".md") else page_id + ".md")
    return text, ([{"title": page["title"], "url": page["url"], "source": page["source"]}] if page else [])


@tool(response_format="content_and_artifact")
def list_pages(source: str, prefix: str = "") -> tuple[str, list[dict]]:
    """List the pages of one source (ultralytics, supervision or langgraph), optionally under a folder prefix."""
    try:
        return doctools.list_pages(source, prefix), []
    except doctools.DocToolError as err:
        return f"error: {err}", []


TOOLS = [search_docs, find_in_docs, read_page, list_pages]


@dynamic_prompt
def tutor_prompt(request: ModelRequest) -> str:
    return build_prompt(list(request.runtime.context.sources), MAX_TOOL_CALLS_PER_TURN)


@lru_cache(maxsize=4)
def get_agent(model: str = CHAT_MODEL):
    return create_agent(
        model=init_chat_model(model),
        tools=TOOLS,
        middleware=[tutor_prompt, ToolCallLimitMiddleware(run_limit=MAX_TOOL_CALLS_PER_TURN)],
        context_schema=TutorContext,
        checkpointer=InMemorySaver(),
    )


# ----------------------------------------------------------------------------
# Streaming (for the web UI and the CLI)
# ----------------------------------------------------------------------------
async def stream_answer(question: str, thread_id: str, sources: list[str] | None = None,
                        model: str = CHAT_MODEL) -> AsyncIterator[dict]:
    """Yield UI events: tool-call, tool-result, text, sources, done."""
    agent = get_agent(model)
    citations: dict[str, dict] = {}
    context = TutorContext(tuple(s for s in (sources or SOURCES) if s in SOURCES) or tuple(SOURCES))
    async for mode, data in agent.astream(
        {"messages": [{"role": "user", "content": question}]},
        config={"configurable": {"thread_id": thread_id}},
        context=context,
        stream_mode=["messages", "updates"],
    ):
        if mode == "messages":
            chunk, _meta = data
            if isinstance(chunk, (AIMessageChunk, AIMessage)) and chunk.text:
                yield {"type": "text", "delta": chunk.text}
            continue
        for update in data.values():
            for msg in (update or {}).get("messages", []) if isinstance(update, dict) else []:
                if isinstance(msg, AIMessage):
                    for call in msg.tool_calls:
                        yield {"type": "tool-call", "id": call["id"], "name": call["name"], "args": call["args"]}
                elif isinstance(msg, ToolMessage):
                    for c in msg.artifact or []:
                        citations.setdefault(c["url"], c)
                    yield {"type": "tool-result", "id": msg.tool_call_id, "name": msg.name,
                           "preview": str(msg.content)[:240]}
    yield {"type": "sources", "sources": list(citations.values())}
    yield {"type": "done"}


# ----------------------------------------------------------------------------
# One-shot answer with a trace (for the evals)
# ----------------------------------------------------------------------------
@dataclass
class AnswerTrace:
    answer: str
    tool_calls: list[dict] = field(default_factory=list)
    retrieved_urls: list[str] = field(default_factory=list)
    retrieved_text: list[str] = field(default_factory=list)
    seconds: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0


def answer(question: str, sources: list[str] | None = None, model: str = CHAT_MODEL,
           thread_id: str | None = None) -> AnswerTrace:
    agent = get_agent(model)
    started = time.time()
    result = agent.invoke(
        {"messages": [{"role": "user", "content": question}]},
        config={"configurable": {"thread_id": thread_id or f"eval-{time.time_ns()}"}},
        context=TutorContext(tuple(sources or SOURCES)),
    )
    trace = AnswerTrace(answer=result["messages"][-1].text, seconds=round(time.time() - started, 2))
    for msg in result["messages"]:
        if isinstance(msg, AIMessage):
            trace.tool_calls += [{"name": c["name"], "args": c["args"]} for c in msg.tool_calls]
            usage = msg.usage_metadata or {}
            trace.input_tokens += usage.get("input_tokens", 0)
            trace.output_tokens += usage.get("output_tokens", 0)
        elif isinstance(msg, ToolMessage):
            trace.retrieved_urls += [c["url"] for c in msg.artifact or []]
            trace.retrieved_text.append(str(msg.content))
    return trace
