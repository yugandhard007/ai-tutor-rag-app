# Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline pipeline (make data index)"]
        A[GitHub docs repos<br/>pinned commits] -->|sparse fetch| B[Clean<br/>MkDocs / MDX → markdown<br/>API stubs → docstrings]
        B --> C[(data/pages<br/>350 pages)]
        C -->|heading-aware,<br/>code-safe chunking| D[(chunks.jsonl<br/>~5k chunks)]
        D --> E[BM25 index]
        D -->|embeddings| F[(vectors.npy)]
    end

    subgraph Online["Online (FastAPI + agent)"]
        U[Browser UI] -->|POST /api/chat| G[FastAPI<br/>SSE stream]
        G --> H{{Tutor agent<br/>LangGraph · tool calling}}
        H -->|search_docs| R[Hybrid retriever<br/>BM25 + dense → RRF<br/>page cap · token budget]
        H -->|find_in_docs / read_page / list_pages| P[Read-only doc tools<br/>path jail · literal match · size caps]
        R --> E & F
        P --> C
        H -->|thread_id| M[(Checkpointer<br/>conversation memory)]
        H -->|tokens, tool steps, citations| G --> U
    end
```

## Request flow

1. The learner asks a question and picks which docs to use.
2. The agent (any LangChain chat model) decides its next step:
   - `search_docs(query)`: hybrid search. BM25 catches exact identifiers (`persist=True`,
     `InMemorySaver`); embeddings catch paraphrases ("keep IDs stable"). Reciprocal Rank Fusion
     merges the two lists without tuning weights. At most two chunks per page and a token budget
     keep the context varied and bounded.
   - `find_in_docs(text)`: literal search across pages for exact names and error strings.
   - `read_page(page_id, start, end)`: read the rest of a page when a chunk cuts an example short.
3. It loops until it can answer (limit: 8 tool calls per turn), then streams the answer with links.
4. The UI shows each tool step live, then the deduplicated sources.

## Design decisions

| Decision | Why | Trade-off |
|---|---|---|
| Hybrid BM25 + dense with RRF | Docs questions mix exact API names and paraphrases; each ranker covers the other's blind spot | Two indexes to keep in sync (checked at load time) |
| Agentic loop instead of retrieve-once | Multi-part questions need several searches; cut-off code needs a follow-up read | More latency and tokens per answer (measured in `evals/answer_eval.py`) |
| Doc tools in Python, not a shell | No subprocess, no model-written regex, path jail, output caps: the agent cannot escape `data/pages/` | Less flexible than `rg`, but enough for docs |
| NumPy matrix instead of a vector DB | ~5k vectors fit in memory; search is one matrix product (<15 ms) | Would need a real vector store past ~1M chunks |
| Pinned doc commits | Eval numbers stay reproducible as upstream docs change | Corpus must be re-pinned to update |
| Provider-agnostic model ids | Same code on OpenAI, Anthropic or others; cheap models for evals | Tool-calling quality varies by model |
| Offline `local:lsa` embeddings | CI can run the full ingestion + retrieval eval with no API key | Much weaker than neural embeddings; used as a baseline only |
