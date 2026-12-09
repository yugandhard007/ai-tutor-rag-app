# AI Tutor: agentic RAG for computer vision and agent engineering

A tutor chatbot that answers developer questions about **Ultralytics YOLO**, **Roboflow Supervision**
and **LangGraph** from their official documentation, with a link for every claim. An agent decides
when to search, what to search for, and when to open a page and read further, instead of the usual
retrieve-once-and-hope pipeline.

The project's focus is **measurement**: a labelled set of 60 questions, a retrieval benchmark
(BM25 vs dense vs hybrid), and an end-to-end benchmark that compares the agent with a one-shot RAG
baseline on correctness, groundedness, link validity, latency and cost.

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

## What it does

- **Corpus:** 350 pages (≈1.2M tokens) from three docs sites, fetched at pinned commits. Site-specific
  markup (MkDocs admonitions and tabs, Mintlify MDX components, embedded media) is cleaned to plain
  markdown. Supervision's API-reference stubs (`:::supervision.Detections`) are expanded from the
  library's source code with `ast`, so class and method docs are searchable too.
- **Chunking:** split on headings, never inside a code block; ≈5k chunks with a heading path and a
  deep link (`.../modes/track/#persisting-tracks-loop`).
- **Retrieval:** BM25 + embeddings fused with Reciprocal Rank Fusion, filtered to the sources the
  learner picks, capped at two chunks per page and a 3.5k-token budget.
- **Agent:** LangChain `create_agent` (LangGraph) with four read-only tools: `search_docs`,
  `find_in_docs`, `read_page`, `list_pages`. Conversation memory per thread. Works with any
  LangChain chat model (OpenAI, Anthropic, ...).
- **App:** FastAPI streaming Server-Sent Events, a single-page UI that shows each tool step live,
  and a terminal client (`ask.py`).
- **Safety:** the doc tools are pure Python: no shell, no model-written regex, a path jail around
  `data/pages/`, and output caps. Tests cover path traversal and pathological patterns.

See [docs/architecture.md](docs/architecture.md) for the request flow and the design decisions.

## Results

### Retrieval (57 questions with labelled gold pages)

Page-level hit rate in the top 6 passages the agent receives. `local:lsa` is an offline TF-IDF+SVD
baseline used in CI; the neural-embedding row is produced with `make eval-retrieval`.

| embeddings | mode | hit@1 | hit@3 | hit@6 | MRR |
|---|---|---|---|---|---|
| local:lsa | BM25 only | 0.58 | 0.86 | 0.91 | 0.72 |
| local:lsa | dense only | 0.49 | 0.58 | 0.74 | 0.56 |
| local:lsa | hybrid (RRF) | 0.53 | 0.82 | 0.91 | 0.69 |
| openai:text-embedding-3-small | hybrid (RRF) | _pending run_ | | | |

By question type (hit@6, hybrid, `local:lsa`): exact API names 1.00, paraphrased questions 0.90,
how-to tasks 0.85, multi-source questions 0.50 (share of parts found). One search rarely covers a
question that spans two libraries, which is the case the agent's multi-query loop is built for.

### End to end (agent vs one-shot RAG)

_Pending: `make eval-answers` with an API key. Reports correctness and groundedness (LLM judge),
refusals on out-of-scope questions, link validity, latency, tool calls and tokens._

## Run it

Requires Python 3.11+ and git.

```bash
python -m venv .venv && source .venv/bin/activate
make install
cp .env.example .env              # add OPENAI_API_KEY (or set TUTOR_CHAT_MODEL=anthropic:...)

make data                         # fetch, clean and chunk the docs (~1 minute)
make index                        # embed ~5k chunks (a few cents with text-embedding-3-small)
make serve                        # http://127.0.0.1:8000

python ask.py "How do I keep the same track IDs across video frames?"
```

No key? `make index eval-retrieval EMB=local:lsa` runs the whole retrieval stack offline.

Evaluate:

```bash
make eval-retrieval               # BM25 vs dense vs hybrid  -> evals/results/
make eval-answers                 # agent vs one-shot RAG    -> evals/results/
make test                         # unit tests (chunking, cleaning, tool safety, scoring)
```

## Repository layout

```
tutor/
  settings.py          sources (pinned commits), paths, retrieval knobs, model ids
  ingest/fetch.py      1. sparse, shallow fetch of each docs folder
  ingest/clean.py      2. MkDocs / MDX cleanup, API stubs expanded from source docstrings
  ingest/chunk.py      3. heading-aware, code-safe chunking
  index/embeddings.py  OpenAI or offline LSA embeddings
  index/build.py       4. vector index (NumPy)
  retrieve.py          BM25 + dense + RRF, page cap, token budget
  doctools.py          read-only page tools with path jail and caps
  prompts.py           tutor system prompt
  agent.py             LangGraph agent, streaming events, traced answers for evals
  api.py               FastAPI + SSE
web/index.html         chat UI (no build step)
evals/                 questions.jsonl, retrieval_eval.py, answer_eval.py, results/
tests/                 pytest suite
```

## Limitations and next steps

- The eval set is small (60 questions) and hand-labelled; a page can answer a question without being
  listed as gold. Growing it with real learner questions is the next step.
- A cross-encoder re-ranker and query rewriting for multi-library questions are the obvious
  retrieval upgrades; the harness is in place to measure them.
- Memory is in-process; production would use a Postgres checkpointer.

## Acknowledgements

Documentation content belongs to its owners (Ultralytics: AGPL-3.0, Roboflow Supervision: MIT,
LangChain docs: MIT); it is downloaded at build time and not redistributed here. The agentic-RAG
design (hybrid search plus a browsable knowledge base) is inspired by Towards AI's open-source
[ai-tutor-app](https://github.com/towardsai/ai-tutor-app).

## License

MIT
