# AI Tutor: agentic RAG for computer vision and agent engineering

A tutor chatbot that answers developer questions about **Ultralytics YOLO**, **Roboflow Supervision**
and **LangGraph** from their official documentation, with a link for every claim. An agent decides
when to search, what to search for, and when to open a page and read further, instead of the usual
retrieve-once-and-hope pipeline.

**Demo** (live run: the agent searches the docs, reads pages and answers with links, then handles a follow-up; recorded with Claude): [full video with captions](assets/demo.mp4)

![Demo](assets/demo.gif)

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

Page-level hit rate in the top 6 passages the agent receives. The "dense" ranker here is `local:lsa`,
an offline TF-IDF + SVD embedding that needs no API key (also used in CI). Neural embeddings
(`EMB=openai:text-embedding-3-small`) are supported but have not been benchmarked yet.

| embeddings | mode | hit@1 | hit@3 | hit@6 | MRR |
|---|---|---|---|---|---|
| local:lsa | BM25 only | 0.58 | 0.86 | 0.91 | 0.72 |
| local:lsa | dense only | 0.49 | 0.58 | 0.74 | 0.56 |
| local:lsa | hybrid (RRF) | 0.53 | 0.82 | 0.91 | 0.69 |

By question type (hit@6, hybrid, `local:lsa`): exact API names 1.00, paraphrased questions 0.90,
how-to tasks 0.85, multi-source questions 0.50 (share of parts found). One search rarely covers a
question that spans two libraries, which is the case the agent's multi-query loop is built for.

### End to end: agent vs one-shot RAG (60 questions)

Both systems use the same model, `anthropic:claude-haiku-5-5`, and the same hybrid retriever
(BM25 + `local:lsa`). The one-shot baseline retrieves once and answers; the agent chooses its own
searches and page reads. Scored by an LLM judge (the same Haiku model) against expected facts, plus
automatic checks. Raw results: [`evals/results/`](evals/results/).

| metric | agent | one-shot |
|---|---|---|
| correct, in-scope questions (n=57) | **0.91** | 0.78 |
| declines out-of-scope questions (n=3) | **3/3** | 2.5/3 |
| a gold page was retrieved | **1.00** | 0.91 |
| every link in the answer came from a tool | 0.90 | 1.00 |
| grounded (judge) | 0.35 ⚠️ | 0.93 |
| median latency | 7.5 s | 3.9 s |
| tool calls per question | 2.7 | 0 |
| tokens per question | 16.5k | 3.4k |

Correctness by question type (agent / one-shot): how-to 0.92 / 0.65, paraphrased 0.88 / 0.75,
exact API names 0.98 / 0.90, multi-library 0.75 / 0.75.

What this says:

- **The agent answers more questions correctly (+13 points), mostly on how-to and paraphrased
  questions**, where a second search or a full-page read finds what one retrieval missed. It costs
  about 2× the latency and 5× the tokens.
- **Its grounding score is not trustworthy in this run.** The first harness cut the judge's view of
  the retrieved text at 12k characters, while the agent reads about three tools' worth of docs, so
  claims from its later reads could not be checked. 39 of 60 agent answers were marked ungrounded;
  29 of those were also marked fully correct, and 11 of the judge's reasons point at the truncated
  context. The harness now gives the judge up to 80k characters, so the next run measures this
  properly. Until then, treat 0.35 as a floor, not a finding.
- **10% of agent answers contained a link it built itself** (a guessed `#anchor`, or a page found by
  literal search that returned no URL). Fixed since: `find_in_docs` now returns page URLs, and the
  prompt forbids constructing links.
- Multi-library questions are the weakest category for both systems. Query decomposition and a
  re-ranker are the next things to try.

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
  listed as gold. The judge is the same model as the tutor; a stronger, different judge would be fairer. Growing it with real learner questions is the next step.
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
