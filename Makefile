PY ?= python
EMB ?= $(or $(TUTOR_EMBEDDINGS),openai:text-embedding-3-small)

.PHONY: install data index eval-retrieval eval-answers serve test lint

install:            ## install dependencies
	$(PY) -m pip install -r requirements-dev.txt

data:               ## fetch the docs at pinned commits, clean them, chunk them
	$(PY) -m tutor.ingest.fetch
	$(PY) -m tutor.ingest.clean
	$(PY) -m tutor.ingest.chunk

index:              ## embed the chunks (EMB=local:lsa works offline)
	$(PY) -m tutor.index.build --embeddings $(EMB)

eval-retrieval:     ## BM25 vs dense vs hybrid on the labelled questions
	$(PY) -m evals.retrieval_eval --embeddings $(EMB)

eval-answers:       ## agent vs one-shot RAG, LLM-judged (needs an API key)
	$(PY) -m evals.answer_eval

serve:              ## web app on http://127.0.0.1:8000
	$(PY) -m tutor.api

test:
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check .
