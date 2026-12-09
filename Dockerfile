FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY tutor/ tutor/
COPY web/ web/
COPY evals/ evals/
COPY ask.py Makefile ./
# Build the corpus at image build time (docs are public); the index needs a key, so it is built at start.
RUN python -m tutor.ingest.fetch && python -m tutor.ingest.clean && python -m tutor.ingest.chunk
ENV TUTOR_EMBEDDINGS=openai:text-embedding-3-small
EXPOSE 8000
CMD ["sh", "-c", "test -f data/index/*/vectors.npy || python -m tutor.index.build; uvicorn tutor.api:app --host 0.0.0.0 --port 8000"]
