"""FastAPI server: streams the agent's steps and answer to the browser as Server-Sent Events.

    python -m tutor.api        # then open http://127.0.0.1:8000
"""

from __future__ import annotations

import json
import uuid

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from tutor.settings import CHAT_MODEL, EMBEDDINGS, ROOT, SOURCES

app = FastAPI(title="AI Tutor (agentic RAG)")


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    thread_id: str = Field(default_factory=lambda: uuid.uuid4().hex, max_length=64)
    sources: list[str] = Field(default_factory=lambda: list(SOURCES))


@app.get("/api/config")
def config() -> dict:
    return {"model": CHAT_MODEL, "embeddings": EMBEDDINGS,
            "sources": [{"key": s.key, "label": s.label} for s in SOURCES.values()]}


@app.post("/api/chat")
async def chat(request: ChatRequest) -> StreamingResponse:
    from tutor.agent import stream_answer  # imported lazily so /api/config works without a key

    async def events():
        yield f"data: {json.dumps({'type': 'thread', 'thread_id': request.thread_id})}\n\n"
        try:
            async for event in stream_answer(request.message, request.thread_id, request.sources):
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        except Exception as err:  # surface model/provider errors in the UI instead of a dead stream
            yield f"data: {json.dumps({'type': 'error', 'message': str(err)[:500]})}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/")
def index() -> FileResponse:
    return FileResponse(ROOT / "web" / "index.html")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("tutor.api:app", host="127.0.0.1", port=8000)
