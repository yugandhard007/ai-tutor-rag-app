"""Ask the tutor from the terminal and watch every agent step.

    python ask.py "How do I keep the same track IDs across video frames?"
    python ask.py --sources langgraph "What is the difference between a checkpointer and a store?"
"""

import argparse
import asyncio
import json
import uuid

from tutor.agent import stream_answer
from tutor.settings import SOURCES


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--sources", nargs="*", default=list(SOURCES), choices=list(SOURCES))
    args = parser.parse_args()

    async for event in stream_answer(args.question, uuid.uuid4().hex, args.sources):
        if event["type"] == "tool-call":
            print(f"\n→ {event['name']}({json.dumps(event['args'], ensure_ascii=False)})")
        elif event["type"] == "text":
            print(event["delta"], end="", flush=True)
        elif event["type"] == "sources":
            print("\n\nSources:")
            for s in event["sources"]:
                print(f"  - {s['title']}: {s['url']}")


if __name__ == "__main__":
    asyncio.run(main())
