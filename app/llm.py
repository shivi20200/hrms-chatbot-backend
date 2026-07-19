import json
import os
from typing import AsyncIterator

import httpx

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2")

SYSTEM_PROMPT = (
    "You are TapplentChat, a helpful HR assistant. Answer the user's question "
    "clearly and concisely. If context from company policy documents is provided, "
    "base your answer on it and stay consistent with it. If no context is provided, "
    "answer from general knowledge and say you don't have a specific policy document "
    "indexed for that yet."
)


async def stream_answer(question: str, context: str) -> AsyncIterator[str]:
    user_content = question
    if context:
        user_content = f"Context from company documents:\n{context}\n\nQuestion: {question}"

    payload = {
        "model": OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        "stream": True,
    }

    async with httpx.AsyncClient(timeout=None) as client:
        async with client.stream("POST", f"{OLLAMA_HOST}/api/chat", json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.strip():
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                token = event.get("message", {}).get("content", "")
                if token:
                    yield token
                if event.get("done"):
                    break
