import json
import os
from typing import AsyncIterator

import httpx

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2")
EMBED_MODEL = os.environ.get("OLLAMA_EMBED_MODEL", "nomic-embed-text")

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


async def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    payload = {"model": EMBED_MODEL, "input": texts}
    async with httpx.AsyncClient(timeout=120) as client:
        resp = await client.post(f"{OLLAMA_HOST}/api/embed", json=payload)
        resp.raise_for_status()
        return resp.json().get("embeddings", [])


async def embed_text(text: str) -> list[float]:
    embeddings = await embed_texts([text])
    return embeddings[0] if embeddings else []


async def generate_questions(context: str, count: int = 8) -> list[str]:
    prompt = (
        f"Based on the following document content, write {count} distinct, specific "
        f"questions an employee might realistically ask about it. Return ONLY a JSON "
        f"array of strings — no markdown, no numbering, no extra text.\n\n"
        f"Document content:\n{context}"
    )
    payload = {
        "model": OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": "You output only valid JSON when asked to."},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
    }

    async with httpx.AsyncClient(timeout=60) as client:
        resp = await client.post(f"{OLLAMA_HOST}/api/chat", json=payload)
        resp.raise_for_status()
        content = resp.json().get("message", {}).get("content", "")

    return _parse_questions(content, count)


def _parse_questions(text: str, count: int) -> list[str]:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text.split("\n", 1)[-1]

    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            questions = [str(q).strip() for q in parsed if str(q).strip()]
            if questions:
                return questions[:count]
    except (json.JSONDecodeError, ValueError):
        pass

    questions = []
    for line in text.splitlines():
        line = line.strip().lstrip("-*0123456789. ").strip()
        if line.endswith("?"):
            questions.append(line)
    return questions[:count]
