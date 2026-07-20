import math

from . import database, llm


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


async def search(question: str, top_k: int = 5) -> list[dict]:
    rows = database.all_chunks_with_source()
    if not rows:
        return []

    query_embedding = await llm.embed_text(question)
    if not query_embedding:
        return []

    scored = []
    for row in rows:
        score = _cosine(query_embedding, row["embedding"])
        if score > 0:
            scored.append((row, score))

    scored.sort(key=lambda pair: pair[1], reverse=True)
    results = []
    for row, score in scored[:top_k]:
        results.append(
            {
                "source_name": row["source_name"],
                "page_number": row["page_number"],
                "similarity": round(float(score), 4),
                "excerpt": row["text"][:240],
            }
        )
    return results
