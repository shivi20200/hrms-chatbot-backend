import math
import re
from collections import Counter

from . import database

_WORD_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def _tfidf_vector(tokens: list[str], idf: dict[str, float]) -> dict[str, float]:
    counts = Counter(tokens)
    total = sum(counts.values()) or 1
    return {term: (count / total) * idf.get(term, 0.0) for term, count in counts.items()}


def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
    shared = set(a) & set(b)
    if not shared:
        return 0.0
    dot = sum(a[t] * b[t] for t in shared)
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def search(question: str, top_k: int = 5) -> list[dict]:
    rows = database.all_chunks_with_source()
    if not rows:
        return []

    doc_tokens = [_tokenize(r["text"]) for r in rows]
    query_tokens = _tokenize(question)

    doc_count = len(doc_tokens)
    df = Counter()
    for tokens in doc_tokens:
        df.update(set(tokens))
    idf = {term: math.log((1 + doc_count) / (1 + freq)) + 1 for term, freq in df.items()}

    query_vector = _tfidf_vector(query_tokens, idf)
    if not query_vector:
        return []

    scored = []
    for row, tokens in zip(rows, doc_tokens):
        doc_vector = _tfidf_vector(tokens, idf)
        score = _cosine(query_vector, doc_vector)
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
