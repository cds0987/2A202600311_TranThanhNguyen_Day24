"""Module 3: Reranking — OpenAI LLM-based reranker (top-20 → top-k) + latency benchmark."""

import os, sys, time, json
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import RERANK_TOP_K, OPENAI_API_KEY


@dataclass
class RerankResult:
    text: str
    original_score: float
    rerank_score: float
    metadata: dict
    rank: int


def _score_documents_with_llm(query: str, documents: list[dict]) -> list[float]:
    """Ask OpenAI to score each (query, document) pair on a 0-10 relevance scale."""
    from openai import OpenAI
    client = OpenAI(api_key=OPENAI_API_KEY)

    # Build a single prompt to score all docs at once (saves API calls)
    docs_text = "\n\n".join(
        f"[Doc {i+1}]: {doc['text'][:400]}" for i, doc in enumerate(documents)
    )
    prompt = (
        f"Given the following query and documents, rate each document's relevance to the query "
        f"on a scale of 0-10. Return ONLY a JSON array of numbers, one per document.\n\n"
        f"Query: {query}\n\n"
        f"Documents:\n{docs_text}\n\n"
        f"Return format: [score1, score2, ...] (exactly {len(documents)} numbers)"
    )

    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are a relevance scoring assistant. Return only valid JSON arrays."},
                {"role": "user", "content": prompt},
            ],
            max_tokens=200,
            temperature=0,
        )
        content = resp.choices[0].message.content.strip()
        # Extract JSON array from response
        start = content.find("[")
        end = content.rfind("]") + 1
        scores = json.loads(content[start:end])
        if len(scores) == len(documents):
            return [float(s) for s in scores]
    except Exception:
        pass

    # Fallback: return original scores
    return [doc.get("score", 0.0) for doc in documents]


class CrossEncoderReranker:
    """LLM-based reranker using OpenAI gpt-4o-mini for relevance scoring."""

    def __init__(self, model_name: str = "gpt-4o-mini"):
        self.model_name = model_name

    def rerank(self, query: str, documents: list[dict], top_k: int = RERANK_TOP_K) -> list[RerankResult]:
        """Rerank documents: top-20 → top-k using LLM scoring."""
        if not documents:
            return []

        scores = _score_documents_with_llm(query, documents)

        scored = sorted(
            zip(scores, documents),
            key=lambda x: x[0],
            reverse=True,
        )

        return [
            RerankResult(
                text=doc["text"],
                original_score=float(doc.get("score", 0.0)),
                rerank_score=float(score),
                metadata=doc.get("metadata", {}),
                rank=i,
            )
            for i, (score, doc) in enumerate(scored[:top_k])
        ]


class FlashrankReranker:
    """Lightweight alternative — falls back to score-based sorting."""

    def rerank(self, query: str, documents: list[dict], top_k: int = RERANK_TOP_K) -> list[RerankResult]:
        sorted_docs = sorted(documents, key=lambda d: d.get("score", 0.0), reverse=True)
        return [
            RerankResult(
                text=doc["text"],
                original_score=float(doc.get("score", 0.0)),
                rerank_score=float(doc.get("score", 0.0)),
                metadata=doc.get("metadata", {}),
                rank=i,
            )
            for i, doc in enumerate(sorted_docs[:top_k])
        ]


def benchmark_reranker(reranker, query: str, documents: list[dict], n_runs: int = 5) -> dict:
    """Benchmark latency over n_runs."""
    times = []
    for _ in range(n_runs):
        start = time.perf_counter()
        reranker.rerank(query, documents)
        times.append((time.perf_counter() - start) * 1000)
    avg = sum(times) / len(times)
    return {"avg_ms": round(avg, 2), "min_ms": round(min(times), 2), "max_ms": round(max(times), 2)}


if __name__ == "__main__":
    query = "Nhân viên được nghỉ phép bao nhiêu ngày?"
    docs = [
        {"text": "Nhân viên được nghỉ 12 ngày/năm.", "score": 0.8, "metadata": {}},
        {"text": "Mật khẩu thay đổi mỗi 90 ngày.", "score": 0.7, "metadata": {}},
        {"text": "Thời gian thử việc là 60 ngày.", "score": 0.75, "metadata": {}},
    ]
    reranker = CrossEncoderReranker()
    for r in reranker.rerank(query, docs):
        print(f"[{r.rank}] {r.rerank_score:.2f} | {r.text}")
