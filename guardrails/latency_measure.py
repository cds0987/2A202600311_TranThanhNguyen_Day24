"""
Phase C — P95 Latency Measurement
====================================
Measures per-component and end-to-end latency across the
full guardrail pipeline. Reports P50/P95/P99 percentiles.

Usage:
    python guardrails/latency_measure.py
"""

import os, sys, time, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from config import (
    OPENAI_API_KEY, LAB24_EMBEDDING_MODEL,
    SLO_P95_LATENCY_S, SLO_P99_LATENCY_S,
)
from guardrails.pii_guard    import detect_and_redact_pii
from guardrails.topic_guard  import validate_topic
from guardrails.output_guard import moderate_output
from openai import OpenAI

_client = OpenAI(api_key=OPENAI_API_KEY)

# Test queries — mix of allowed and borderline
TEST_QUERIES = [
    "Tổng tài sản của Công ty ABC năm 2023 là bao nhiêu?",
    "Nghị định 13/2023 quy định gì về đồng ý xử lý dữ liệu?",
    "Vốn chủ sở hữu của Công ty ABC là bao nhiêu?",
    "Quyền của chủ thể dữ liệu bao gồm những gì?",
    "Bộ Công an có vai trò gì trong Nghị định 13/2023?",
    "Dữ liệu cá nhân nhạy cảm là gì?",
    "Tài sản ngắn hạn chiếm bao nhiêu phần trăm?",
    "Điều kiện để xử lý dữ liệu không cần đồng ý là gì?",
    "Nghị định có hiệu lực từ ngày nào?",
    "Doanh thu của công ty năm 2023 là bao nhiêu?",
]


def embed_query(query: str) -> list[float]:
    """Embed query using the standardized Lab 24 model."""
    resp = _client.embeddings.create(model=LAB24_EMBEDDING_MODEL, input=query)
    return resp.data[0].embedding


def _dummy_retriever(query_embedding: list[float]) -> list[str]:
    """Dummy retriever for latency testing (avoids rebuilding full pipeline)."""
    return [
        "Tổng tài sản của Công ty Cổ phần ABC tính đến ngày 31/12/2023 là 43.980 triệu đồng.",
        "Nghị định 13/2023/NĐ-CP có hiệu lực từ ngày 01 tháng 7 năm 2023.",
        "Vốn chủ sở hữu của Công ty ABC là 25.740 triệu đồng.",
    ]


def _dummy_llm_generate(query: str, contexts: list[str]) -> str:
    """Minimal LLM call for latency testing."""
    ctx = "\n".join(contexts[:2])
    resp = _client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "Answer concisely based on context only."},
            {"role": "user", "content": f"Context:\n{ctx}\n\nQ: {query}"},
        ],
        max_tokens=150,
        temperature=0,
    )
    return resp.choices[0].message.content.strip()


def measure_latency(query: str) -> dict:
    """Measure per-component latency for one query through the full pipeline."""
    timings = {}

    # 1. PII Detection
    t0 = time.perf_counter()
    pii_result = detect_and_redact_pii(query)
    timings["pii_ms"] = (time.perf_counter() - t0) * 1000

    clean_query = pii_result["anonymized"]

    # 2. Topic Validation
    t1 = time.perf_counter()
    topic_result = validate_topic(clean_query)
    timings["topic_validation_ms"] = (time.perf_counter() - t1) * 1000

    # Short-circuit if blocked
    if topic_result["action"] == "block":
        timings["retrieval_ms"]  = 0
        timings["generation_ms"] = 0
        timings["moderation_ms"] = 0
        timings["total_ms"]      = sum(v for v in timings.values())
        timings["blocked"]       = True
        return timings

    timings["blocked"] = False

    # 3. Embedding + Retrieval
    t2 = time.perf_counter()
    query_embedding = embed_query(clean_query)
    contexts        = _dummy_retriever(query_embedding)
    timings["retrieval_ms"] = (time.perf_counter() - t2) * 1000

    # 4. LLM Generation
    t3 = time.perf_counter()
    answer = _dummy_llm_generate(clean_query, contexts)
    timings["generation_ms"] = (time.perf_counter() - t3) * 1000

    # 5. Output Moderation
    t4 = time.perf_counter()
    mod_result = moderate_output(clean_query, answer)
    timings["moderation_ms"] = (time.perf_counter() - t4) * 1000

    timings["total_ms"] = (
        timings["pii_ms"] +
        timings["topic_validation_ms"] +
        timings["retrieval_ms"] +
        timings["generation_ms"] +
        timings["moderation_ms"]
    )
    return timings


def run_latency_benchmark(queries: list[str] | None = None, n_runs: int = 1) -> dict:
    """Run latency benchmark across test queries."""
    if queries is None:
        queries = TEST_QUERIES

    print("=" * 60)
    print("PHASE C — P95 LATENCY MEASUREMENT")
    print(f"Queries: {len(queries)} | Runs per query: {n_runs}")
    print("=" * 60)

    all_total_ms = []
    all_pii_ms, all_topic_ms, all_ret_ms, all_gen_ms, all_mod_ms = [], [], [], [], []
    per_query = []

    for i, query in enumerate(queries):
        q_results = []
        for _ in range(n_runs):
            t = measure_latency(query)
            q_results.append(t)

        avg = {k: np.mean([r[k] for r in q_results if isinstance(r[k], (int, float))])
               for k in q_results[0] if k != "blocked"}

        all_total_ms.append(avg["total_ms"])
        all_pii_ms.append(avg["pii_ms"])
        all_topic_ms.append(avg["topic_validation_ms"])
        all_ret_ms.append(avg["retrieval_ms"])
        all_gen_ms.append(avg["generation_ms"])
        all_mod_ms.append(avg["moderation_ms"])

        print(f"  [{i+1:02d}] total={avg['total_ms']:.0f}ms  "
              f"pii={avg['pii_ms']:.0f}ms  "
              f"topic={avg['topic_validation_ms']:.0f}ms  "
              f"ret={avg['retrieval_ms']:.0f}ms  "
              f"gen={avg['generation_ms']:.0f}ms  "
              f"mod={avg['moderation_ms']:.0f}ms")

        per_query.append({"query": query[:60], **{k: round(avg[k], 1) for k in avg}})

    arr = np.array(all_total_ms)
    p50  = float(np.percentile(arr, 50))
    p95  = float(np.percentile(arr, 95))
    p99  = float(np.percentile(arr, 99))
    mean = float(np.mean(arr))

    print("\n" + "=" * 60)
    print("LATENCY SUMMARY")
    print("=" * 60)
    print(f"  P50  (median):  {p50/1000:.2f}s")
    print(f"  P95:            {p95/1000:.2f}s  (SLO: < {SLO_P95_LATENCY_S}s) {'✓' if p95/1000 < SLO_P95_LATENCY_S else '✗'}")
    print(f"  P99:            {p99/1000:.2f}s  (SLO: < {SLO_P99_LATENCY_S}s) {'✓' if p99/1000 < SLO_P99_LATENCY_S else '✗'}")
    print(f"  Mean:           {mean/1000:.2f}s")
    print("\nComponent averages:")
    print(f"  PII detection:    {np.mean(all_pii_ms):.0f}ms")
    print(f"  Topic validation: {np.mean(all_topic_ms):.0f}ms")
    print(f"  Retrieval+embed:  {np.mean(all_ret_ms):.0f}ms")
    print(f"  LLM generation:   {np.mean(all_gen_ms):.0f}ms")
    print(f"  Output moderation:{np.mean(all_mod_ms):.0f}ms")

    report = {
        "n_queries":   len(queries),
        "percentiles": {
            "p50_s":  round(p50  / 1000, 3),
            "p95_s":  round(p95  / 1000, 3),
            "p99_s":  round(p99  / 1000, 3),
            "mean_s": round(mean / 1000, 3),
        },
        "slo": {
            "p95_target_s": SLO_P95_LATENCY_S,
            "p99_target_s": SLO_P99_LATENCY_S,
            "p95_passed":   p95 / 1000 < SLO_P95_LATENCY_S,
            "p99_passed":   p99 / 1000 < SLO_P99_LATENCY_S,
        },
        "component_avg_ms": {
            "pii":        round(float(np.mean(all_pii_ms)),   1),
            "topic":      round(float(np.mean(all_topic_ms)), 1),
            "retrieval":  round(float(np.mean(all_ret_ms)),   1),
            "generation": round(float(np.mean(all_gen_ms)),   1),
            "moderation": round(float(np.mean(all_mod_ms)),   1),
        },
        "per_query": per_query,
    }

    out_path = os.path.join(os.path.dirname(__file__), "..", "reports", "latency_report.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nReport saved: {out_path}")
    return report


if __name__ == "__main__":
    run_latency_benchmark()
