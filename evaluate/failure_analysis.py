"""
Phase A — Failure Analysis
============================
Reads ragas_results.csv, identifies bottom-10 worst samples,
clusters failures by query type, and produces a root-cause report.

Usage:
    python evaluate/failure_analysis.py
"""

import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import pandas as pd


RESULTS_CSV = os.path.join(os.path.dirname(__file__), "..", "ragas_results.csv")
REPORT_PATH = os.path.join(os.path.dirname(__file__), "..", "reports", "failure_analysis_report.json")


def analyse(csv_path: str = RESULTS_CSV) -> dict:
    if not os.path.exists(csv_path):
        print(f"[WARN] {csv_path} not found — run run_ragas.py first.")
        return {}

    df = pd.read_csv(csv_path)

    metric_cols = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
    available = [c for c in metric_cols if c in df.columns]

    if not available:
        print("[ERROR] No RAGAS metric columns found in CSV.")
        return {}

    df["avg_score"] = df[available].mean(axis=1)

    # Bottom-10 by faithfulness (primary trust metric)
    sort_col = "faithfulness" if "faithfulness" in df.columns else "avg_score"
    bottom10 = df.nsmallest(10, sort_col)

    print("=" * 60)
    print("BOTTOM-10 FAILURE SAMPLES (by faithfulness)")
    print("=" * 60)
    for _, row in bottom10.iterrows():
        q = str(row.get("user_input", row.get("question", "N/A")))[:70]
        print(f"  [{row.get('id','?')}] {q}")
        for m in available:
            print(f"       {m}: {row[m]:.3f}")
        print()

    # Cluster by query type
    cluster_col = "query_type" if "query_type" in df.columns else None
    failure_clusters = {}
    if cluster_col:
        low_faith = df[df["faithfulness"] < 0.5] if "faithfulness" in df.columns else df
        failure_clusters = low_faith.groupby(cluster_col).size().to_dict()
        print("FAILURE CLUSTERS BY QUERY TYPE (faithfulness < 0.5)")
        print("-" * 40)
        for qt, count in failure_clusters.items():
            print(f"  {qt}: {count} failures")

    # Root-cause analysis
    root_causes = []
    for _, row in bottom10.iterrows():
        scores = {m: float(row.get(m, 0.0)) for m in available}
        worst = min(scores, key=lambda k: scores[k])
        diagnosis = {
            "faithfulness":      ("LLM Hallucination",        "Tighten system prompt, add source-citation requirement, lower temperature"),
            "context_recall":    ("Retrieval Failure",         "Improve chunking strategy, add BM25 keyword search, increase top-k"),
            "context_precision": ("Embedding/Ranking Mismatch","Add cross-encoder reranking, metadata filtering, query rewriting"),
            "answer_relevancy":  ("Prompt Grounding Issue",    "Refine prompt template, add query classification, chain-of-thought"),
        }.get(worst, ("Unknown", "Manual inspection needed"))

        root_causes.append({
            "id": str(row.get("id", "?")),
            "question": str(row.get("user_input", row.get("question", "N/A")))[:120],
            "query_type": str(row.get("query_type", "unknown")),
            "avg_score": round(float(row["avg_score"]), 4),
            "worst_metric": worst,
            "worst_score": round(scores[worst], 4),
            "root_cause": diagnosis[0],
            "suggested_fix": diagnosis[1],
        })

    # Aggregate stats
    agg_stats = {m: round(float(df[m].mean()), 4) for m in available}

    report = {
        "summary": {
            "total_questions": len(df),
            "aggregate_scores": agg_stats,
            "below_threshold": {
                "faithfulness_lt_0.8": int((df.get("faithfulness", pd.Series()) < 0.8).sum()),
                "faithfulness_lt_0.5": int((df.get("faithfulness", pd.Series()) < 0.5).sum()),
                "relevancy_lt_0.75":   int((df.get("answer_relevancy", pd.Series()) < 0.75).sum()),
            }
        },
        "failure_clusters_by_query_type": failure_clusters,
        "bottom10_root_causes": root_causes,
    }

    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\nReport saved: {REPORT_PATH}")

    return report


if __name__ == "__main__":
    analyse()
