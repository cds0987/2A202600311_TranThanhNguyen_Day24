"""
Phase A — RAGAS Evaluation Runner
===================================
Runs the full evaluation dataset through the RAG pipeline,
computes 4 RAGAS metrics, saves ragas_results.csv.

Usage:
    python evaluate/run_ragas.py
"""

import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from openai import OpenAI
from config import OPENAI_API_KEY, LAB24_EMBEDDING_MODEL, EVAL_DATASET_PATH

# ── Standardized embedding function (Lab 24 requirement) ──────────────────────
_client = OpenAI(api_key=OPENAI_API_KEY)
EMBEDDING_MODEL = LAB24_EMBEDDING_MODEL   # text-embedding-3-small


def embed_text(text: str) -> list[float]:
    """Single-text embedding using the standardized Lab 24 model."""
    response = _client.embeddings.create(model=EMBEDDING_MODEL, input=text)
    return response.data[0].embedding


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Batch embedding using the standardized Lab 24 model."""
    all_embeddings = []
    batch_size = 50
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        resp = _client.embeddings.create(model=EMBEDDING_MODEL, input=batch)
        all_embeddings.extend([d.embedding for d in resp.data])
    return all_embeddings


# ── Load eval dataset ──────────────────────────────────────────────────────────

def load_eval_dataset(path: str = EVAL_DATASET_PATH) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ── Build pipeline (reuse Day 18) ─────────────────────────────────────────────

def build_pipeline():
    from src.pipeline import build_pipeline as _build
    return _build()


def run_query_pipeline(question: str, search, reranker) -> tuple[str, list[str]]:
    from src.pipeline import run_query
    return run_query(question, search, reranker)


# ── RAGAS evaluation ───────────────────────────────────────────────────────────

def run_ragas_evaluation(questions, answers, contexts, ground_truths) -> dict:
    """
    Run RAGAS with the standardized text-embedding-3-small embedding model.
    All 4 metrics: faithfulness, answer_relevancy, context_precision, context_recall.
    """
    os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY
    try:
        from ragas import evaluate, EvaluationDataset, SingleTurnSample
        from ragas.metrics import Faithfulness, AnswerRelevancy, ContextPrecision, ContextRecall
        from ragas.llms import LangchainLLMWrapper
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings

        llm = LangchainLLMWrapper(ChatOpenAI(model="gpt-4o-mini", max_tokens=2048, temperature=0))
        # Lab 24: use text-embedding-3-small for RAGAS embedding evaluation
        embeddings = LangchainEmbeddingsWrapper(
            OpenAIEmbeddings(model=LAB24_EMBEDDING_MODEL)
        )

        samples = [
            SingleTurnSample(
                user_input=q,
                response=a,
                retrieved_contexts=c,
                reference=gt,
            )
            for q, a, c, gt in zip(questions, answers, contexts, ground_truths)
        ]
        dataset = EvaluationDataset(samples=samples)

        metrics = [
            Faithfulness(llm=llm),
            AnswerRelevancy(llm=llm, embeddings=embeddings),
            ContextPrecision(llm=llm),
            ContextRecall(llm=llm),
        ]
        result = evaluate(dataset, metrics=metrics)
        return result
    except Exception as e:
        print(f"  [RAGAS error] {e}")
        return None


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    import pandas as pd
    from config import SLO_FAITHFULNESS, SLO_RELEVANCY, SLO_CTX_PRECISION, SLO_CTX_RECALL

    print("=" * 60)
    print("PHASE A — RAGAS EVALUATION")
    print(f"Embedding model: {EMBEDDING_MODEL}")
    print("=" * 60)

    # Load dataset
    dataset = load_eval_dataset()
    print(f"\nLoaded {len(dataset)} questions from eval_dataset.json")

    # Build pipeline
    print("\n[1/3] Building RAG pipeline...")
    search, reranker = build_pipeline()

    # Run queries
    print(f"\n[2/3] Running {len(dataset)} queries...")
    questions, answers, all_contexts, ground_truths, q_types, q_ids = [], [], [], [], [], []

    for i, item in enumerate(dataset):
        q = item["question"]
        try:
            answer, contexts = run_query_pipeline(q, search, reranker)
        except Exception as ex:
            answer = f"[Pipeline error: {ex}]"
            contexts = []
        questions.append(q)
        answers.append(answer)
        all_contexts.append(contexts)
        ground_truths.append(item["ground_truth"])
        q_types.append(item.get("type", "unknown"))
        q_ids.append(item.get("id", f"q{i+1:03d}"))
        print(f"  [{i+1}/{len(dataset)}] {q[:55]}...")

    # Run RAGAS
    print("\n[3/3] Running RAGAS metrics...")
    result = run_ragas_evaluation(questions, answers, all_contexts, ground_truths)

    if result is not None:
        df = result.to_pandas()
        # Inject extra columns
        df.insert(0, "id", q_ids)
        df.insert(1, "query_type", q_types)
        out_path = os.path.join(os.path.dirname(__file__), "..", "ragas_results.csv")
        df.to_csv(out_path, index=False, encoding="utf-8-sig")
        print(f"\nSaved: {os.path.abspath(out_path)}")

        # Print summary
        print("\n" + "=" * 60)
        print("RAGAS METRIC SUMMARY")
        print("=" * 60)
        targets = {
            "faithfulness": SLO_FAITHFULNESS,
            "answer_relevancy": SLO_RELEVANCY,
            "context_precision": SLO_CTX_PRECISION,
            "context_recall": SLO_CTX_RECALL,
        }
        for metric, threshold in targets.items():
            if metric in df.columns:
                score = df[metric].mean()
                status = "✓" if score >= threshold else "✗"
                print(f"  {status} {metric:<22} {score:.4f}  (target ≥ {threshold})")
    else:
        print("  RAGAS evaluation failed — check logs.")


if __name__ == "__main__":
    main()
