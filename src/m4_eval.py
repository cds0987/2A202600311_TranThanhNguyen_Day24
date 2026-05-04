"""Module 4: RAGAS Evaluation — 4 metrics + failure analysis."""

import os, sys, json
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import TEST_SET_PATH, OPENAI_API_KEY


@dataclass
class EvalResult:
    question: str
    answer: str
    contexts: list[str]
    ground_truth: str
    faithfulness: float
    answer_relevancy: float
    context_precision: float
    context_recall: float


def load_test_set(path: str = TEST_SET_PATH) -> list[dict]:
    """Load test set from JSON."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def evaluate_ragas(questions: list[str], answers: list[str],
                   contexts: list[list[str]], ground_truths: list[str]) -> dict:
    """Run RAGAS evaluation using ragas 0.4.x API."""
    os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY

    try:
        from ragas import evaluate, EvaluationDataset, SingleTurnSample
        from ragas.metrics import Faithfulness, AnswerRelevancy, ContextPrecision, ContextRecall
        from ragas.llms import LangchainLLMWrapper
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings

        llm = LangchainLLMWrapper(ChatOpenAI(model="gpt-4o-mini", max_tokens=2048, temperature=0))
        embeddings = LangchainEmbeddingsWrapper(OpenAIEmbeddings(model="text-embedding-3-small"))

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

        # Extract aggregate scores
        agg = {}
        per_question = []

        df = result.to_pandas()
        metric_cols = {
            "faithfulness": "faithfulness",
            "answer_relevancy": "answer_relevancy",
            "context_precision": "context_precision",
            "context_recall": "context_recall",
        }

        for col_key, col_name in metric_cols.items():
            if col_name in df.columns:
                agg[col_key] = float(df[col_name].mean())
            else:
                agg[col_key] = 0.0

        for _, row in df.iterrows():
            per_question.append(EvalResult(
                question=row.get("user_input", ""),
                answer=row.get("response", ""),
                contexts=row.get("retrieved_contexts", []),
                ground_truth=row.get("reference", ""),
                faithfulness=float(row.get("faithfulness", 0.0) or 0.0),
                answer_relevancy=float(row.get("answer_relevancy", 0.0) or 0.0),
                context_precision=float(row.get("context_precision", 0.0) or 0.0),
                context_recall=float(row.get("context_recall", 0.0) or 0.0),
            ))

        agg["per_question"] = per_question
        return agg

    except Exception as e:
        print(f"  [RAGAS error] {e}")
        # Graceful fallback — return zeros
        return {"faithfulness": 0.0, "answer_relevancy": 0.0,
                "context_precision": 0.0, "context_recall": 0.0, "per_question": []}


def failure_analysis(eval_results: list[EvalResult], bottom_n: int = 10) -> list[dict]:
    """Analyze bottom-N worst questions using Diagnostic Tree."""
    if not eval_results:
        return []

    def avg_score(r: EvalResult) -> float:
        return (r.faithfulness + r.answer_relevancy + r.context_precision + r.context_recall) / 4

    sorted_results = sorted(eval_results, key=avg_score)
    bottom = sorted_results[:bottom_n]

    diagnosis_map = {
        "faithfulness": ("LLM hallucinating", "Tighten prompt, lower temperature, add source citation"),
        "context_recall": ("Missing relevant chunks", "Improve chunking strategy or add BM25 keyword search"),
        "context_precision": ("Too many irrelevant chunks", "Add cross-encoder reranking or metadata filtering"),
        "answer_relevancy": ("Answer doesn't match question", "Improve prompt template, add query rewriting"),
    }

    failures = []
    for r in bottom:
        scores = {
            "faithfulness": r.faithfulness,
            "context_recall": r.context_recall,
            "context_precision": r.context_precision,
            "answer_relevancy": r.answer_relevancy,
        }
        worst_metric = min(scores, key=lambda k: scores[k])
        diagnosis, fix = diagnosis_map[worst_metric]
        failures.append({
            "question": r.question,
            "avg_score": round(avg_score(r), 4),
            "worst_metric": worst_metric,
            "score": round(scores[worst_metric], 4),
            "diagnosis": diagnosis,
            "suggested_fix": fix,
        })

    return failures


def save_report(results: dict, failures: list[dict], path: str = "ragas_report.json"):
    """Save evaluation report to JSON."""
    report = {
        "aggregate": {k: v for k, v in results.items() if k != "per_question"},
        "num_questions": len(results.get("per_question", [])),
        "failures": failures,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"Report saved to {path}")


if __name__ == "__main__":
    test_set = load_test_set()
    print(f"Loaded {len(test_set)} test questions")
    print("Run pipeline.py first to generate answers, then call evaluate_ragas().")
