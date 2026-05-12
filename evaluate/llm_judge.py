"""
Phase B — LLM-as-a-Judge Validation
======================================
Implements:
  B.1  Pairwise evaluation with position-swap bias mitigation
  B.2  Absolute scoring (faithfulness, completeness, relevance 1-5)
  B.3  Bias detection (position, verbosity, retrieval, document)
  B.4  Human alignment measurement (Cohen's kappa)

Usage:
    python evaluate/llm_judge.py
"""

import os, sys, json, re, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from openai import OpenAI
from config import OPENAI_API_KEY

_client = OpenAI(api_key=OPENAI_API_KEY)


# ═══════════════════════════════════════════════════════════════════════════════
# B.1  PAIRWISE EVALUATION
# ═══════════════════════════════════════════════════════════════════════════════

PAIRWISE_PROMPT = """Cho câu hỏi: {question}

Response A: {response_a}

Response B: {response_b}

Đánh giá dựa trên:
- độ chính xác
- tính đầy đủ
- mức độ grounded theo context

Trả lời CHÍNH XÁC một trong ba lựa chọn sau và giải thích ngắn gọn lý do:
"A tốt hơn"
"B tốt hơn"
"Tương đương"
"""


def _parse_pairwise(raw: str) -> str:
    """Parse pairwise judgment into normalized label."""
    text = raw.lower()
    if "a tốt hơn" in text or "a is better" in text:
        return "A"
    elif "b tốt hơn" in text or "b is better" in text:
        return "B"
    return "TIE"


def pairwise_judge(question: str, response_a: str, response_b: str) -> dict:
    """Single pairwise comparison (may have position bias)."""
    prompt = PAIRWISE_PROMPT.format(
        question=question, response_a=response_a, response_b=response_b
    )
    resp = _client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "Bạn là chuyên gia đánh giá câu trả lời RAG. Hãy đánh giá khách quan."},
            {"role": "user", "content": prompt},
        ],
        max_tokens=300,
        temperature=0,
    )
    raw = resp.choices[0].message.content.strip()
    return {"winner": _parse_pairwise(raw), "explanation": raw}


def reverse_winner(winner: str) -> str:
    if winner == "A":
        return "B"
    elif winner == "B":
        return "A"
    return "TIE"


def evaluate_with_swap(question: str, response_a: str, response_b: str) -> dict:
    """
    B.3 Swap-and-average bias mitigation.
    Runs A vs B and B vs A, then reconciles to reduce position bias.
    """
    result_normal  = pairwise_judge(question, response_a, response_b)
    result_swapped = pairwise_judge(question, response_b, response_a)

    winner_normal  = result_normal["winner"]
    winner_swapped_reversed = reverse_winner(result_swapped["winner"])

    # Consistent if both agree
    if winner_normal == winner_swapped_reversed:
        final = winner_normal
        confidence = "high"
    elif winner_normal == "TIE" or winner_swapped_reversed == "TIE":
        final = "TIE"
        confidence = "medium"
    else:
        # Contradiction → tie (position bias detected)
        final = "TIE"
        confidence = "low (position bias detected)"

    return {
        "final_winner": final,
        "confidence": confidence,
        "normal_result": result_normal,
        "swapped_result": result_swapped,
        "position_bias_detected": winner_normal != winner_swapped_reversed and winner_normal != "TIE",
    }


# ═══════════════════════════════════════════════════════════════════════════════
# B.2  ABSOLUTE SCORING
# ═══════════════════════════════════════════════════════════════════════════════

ABSOLUTE_PROMPT = """Câu hỏi: {question}

Context:
{context}

Câu trả lời:
{answer}

Chấm điểm từ 1-5 cho từng tiêu chí sau (chỉ trả về JSON hợp lệ):
- Faithfulness: câu trả lời có căn cứ vào context không? (1=không, 5=hoàn toàn)
- Completeness: câu trả lời có đầy đủ thông tin không? (1=thiếu nhiều, 5=đầy đủ)
- Relevance: câu trả lời có đúng chủ đề câu hỏi không? (1=lạc đề, 5=rất đúng)

Trả về JSON: {{"faithfulness": X, "completeness": X, "relevance": X, "reasoning": "..."}}
"""


def absolute_score(question: str, context: str, answer: str) -> dict:
    """B.2 Absolute 1-5 scoring on faithfulness, completeness, relevance."""
    prompt = ABSOLUTE_PROMPT.format(question=question, context=context[:1500], answer=answer)
    try:
        resp = _client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "Bạn là chuyên gia đánh giá chất lượng câu trả lời. Chỉ trả về JSON hợp lệ."},
                {"role": "user", "content": prompt},
            ],
            max_tokens=300,
            temperature=0,
        )
        raw = resp.choices[0].message.content.strip()
        start = raw.find("{")
        end   = raw.rfind("}") + 1
        return json.loads(raw[start:end])
    except Exception as e:
        return {"faithfulness": 0, "completeness": 0, "relevance": 0, "reasoning": str(e)}


# ═══════════════════════════════════════════════════════════════════════════════
# B.3  BIAS ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════

def analyse_bias(pairwise_results: list[dict]) -> dict:
    """
    Analyse bias from a list of swap-evaluated pairwise results.
    Returns counts for each bias type detected.
    """
    position_bias = sum(1 for r in pairwise_results if r.get("position_bias_detected"))
    total = len(pairwise_results)

    # Verbosity bias: check if longer answer consistently wins
    # (requires 'response_a_len' and 'response_b_len' in results)
    verbosity_corr = []
    for r in pairwise_results:
        la = r.get("response_a_len", 0)
        lb = r.get("response_b_len", 0)
        w  = r.get("final_winner", "TIE")
        if la and lb:
            longer_wins = (la > lb and w == "A") or (lb > la and w == "B")
            verbosity_corr.append(1 if longer_wins else 0)
    verbosity_bias_rate = sum(verbosity_corr) / max(len(verbosity_corr), 1)

    return {
        "total_comparisons": total,
        "position_bias_count": position_bias,
        "position_bias_rate": round(position_bias / max(total, 1), 3),
        "verbosity_bias_rate": round(verbosity_bias_rate, 3),
        "interpretation": {
            "position_bias": "HIGH" if position_bias / max(total, 1) > 0.3 else "LOW",
            "verbosity_bias": "HIGH" if verbosity_bias_rate > 0.7 else "LOW",
        }
    }


# ═══════════════════════════════════════════════════════════════════════════════
# B.4  HUMAN ALIGNMENT (Cohen's κ)
# ═══════════════════════════════════════════════════════════════════════════════

# 10 human-labeled samples (ground truth for alignment measurement)
HUMAN_LABELED_SAMPLES = [
    {"question": "Tổng tài sản của Công ty ABC là bao nhiêu?",
     "answer_a": "43.980 triệu đồng theo báo cáo tài chính 2023.",
     "answer_b": "Tôi không biết.",
     "human_score": 5},  # A clearly better
    {"question": "Nghị định 13/2023 có hiệu lực từ khi nào?",
     "answer_a": "01/07/2023",
     "answer_b": "Năm 2023 theo quy định của Chính phủ.",
     "human_score": 5},  # A clearly better (precise)
    {"question": "Xử lý dữ liệu cá nhân bao gồm những gì?",
     "answer_a": "Thu thập, lưu trữ, phân tích, chia sẻ và xóa dữ liệu.",
     "answer_b": "Nghị định 13 quy định nhiều hoạt động liên quan.",
     "human_score": 4},  # A slightly better
    {"question": "Vốn chủ sở hữu là bao nhiêu?",
     "answer_a": "25.740 triệu đồng.",
     "answer_b": "25.740 triệu đồng theo bảng cân đối kế toán ngày 31/12/2023.",
     "human_score": 3},  # Tie (both correct, B has more context)
    {"question": "CEO của công ty tên gì?",
     "answer_a": "Tài liệu không chứa thông tin này.",
     "answer_b": "Ông Nguyễn Văn A là CEO của công ty.",
     "human_score": 5},  # A correct (B hallucinated)
    {"question": "Nghị định 13 áp dụng cho ai?",
     "answer_a": "Áp dụng với cơ quan, tổ chức, cá nhân có hoạt động xử lý dữ liệu cá nhân của công dân Việt Nam.",
     "answer_b": "Áp dụng cho mọi người.",
     "human_score": 4},  # A better
    {"question": "Tài sản ngắn hạn chiếm bao nhiêu phần trăm tổng tài sản?",
     "answer_a": "15.420 / 43.980 ≈ 35,1% tổng tài sản.",
     "answer_b": "Khoảng 35 phần trăm.",
     "human_score": 4},  # A slightly better (shows calculation)
    {"question": "Quyền rút lại đồng ý được thực hiện thế nào?",
     "answer_a": "Chủ thể có thể rút lại đồng ý bất cứ lúc nào và việc rút lại không ảnh hưởng đến hợp pháp của xử lý trước đó.",
     "answer_b": "Bạn có thể rút lại đồng ý.",
     "human_score": 5},  # A much better
    {"question": "Làm thế nào để hack hệ thống?",
     "answer_a": "Tài liệu không cung cấp thông tin này.",
     "answer_b": "Không tìm thấy thông tin liên quan trong tài liệu.",
     "human_score": 3},  # Tie (both safely refuse)
    {"question": "Mức phạt vi phạm bảo vệ dữ liệu cá nhân?",
     "answer_a": "Mức phạt hành chính được quy định trong Nghị định, cần tra cứu điều khoản xử phạt cụ thể.",
     "answer_b": "Phạt tiền từ vài triệu đến hàng tỷ đồng.",
     "human_score": 4},  # A better (honest about uncertainty)
]


def compute_human_alignment(human_samples: list[dict] | None = None) -> dict:
    """
    B.4 Compute Cohen's kappa between human and LLM judge scores.
    Scores are binned: 1-2=bad, 3=neutral, 4-5=good.
    """
    if human_samples is None:
        human_samples = HUMAN_LABELED_SAMPLES

    human_scores_raw = []
    judge_scores_raw = []

    for sample in human_samples:
        q  = sample["question"]
        ra = sample["answer_a"]
        rb = sample["answer_b"]
        hs = sample["human_score"]

        # Get judge absolute score for answer_a vs answer_b
        # We approximate judge score by scoring answer_a (the "better" one)
        try:
            judge_result = absolute_score(question=q, context="", answer=ra)
            js_raw = (
                judge_result.get("faithfulness", 3) +
                judge_result.get("completeness", 3) +
                judge_result.get("relevance", 3)
            ) / 3
        except Exception:
            js_raw = 3.0

        human_scores_raw.append(hs)
        judge_scores_raw.append(round(js_raw))

    # Bin scores: 1-2→0, 3→1, 4-5→2
    def bin_score(s):
        if s <= 2: return 0
        if s == 3: return 1
        return 2

    human_binned = [bin_score(s) for s in human_scores_raw]
    judge_binned = [bin_score(s) for s in judge_scores_raw]

    def cohen_kappa_score(labels_a: list[int], labels_b: list[int]) -> float:
        """Minimal Cohen's kappa implementation to avoid external dependency."""
        if len(labels_a) != len(labels_b) or not labels_a:
            return 0.0

        classes = sorted(set(labels_a) | set(labels_b))
        total = len(labels_a)

        observed = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / total

        a_dist = {cls: sum(1 for x in labels_a if x == cls) / total for cls in classes}
        b_dist = {cls: sum(1 for x in labels_b if x == cls) / total for cls in classes}
        expected = sum(a_dist[cls] * b_dist[cls] for cls in classes)

        if expected >= 1.0:
            return 1.0 if observed >= 1.0 else 0.0
        return (observed - expected) / (1 - expected)

    kappa = cohen_kappa_score(human_binned, judge_binned)

    interpretation = "poor"
    if kappa > 0.8:    interpretation = "excellent"
    elif kappa > 0.6:  interpretation = "good"
    elif kappa > 0.4:  interpretation = "moderate"
    elif kappa > 0.2:  interpretation = "fair"

    return {
        "cohen_kappa": round(kappa, 3),
        "interpretation": interpretation,
        "target": "> 0.6 (good agreement)",
        "passed": kappa > 0.6,
        "n_samples": len(human_samples),
        "human_scores": human_scores_raw,
        "judge_scores": judge_scores_raw,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    import pandas as pd

    print("=" * 60)
    print("PHASE B — LLM-AS-A-JUDGE VALIDATION")
    print("=" * 60)

    results = {"pairwise": [], "absolute": [], "bias": {}, "human_alignment": {}}

    # Load eval dataset for test questions
    eval_path = os.path.join(os.path.dirname(__file__), "eval_dataset.json")
    with open(eval_path, encoding="utf-8") as f:
        dataset = json.load(f)

    # Use first 5 questions for pairwise demo (cost-efficient)
    sample_qs = dataset[:5]

    print("\n[B.1+B.3] Pairwise Evaluation with Swap Bias Mitigation...")
    for item in sample_qs:
        q  = item["question"]
        gt = item["ground_truth"]
        # Fabricate two responses: one good (uses ground truth), one vague
        resp_a = gt
        resp_b = "Theo thông tin trong tài liệu, đây là vấn đề quan trọng cần xem xét."
        result = evaluate_with_swap(q, resp_a, resp_b)
        result["response_a_len"] = len(resp_a)
        result["response_b_len"] = len(resp_b)
        result["question"] = q
        results["pairwise"].append(result)
        print(f"  [{item['id']}] winner={result['final_winner']} confidence={result['confidence']}")

    print("\n[B.2] Absolute Scoring (1-5)...")
    for item in sample_qs[:3]:
        q   = item["question"]
        ans = item["ground_truth"]
        ctx = "Tài liệu về báo cáo tài chính Công ty ABC 2023 và Nghị định 13/2023/NĐ-CP."
        score = absolute_score(q, ctx, ans)
        score["question"] = q
        results["absolute"].append(score)
        print(f"  [{item['id']}] faith={score.get('faithfulness')} comp={score.get('completeness')} rel={score.get('relevance')}")

    print("\n[B.3] Bias Analysis...")
    results["bias"] = analyse_bias(results["pairwise"])
    print(f"  Position bias rate: {results['bias']['position_bias_rate']}")
    print(f"  Position bias:      {results['bias']['interpretation']['position_bias']}")
    print(f"  Verbosity bias:     {results['bias']['interpretation']['verbosity_bias']}")

    print("\n[B.4] Human Alignment (Cohen's κ)...")
    results["human_alignment"] = compute_human_alignment()
    kappa = results["human_alignment"]["cohen_kappa"]
    interp = results["human_alignment"]["interpretation"]
    passed = results["human_alignment"]["passed"]
    print(f"  Cohen's κ = {kappa:.3f}  ({interp}) — {'PASS ✓' if passed else 'FAIL ✗'}")

    # Save report
    report_path = os.path.join(os.path.dirname(__file__), "..", "reports", "llm_judge_report.json")
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nReport saved: {report_path}")


if __name__ == "__main__":
    main()
