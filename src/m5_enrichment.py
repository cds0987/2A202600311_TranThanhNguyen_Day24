"""
Module 5: Enrichment Pipeline
==============================
Làm giàu chunks TRƯỚC khi embed: Summarize, HyQA, Contextual Prepend, Auto Metadata.

Test: pytest tests/test_m5.py
"""

import os, sys, json
from dataclasses import dataclass, field

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import OPENAI_API_KEY


@dataclass
class EnrichedChunk:
    """Chunk đã được làm giàu."""
    original_text: str
    enriched_text: str
    summary: str
    hypothesis_questions: list[str]
    auto_metadata: dict
    method: str


def _openai_chat(system: str, user: str, max_tokens: int = 200) -> str:
    """Helper: single OpenAI chat call."""
    from openai import OpenAI
    client = OpenAI(api_key=OPENAI_API_KEY)
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        max_tokens=max_tokens,
        temperature=0.3,
    )
    return resp.choices[0].message.content.strip()


# ─── Technique 1: Chunk Summarization ────────────────────


def summarize_chunk(text: str) -> str:
    """Tạo summary ngắn cho chunk (2-3 câu)."""
    try:
        return _openai_chat(
            system="Tóm tắt đoạn văn sau trong 2-3 câu ngắn gọn bằng tiếng Việt.",
            user=text[:1500],
            max_tokens=150,
        )
    except Exception:
        # Extractive fallback
        sentences = text.split(". ")
        return ". ".join(sentences[:2]) + "." if sentences else text


# ─── Technique 2: Hypothesis Question-Answer (HyQA) ─────


def generate_hypothesis_questions(text: str, n_questions: int = 3) -> list[str]:
    """Generate câu hỏi mà chunk có thể trả lời."""
    try:
        raw = _openai_chat(
            system=f"Dựa trên đoạn văn, tạo {n_questions} câu hỏi mà đoạn văn có thể trả lời. Mỗi câu hỏi trên 1 dòng.",
            user=text[:1500],
            max_tokens=200,
        )
        questions = [q.strip().lstrip("0123456789.-) ") for q in raw.split("\n") if q.strip()]
        return questions[:n_questions]
    except Exception:
        return []


# ─── Technique 3: Contextual Prepend (Anthropic style) ──


def contextual_prepend(text: str, document_title: str = "") -> str:
    """Prepend 1 câu context mô tả chunk nằm ở đâu trong document."""
    try:
        context = _openai_chat(
            system="Viết 1 câu ngắn mô tả đoạn văn này nằm ở đâu trong tài liệu và nói về chủ đề gì. Chỉ trả về 1 câu.",
            user=f"Tài liệu: {document_title}\n\nĐoạn văn:\n{text[:800]}",
            max_tokens=80,
        )
        return f"{context}\n\n{text}"
    except Exception:
        return text


# ─── Technique 4: Auto Metadata Extraction ──────────────


def extract_metadata(text: str) -> dict:
    """LLM extract metadata: topic, entities, category, language."""
    try:
        raw = _openai_chat(
            system='Trích xuất metadata từ đoạn văn. Trả về JSON hợp lệ: {"topic": "...", "entities": ["..."], "category": "policy|hr|it|finance|legal", "language": "vi|en"}',
            user=text[:1000],
            max_tokens=150,
        )
        start = raw.find("{")
        end = raw.rfind("}") + 1
        return json.loads(raw[start:end])
    except Exception:
        return {}


# ─── Full Enrichment Pipeline ────────────────────────────


def enrich_chunks(
    chunks: list[dict],
    methods: list[str] | None = None,
) -> list[EnrichedChunk]:
    """
    Chạy enrichment pipeline trên danh sách chunks.

    Args:
        chunks: List of {"text": str, "metadata": dict}
        methods: ["contextual", "hyqa", "metadata", "summary", "full"]
    """
    if methods is None:
        methods = ["contextual", "hyqa", "metadata"]

    enriched = []
    for chunk in chunks:
        text = chunk["text"]
        meta = chunk.get("metadata", {})
        source = meta.get("source", "")

        summary = ""
        questions: list[str] = []
        enriched_text = text
        auto_meta: dict = {}

        try:
            if "summary" in methods or "full" in methods:
                summary = summarize_chunk(text)

            if "hyqa" in methods or "full" in methods:
                questions = generate_hypothesis_questions(text)

            if "contextual" in methods or "full" in methods:
                enriched_text = contextual_prepend(text, source)

            if "metadata" in methods or "full" in methods:
                auto_meta = extract_metadata(text)

        except Exception as e:
            print(f"  [Enrichment warning] {e}")

        enriched.append(EnrichedChunk(
            original_text=text,
            enriched_text=enriched_text,
            summary=summary,
            hypothesis_questions=questions,
            auto_metadata={**meta, **auto_meta},
            method="+".join(methods),
        ))

    return enriched


# ─── Main ────────────────────────────────────────────────

if __name__ == "__main__":
    sample = "Nhân viên chính thức được nghỉ phép năm 12 ngày làm việc mỗi năm. Số ngày nghỉ phép tăng thêm 1 ngày cho mỗi 5 năm thâm niên công tác."

    print("=== Enrichment Pipeline Demo ===\n")
    print(f"Original: {sample}\n")

    s = summarize_chunk(sample)
    print(f"Summary: {s}\n")

    qs = generate_hypothesis_questions(sample)
    print(f"HyQA questions: {qs}\n")

    ctx = contextual_prepend(sample, "Sổ tay nhân viên VinUni 2024")
    print(f"Contextual: {ctx}\n")

    meta = extract_metadata(sample)
    print(f"Auto metadata: {meta}")
