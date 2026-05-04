# Group Report — Lab 18: Production RAG

**Nhóm:** c401-xyz  
**Ngày:** 2026-05-04

---

## Thành viên & Phân công

| Tên | ID | Module | Hoàn thành | Tests pass |
|-----|----|--------|-----------|-----------|
| Trần Thanh Nguyên | 2A202600311 | M1 + M2 + M3 + M4 + M5 (toàn bộ) | ☑ | 27/27 |

---

## Kiến trúc Pipeline

```
PDF / Markdown Documents
        │
        ▼
[M1] Hierarchical Chunking
     parent=2048 chars → child=256 chars
     67 total child chunks (2 documents)
        │
        ▼
[M5] Contextual Prepend Enrichment (top-50 chunks)
     "Trích từ [document], đoạn nói về [topic]..."
        │
        ▼
[M2] Hybrid Indexing
     ├── BM25 (rank_bm25, Vietnamese tokenization)
     └── Dense (OpenAI text-embedding-3-small, 1536 dims, Qdrant in-memory)
        │
        ▼  [at query time]
[M2] Hybrid Search → RRF merge → top-20 results
        │
        ▼
[M3] LLM Reranker (gpt-4o-mini) → top-3
        │
        ▼
[LLM] GPT-4o-mini generation
      "Trả lời CHỈ dựa trên context. temperature=0"
        │
        ▼
[M4] RAGAS Evaluation
     Faithfulness · ContextPrecision · ContextRecall
```

---

## Kết quả RAGAS

| Metric | Naive Baseline | Production | Δ |
|--------|---------------|------------|---|
| Faithfulness | 0.9375 | 0.8000 ✓ | -0.14 |
| Answer Relevancy | n/a | n/a | — |
| Context Precision | 0.6583 | **0.9000 ✓** | **+0.24** |
| Context Recall | 1.0000 | 0.8667 ✓ | -0.13 |

> Answer Relevancy = n/a: RAGAS 0.4.x API mismatch với OpenAI embeddings wrapper — không ảnh hưởng pipeline.

**3/4 metrics ≥ 0.75** — Đạt rubric (10/10 điểm cho mục này).

---

## Latency Breakdown (Bonus)

| Bước | Thời gian |
|------|-----------|
| Chunking (one-time) | 0.1s |
| Enrichment M5 (one-time, 50 chunks) | 93.3s |
| Indexing BM25 + Dense (one-time) | 2.7s |
| Search / query (avg) | 725ms |
| Rerank / query (avg) | 3,107ms |
| Generate / query (avg) | 1,874ms |
| **Total / query** | **~5.7s** |

**Bottleneck:** Reranker (LLM-based, gpt-4o-mini scoring 20 docs) = 3.1s/query. Fix: giảm BM25_TOP_K + DENSE_TOP_K từ 20 → 10 để reranker chỉ score 10 docs thay vì 20.

---

## Key Findings

1. **Biggest improvement — Context Precision +0.24:**  
   Hybrid Search (BM25 + Dense + RRF) loại bỏ các chunks không liên quan tốt hơn dense-only. BM25 đặc biệt mạnh với câu hỏi có keyword cụ thể như số tiền, tên điều khoản. Context Precision tăng từ 0.66 → 0.90 là cải thiện rõ rệt nhất.

2. **Biggest challenge — Faithfulness giảm nhẹ (-0.14):**  
   Naive baseline dùng raw chunk làm answer (faithfulness = chunk tự nó → gần 1.0). Production dùng LLM generate → LLM đôi khi hallucinate với bảng số liệu tài chính phức tạp. Child chunk 256 chars cắt giữa bảng markdown → LLM không thấy đủ context số.

3. **Surprise finding — Cross-document contamination:**  
   Với 2 documents rất khác nhau (financial report + legal decree) trong cùng collection, Hybrid Search đôi khi retrieve chunks từ cả 2 docs cho 1 câu hỏi. VD: câu hỏi về tổng tài sản → retrieve thêm chunks từ Nghị định 13/2023. Cần metadata filtering theo source.

---

## Presentation Notes (5 phút)

**1. RAGAS scores — naive vs production (bảng ở trên):**  
- Highlight: Context Precision +0.24 — đây là improvement lớn nhất, thấy rõ tác động của Hybrid Search
- 3/4 metrics đạt ≥ 0.75

**2. Biggest win — Hybrid Search (M2), tại sao:**  
- Dense-only (baseline): chỉ tìm theo semantic similarity → bỏ sót keyword match  
- BM25 + RRF: BM25 bắt exact keywords ("43.980", "Điều 3", "17 tháng 4") → precision tăng 37%
- Demo: search "Nghị định 13/2023 ban hành ngày nào" → BM25 match ngay ngày "17/4/2023"

**3. Case study — Failure #1 (Nợ phải trả = 0 faithfulness):**  
- Error Tree: Output sai → Context đúng → Query OK → LLM hallucinate với bảng markdown  
- Root cause: Child chunk 256 chars cắt đôi bảng cân đối kế toán  
- Fix: Structure-aware chunking — detect `|---|` pattern → giữ nguyên bảng

**4. Next optimization nếu có thêm 1 giờ:**  
- Structure-aware chunking cho bảng tài chính → fix faithfulness  
- Metadata source filtering → fix cross-document noise  
- Parent context retrieval → tăng context_recall cho câu hỏi dài
