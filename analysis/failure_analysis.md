# Failure Analysis — Lab 18: Production RAG

**Nhóm:** c401-xyz  
**Thành viên:** Trần Thanh Nguyên (2A202600311) — 1 thành viên, phụ trách toàn bộ pipeline

---

## RAGAS Scores

| Metric | Naive Baseline | Production | Δ |
|--------|---------------|------------|---|
| Faithfulness | 0.9375 | 0.8000 | -0.14 |
| Answer Relevancy | n/a | n/a | — |
| Context Precision | 0.6583 | 0.9000 | **+0.24** |
| Context Recall | 1.0000 | 0.8667 | -0.13 |

> **Note:** Answer Relevancy = n/a do lỗi API version của RAGAS 0.4.x với OpenAI embeddings. Không ảnh hưởng đến pipeline.

**Biggest win:** Context Precision tăng **+0.24** (từ 0.66 → 0.90) nhờ Hybrid Search + Reranking.

---

## Error Tree

```
Output sai?
├── YES → Context đúng?
│         ├── YES → LLM hallucinating → Fix: tighten prompt, temperature=0
│         └── NO  → Query rewrite OK?
│                   ├── YES → chunking miss → Fix: better chunking, add BM25
│                   └── NO  → query ambiguous → Fix: query rewriting step
└── NO  → ✓ (pass)
```

---

## Bottom-5 Failures (từ ragas_report.json)

### #1 — Faithfulness = 0.0 (LLM Hallucinating)
- **Question:** Nợ phải trả của Công ty Cổ phần ABC tính đến ngày 31/12/2023 là bao nhiêu?
- **Expected:** 18.240 triệu đồng (Nợ ngắn hạn 10.500 + Nợ dài hạn 7.740)
- **Got:** LLM trả lời không dựa trên context — đưa ra số liệu không có trong tài liệu
- **Worst metric:** faithfulness = 0.0
- **Error Tree:**
  - Output đúng? → **Không**
  - Context đúng? → **Có** (bảng cân đối kế toán được retrieve)
  - Query rewrite OK? → **Có** (câu hỏi rõ ràng)
  - → Root cause: **LLM hallucinating** — bảng markdown phức tạp với nhiều số liệu khiến LLM bị confused
- **Root cause:** Chunk chứa bảng tài chính bị cắt giữa chừng (child chunk 256 chars không đủ để chứa cả bảng). LLM không thấy đủ context → hallucinate.
- **Suggested fix:** Tăng child_size cho structured documents (bảng/table); dùng structure-aware chunking để giữ nguyên bảng.

### #2 — Faithfulness = 0.0 (LLM Hallucinating)
- **Question:** Đối tượng nào không thuộc phạm vi áp dụng của Nghị định số 13/2023/NĐ-CP?
- **Expected:** Nghị định liệt kê 4 nhóm ĐỐI TƯỢNG ÁP DỤNG, không nêu ngoại lệ
- **Got:** LLM bịa ra các đối tượng ngoại lệ không có trong văn bản
- **Worst metric:** faithfulness = 0.0
- **Error Tree:**
  - Output đúng? → **Không**
  - Context đúng? → **Không** (Điều 2 về đối tượng áp dụng không được retrieve đầy đủ)
  - Query rewrite OK? → **Không** (câu hỏi hỏi về điều không được đề cập trong văn bản)
  - → Root cause: **PreRAG issue** — câu hỏi hỏi về "ngoại lệ" nhưng văn bản chỉ nói về "đối tượng áp dụng"
- **Root cause:** Vocabulary mismatch — câu hỏi dùng "không thuộc phạm vi" nhưng context dùng "đối tượng áp dụng". BM25 không match; dense search cũng yếu vì khái niệm đối lập.
- **Suggested fix:** Query rewriting — paraphrase "không thuộc phạm vi" → "đối tượng áp dụng". Thêm HyDE (Hypothetical Document Embeddings).

### #3 — Context Recall = 0.6667
- **Question:** Dữ liệu cá nhân cơ bản bao gồm những thông tin nào?
- **Expected:** Danh sách đầy đủ ~15 loại thông tin trong Điều 3
- **Got:** Chỉ retrieve được một phần danh sách (chunk bị cắt giữa list)
- **Worst metric:** context_recall = 0.6667
- **Error Tree:**
  - Output đúng? → **Không** (thiếu một số loại dữ liệu)
  - Context đúng? → **Không** (chỉ có 2/3 thông tin cần thiết)
  - Query rewrite OK? → **Có**
  - → Root cause: **Chunking miss** — Điều 3 rất dài, bị chia thành nhiều child chunks (256 chars), nhưng chỉ retrieve được 3 top chunks
- **Root cause:** Child chunk size (256 chars) quá nhỏ so với nội dung Điều 3 (~1000 chars). RERANK_TOP_K=3 không đủ để capture toàn bộ danh sách.
- **Suggested fix:** Tăng RERANK_TOP_K từ 3 → 5; hoặc dùng parent retrieval (retrieve child → return parent với context đầy đủ).

### #4 — Context Precision: diagnose từ pattern
- **Question:** Tổng tài sản của Công ty Cổ phần ABC tính đến ngày 31/12/2023 là bao nhiêu?
- **Expected:** 43.980 triệu đồng
- **Got:** Câu trả lời đúng (faithfulness OK) nhưng có thêm chunks không liên quan về pháp lý
- **Worst metric:** context_precision — mixed chunks tài chính + pháp lý
- **Error Tree:**
  - Output đúng? → **Có** (answer đúng)
  - Context đúng? → **Một phần** (có chunks từ Nghị định 13/2023 lẫn vào)
  - → Root cause: **Cross-document contamination** — 2 documents trong cùng collection, RRF gộp chunks từ cả 2
- **Root cause:** Không có metadata filtering theo document source. Câu hỏi về tài chính nhưng retrieve cả chunks từ văn bản pháp lý.
- **Suggested fix:** Thêm metadata filter `source=bctc_2023.md` khi query; hoặc dùng collection riêng cho từng document.

### #5 — Context Precision: similar pattern
- **Question:** Doanh thu bán hàng và cung cấp dịch vụ của Công ty Cổ phần ABC trong năm 2023 là bao nhiêu?
- **Expected:** 48.500 triệu đồng
- **Got:** Answer đúng nhưng context bị pha trộn với chunks không liên quan
- **Worst metric:** context_precision — irrelevant legal chunks retrieved alongside financial data
- **Error Tree:**
  - Output đúng? → **Có** (answer đúng)
  - Context đúng? → **Không hoàn toàn** (cross-document noise)
  - → Root cause: Same as #4 — no document-level filtering
- **Root cause:** Cross-document contamination từ Hybrid Search không có document-level filter.
- **Suggested fix:** Implement source-level metadata filtering; Qdrant supports payload filters natively.

---

## Case Study cho Presentation

**Question chọn:** Failure #1 — Nợ phải trả của Công ty Cổ phần ABC

**Error Tree walkthrough:**
1. Output đúng? → **Không** — LLM trả 0 điểm faithfulness
2. Context đúng? → **Có** — bảng tài chính được retrieve, nhưng chunk cắt giữa bảng
3. Query rewrite OK? → **Có** — câu hỏi rõ ràng
4. **Fix ở bước chunking:** Structure-aware chunking để không cắt giữa bảng markdown

**Pattern chung (5 failures):**
- 2/5 failures do faithfulness thấp → LLM hallucinate với structured data (bảng)
- 2/5 failures do cross-document noise → thiếu metadata filtering  
- 1/5 failure do context_recall → chunk size quá nhỏ

**Nếu có thêm 1 giờ, sẽ optimize:**
1. **Structure-aware chunking** cho bảng tài chính → fix faithfulness
2. **Metadata filtering** theo source document → fix context_precision
3. **Parent context retrieval** → tăng RERANK_TOP_K + return parent chunk
