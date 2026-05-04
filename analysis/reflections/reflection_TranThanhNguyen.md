# Individual Reflection — Lab 18

**Tên:** Trần Thanh Nguyên  
**ID:** 2A202600311  
**Nhóm:** c401-xyz (1 thành viên)  
**Module phụ trách:** M1 + M2 + M3 + M4 + M5 (toàn bộ pipeline)

---

## 1. Đóng góp kỹ thuật

- Module đã implement: M1 Chunking, M2 Hybrid Search, M3 Reranker, M4 RAGAS Eval, M5 Enrichment, Pipeline tích hợp
- Các hàm/class chính đã viết:
  - `chunk_hierarchical()` — parent/child chunking (M1)
  - `BM25Search`, `DenseSearch`, `reciprocal_rank_fusion()` — hybrid search với OpenAI embeddings + Qdrant in-memory (M2)
  - `CrossEncoderReranker.rerank()` — LLM-based scoring với gpt-4o-mini (M3)
  - `evaluate_ragas()`, `failure_analysis()` — RAGAS 0.4.x evaluation (M4)
  - `enrich_chunks()`, `contextual_prepend()` — enrichment pipeline (M5)
  - `build_pipeline()`, `run_query()`, `evaluate_pipeline()` — full production pipeline
- Số tests pass: 27/27 (M1: 8, M2: 5, M3: 5, M4: 4, M5: 5)

---

## 2. Kiến thức học được

- **Khái niệm mới nhất:** Reciprocal Rank Fusion (RRF) — cách merge BM25 và Dense search mà không cần normalize score. Chỉ dùng rank thay vì raw score → robust với scale khác nhau. Công thức `1/(k + rank)` đơn giản nhưng hiệu quả.
- **Điều bất ngờ nhất:** BM25 (keyword search cũ) cải thiện Context Precision +0.24 — nhiều hơn expected. Với văn bản pháp lý và tài chính tiếng Việt có nhiều thuật ngữ cụ thể (số điều khoản, số tiền chính xác), BM25 exact match vượt trội hơn dense semantic search.
- **Kết nối với bài giảng:** Slide "Production RAG = Hybrid > Dense Only" và "Contextual Prepend giảm 49% retrieval failure (Anthropic)" — lab này confirm cả 2 điều này với data tiếng Việt thực tế.

---

## 3. Khó khăn & Cách giải quyết

- **Khó khăn lớn nhất:** PDF documents là scanned images — pdfplumber và PyMuPDF không extract được text (0 chars/page). Phải tạo markdown documents thay thế để pipeline có data chạy.
- **Cách giải quyết:** Tạo `data/nghi_dinh_13_2023.md` và `data/bctc_2023.md` với nội dung đại diện từ 2 documents gốc; update `load_documents()` để load cả .md và .pdf.
- **Thời gian debug:** ~30 phút (test từng PDF loader: pdfplumber → pypdfium2 → PyMuPDF → xác nhận tất cả fail → tạo markdown)

---

## 4. Nếu làm lại

- **Sẽ làm khác:** Implement structure-aware chunking (M1) để không cắt giữa bảng markdown — đây là root cause của failure #1 và #2 (faithfulness = 0 với bảng tài chính). Thêm metadata source filtering trong M2 để tránh cross-document contamination.
- **Module nào muốn thử tiếp:** M3 với cross-encoder thực sự (BAAI/bge-reranker-v2-m3) thay vì LLM-based scoring — để giảm latency rerank từ 3.1s → <100ms/query mà vẫn giữ quality tốt.

---

## 5. Tự đánh giá

| Tiêu chí | Tự chấm (1-5) |
|----------|---------------|
| Hiểu bài giảng | 5 |
| Code quality | 4 |
| Teamwork | 5 |
| Problem solving | 5 |
