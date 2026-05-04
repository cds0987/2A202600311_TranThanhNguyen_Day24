# Individual Reflection — Lab 18

**Tên:** [Họ tên của bạn]  
**Module phụ trách:** M2 — Hybrid Search (BM25 + OpenAI Dense + RRF)

---

## 1. Đóng góp kỹ thuật

- Module đã implement: `src/m2_search.py` — BM25Search, DenseSearch (OpenAI embeddings + Qdrant in-memory), `reciprocal_rank_fusion`
- Các hàm/class chính đã viết:
  - `BM25Search.index()` / `.search()` — rank_bm25, Vietnamese tokenization
  - `DenseSearch.index()` / `.search()` — OpenAI text-embedding-3-small, Qdrant query_points
  - `reciprocal_rank_fusion()` — merge BM25 + Dense với công thức 1/(k + rank)
  - `HybridSearch` — orchestrate BM25 + Dense + RRF
- Số tests pass: 5/5

---

## 2. Kiến thức học được

- **Khái niệm mới nhất:** Reciprocal Rank Fusion (RRF) — cách merge 2 ranked list khác scale (BM25 score vs cosine similarity) mà không cần normalize. RRF chỉ dùng rank, không dùng score → robust với các outliers.
- **Điều bất ngờ nhất:** BM25 cải thiện Context Precision nhiều hơn expected (+0.24). Với documents tiếng Việt có nhiều thuật ngữ chuyên ngành (số điều khoản, số tiền cụ thể), BM25 exact match hiệu quả hơn dense semantic search.
- **Kết nối với bài giảng:** Slide "Hybrid Search > Dense Only for domain-specific queries" — lab này confirm điều này với data thực tế tiếng Việt.

---

## 3. Khó khăn & Cách giải quyết

- **Khó khăn lớn nhất:** Qdrant client API thay đổi trong v1.7+ — method `.search()` bị deprecated, thay bằng `.query_points()`. Error `AttributeError: 'QdrantClient' object has no attribute 'search'` mất thời gian debug.
- **Cách giải quyết:** Đọc Qdrant changelog, tìm method mới `query_points(collection_name, query, limit)`, test với in-memory client trước khi integrate vào pipeline.
- **Thời gian debug:** ~20 phút

---

## 4. Nếu làm lại

- **Sẽ làm khác:** Implement metadata filtering trong DenseSearch — filter theo `source` document trước khi RRF. Điều này sẽ giải quyết cross-document contamination (failure #4, #5 trong report).
- **Module nào muốn thử tiếp:** M3 Reranker — muốn thử cross-encoder thực sự (BAAI/bge-reranker) thay vì LLM-based scoring để giảm latency từ 3.1s → <100ms/query.

---

## 5. Tự đánh giá

| Tiêu chí | Tự chấm (1-5) |
|----------|---------------|
| Hiểu bài giảng | 4 |
| Code quality | 4 |
| Teamwork | 5 |
| Problem solving | 4 |
