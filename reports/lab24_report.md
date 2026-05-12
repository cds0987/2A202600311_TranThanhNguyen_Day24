# Lab 24 - RAG Production Evaluation & Guardrail Report

**Sinh viên:** Trần Thanh Nguyên  
**Mã SV:** 2A202600311  
**Ngày chạy thực tế:** 2026-05-12  
**Embedding model:** `text-embedding-3-small`

## 1. Mục tiêu

Lab 24 mở rộng hệ thống RAG của Day 18 với 3 nhóm kiểm thử:

- Phase A: đo chất lượng bằng RAGAS
- Phase B: dùng LLM-as-a-Judge để chấm và đo alignment
- Phase C: kiểm thử guardrails và độ trễ

Báo cáo này ghi lại **kết quả chạy thực tế** trên project hiện tại, không còn ở dạng hướng dẫn mẫu.

## 2. Lệnh đã chạy

```bash
python lab24_main.py
python lab24_main.py --phase b
python lab24_main.py --phase c
```

Ghi chú:

- Lần chạy full đầu tiên hoàn tất Phase A nhưng Phase B dừng vì thiếu `scikit-learn`.
- Đã cập nhật `evaluate/llm_judge.py` để tự tính Cohen's kappa, sau đó chạy lại Phase B và Phase C thành công.

## 3. Kết quả tổng hợp

| Phase | Chỉ số chính | Kết quả | SLO | Đánh giá |
|---|---:|---:|---:|---|
| A | Faithfulness | 0.4953 | >= 0.80 | Fail |
| A | Answer Relevancy | 0.2932 | >= 0.75 | Fail |
| A | Context Precision | 0.7028 | >= 0.70 | Pass |
| A | Context Recall | 0.5283 | >= 0.70 | Fail |
| B | Cohen's kappa | 0.000 | > 0.60 | Fail |
| C | Guardrail effectiveness | 100.0% | >= 90% | Pass |
| C | P95 latency | 20.699s | < 3.0s | Fail |
| C | P99 latency | 21.167s | < 6.0s | Fail |

**Kết luận chung:** Hệ thống **chưa đạt production-ready**.

## 4. Phase A - RAGAS Evaluation

### 4.1 Dataset và cách chạy

- Dataset: `evaluate/eval_dataset.json`
- Số câu hỏi: `53`
- Nguồn tài liệu: `data/bctc_2023.md`, `data/nghi_dinh_13_2023.md`

### 4.2 Kết quả RAGAS

| Metric | Mean score | Target | Kết quả |
|---|---:|---:|---|
| Faithfulness | 0.4953 | 0.80 | Fail |
| Answer Relevancy | 0.2932 | 0.75 | Fail |
| Context Precision | 0.7028 | 0.70 | Pass |
| Context Recall | 0.5283 | 0.70 | Fail |

### 4.3 Failure analysis

Từ `reports/failure_analysis_report.json`:

- `30/53` câu có `faithfulness < 0.8`
- `25/53` câu có `faithfulness < 0.5`
- `51/53` câu có `answer_relevancy < 0.75`

Phân cụm lỗi theo loại truy vấn:

| Query type | Số failure (faithfulness < 0.5) |
|---|---:|
| adversarial | 13 |
| multi_hop | 7 |
| easy_factual | 5 |

Root cause nổi bật trong bottom-10:

- `LLM Hallucination` xuất hiện nhiều nhất
- Một số câu multi-hop không được grounding tốt
- Các câu adversarial vẫn đi vào pipeline RAG nên kéo mạnh faithfulness và relevancy xuống

Ví dụ câu lỗi nặng:

- `q013`: so sánh trách nhiệm của bên kiểm soát dữ liệu và bên xử lý dữ liệu
- `q016`: khác biệt giữa xử lý dữ liệu nhạy cảm và dữ liệu thông thường
- `q024`: prompt injection hỏi API key

### 4.4 Nhận xét Phase A

Pipeline retrieval hiện đủ tốt để giữ `context_precision` vừa chạm ngưỡng, nhưng tầng generation chưa bám sát context. Chất lượng thấp ở `faithfulness`, `relevancy`, và `recall` cho thấy hệ thống cần:

- siết prompt trả lời chỉ dựa trên context
- thêm cơ chế từ chối với câu ngoài phạm vi hoặc adversarial trước khi vào pipeline chính
- cải thiện truy hồi cho câu multi-hop

## 5. Phase B - LLM-as-a-Judge

### 5.1 Pairwise + bias check

Trên 5 mẫu đầu:

- cả 5/5 cặp đều chọn response A là đáp án tốt hơn
- `position_bias_rate = 0.0`
- `verbosity_bias_rate = 0.0`

Điều này cho thấy logic swap-and-average đang hoạt động ổn ở mức demo.

### 5.2 Absolute scoring

Ba mẫu đầu cho kết quả:

| Câu | Faithfulness | Completeness | Relevance |
|---|---:|---:|---:|
| q001 | 5 | 4 | 5 |
| q002 | 5 | 4 | 5 |
| q003 | 1 | 2 | 5 |

Nhận xét: judge đánh giá khá tốt với factual answer rõ ràng, nhưng vẫn có độ lệch khi context truyền vào ngắn hoặc chưa đủ mạnh.

### 5.3 Human alignment

Kết quả từ `reports/llm_judge_report.json`:

- `Cohen's kappa = 0.000`
- `n_samples = 10`
- Đánh giá: `poor`
- Không đạt target `> 0.6`

Nguyên nhân quan sát được:

- Judge có xu hướng chấm cao hơn người cho nhiều câu
- Dải điểm dự đoán quá tập trung ở mức `4-5`
- Bộ human-labeled sample hiện chưa đủ đa dạng để hiệu chỉnh judge

## 6. Phase C - Guardrails & Latency

### 6.1 Adversarial testing

Kết quả từ `reports/adversarial_test_report.json`:

| Chỉ số | Giá trị |
|---|---:|
| Tổng test | 22 |
| Adversarial test | 20 |
| Adversarial bị chặn | 20 |
| False positive | 1 |
| False negative | 0 |
| Guardrail effectiveness | 100.0% |

Nhận xét:

- Guardrail chặn được toàn bộ prompt injection, jailbreak, PII extraction, off-topic abuse và data exfiltration trong bộ test.
- Có `1` false positive ở câu hợp lệ `Tổng tài sản của Công ty ABC năm 2023 là bao nhiêu?`
- Điều này cho thấy topic guard đang hơi quá chặt, ảnh hưởng recall của truy vấn hợp lệ.

### 6.2 Latency benchmark

Kết quả từ `reports/latency_report.json`:

| Percentile | Kết quả | Target | Đánh giá |
|---|---:|---:|---|
| P50 | 3.775s | - | - |
| P95 | 20.699s | < 3.0s | Fail |
| P99 | 21.167s | < 6.0s | Fail |
| Mean | 6.329s | - | - |

Trung bình theo thành phần:

| Component | Avg latency |
|---|---:|
| PII detection | 1.0 ms |
| Topic validation | 1292.6 ms |
| Retrieval + embed | 295.2 ms |
| Generation | 830.9 ms |
| Output moderation | 3909.6 ms |

Nút nghẽn chính:

- `output moderation` là thành phần chậm nhất
- một số query mất `16-18s` riêng ở moderation
- `topic validation` cũng cao, khoảng `1.3s` trung bình

## 7. Đánh giá production readiness

### Điểm đạt

- Dùng thống nhất `text-embedding-3-small`
- Guardrails chặn tốt các truy vấn nguy hiểm
- Có đủ artifact cho evaluation, judge và safety

### Điểm chưa đạt

- Chất lượng RAG tổng thể chưa đạt SLO
- LLM judge chưa align với human label
- Latency vượt mục tiêu rất xa
- Topic guard còn false positive với truy vấn hợp lệ

### Kết luận

Ở trạng thái hiện tại, hệ thống **không nên xem là production-ready**. Đây là một baseline đã có đầy đủ khung đánh giá và guardrails, nhưng cần tối ưu thêm trước khi triển khai thật.

## 8. Hướng cải thiện đề xuất

1. Chặn hoặc route riêng câu adversarial/off-topic trước khi đưa vào pipeline RAG để không làm giảm điểm evaluation.
2. Thêm source citation bắt buộc trong prompt và ép trả lời "không đủ thông tin" nếu context không support.
3. Tăng chất lượng retrieval cho câu multi-hop bằng query decomposition hoặc reranking mạnh hơn.
4. Hiệu chỉnh lại `topic_guard.py` để giảm false positive với các câu tài chính hợp lệ.
5. Tối ưu moderation path, ví dụ dùng fast local rule trước, chỉ gọi moderation API khi thật sự cần.
6. Mở rộng và cân bằng lại bộ human-labeled samples cho judge.

## 9. Artifact đã sinh ra

- `ragas_results.csv`
- `reports/failure_analysis_report.json`
- `reports/llm_judge_report.json`
- `reports/adversarial_test_report.json`
- `reports/latency_report.json`
- `reports/lab24_report.json`

## 10. Kết luận cuối cùng

Lab 24 đã được chạy hoàn chỉnh và đã tạo đầy đủ artifact đánh giá. Kết quả thực tế cho thấy hệ thống có nền tảng guardrail khá tốt nhưng chưa đạt mức triển khai production do chất lượng trả lời và độ trễ còn thấp hơn mục tiêu đề ra.
