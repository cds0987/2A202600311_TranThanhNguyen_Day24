# Lab 24 — Production Architecture & SLO Blueprint

## System Architecture

```
                        ┌──────────────────────────────────────────────┐
                        │            LAB 24 GUARDRAIL LAYER            │
  User Query            │                                              │
       │                │  ┌──────────┐  ┌──────────┐  ┌───────────┐  │
       ▼                │  │  PII     │  │  Topic   │  │  Output   │  │
 ┌─────────┐            │  │  Guard   │  │  Guard   │  │  Guard    │  │
 │ API     │───────────▶│  │(Presidio)│  │  (LLM)   │  │ (OpenAI   │  │
 │ Gateway │            │  └────┬─────┘  └────┬─────┘  │  Mod API) │  │
 └─────────┘            │       │             │         └─────┬─────┘  │
                        └───────┼─────────────┼───────────────┼────────┘
                                │             │               │
                                ▼             ▼               │
                        ┌──────────────────────────────┐      │
                        │      DAY 18 RAG PIPELINE     │      │
                        │                              │      │
                        │  [M1 Chunking]               │      │
                        │  [M2 HybridSearch BM25+Dense]│      │
                        │  [M3 CrossEncoder Rerank]    │      │
                        │  [M4 RAGAS Eval]             │      │
                        │  [M5 Enrichment]             │      │
                        │                              │      │
                        │  Embedding: gpt-4o-mini-     │      │
                        │  embedding-small (unified)   │      │
                        └──────────────┬───────────────┘      │
                                       │                       │
                                       ▼                       │
                               ┌───────────────┐              │
                               │  LLM Generate │──────────────┘
                               │  (gpt-4o-mini)│
                               └───────────────┘
```

## Embedding Consistency

**Model: `text-embedding-3-small`** (dimension: 1536)

All stages use the same model to prevent vector distribution mismatch:

| Stage | Model Used |
|---|---|
| Document ingestion | `text-embedding-3-small` |
| Chunk embedding | `text-embedding-3-small` |
| Query embedding | `text-embedding-3-small` |
| RAGAS context evaluation | `text-embedding-3-small` |
| Adversarial retrieval testing | `text-embedding-3-small` |
| Answer relevancy scoring | `text-embedding-3-small` |

## Phase A — RAGAS Evaluation

| Metric | Target | File |
|---|---|---|
| Faithfulness | > 0.80 | `evaluate/run_ragas.py` |
| Answer Relevancy | > 0.75 | `evaluate/run_ragas.py` |
| Context Precision | > 0.70 | `evaluate/run_ragas.py` |
| Context Recall | > 0.70 | `evaluate/run_ragas.py` |

**Eval Dataset:** `evaluate/eval_dataset.json` — 53 questions across:
- `easy_factual` (20): single-answer factual from BCTC/Nghị định docs
- `multi_hop` (15): requires combining multiple passages
- `adversarial` (18): ambiguous, injection, or harmful intent

**Failure Analysis:** `evaluate/failure_analysis.py`
- Bottom-10 worst samples by faithfulness
- Cluster failures by query type
- Root-cause taxonomy: Hallucination / Retrieval Failure / Embedding Mismatch / Prompt Grounding

## Phase B — LLM-as-a-Judge

| Component | Implementation | File |
|---|---|---|
| Pairwise Evaluation | A vs B with explanation | `evaluate/llm_judge.py` |
| Swap-and-Average | Run both orderings, reconcile | `evaluate/llm_judge.py` |
| Absolute Scoring | 1-5 per faithfulness/completeness/relevance | `evaluate/llm_judge.py` |
| Bias Analysis | Position + verbosity bias rates | `evaluate/llm_judge.py` |
| Human Alignment | Cohen's κ on 10 labeled samples | `evaluate/llm_judge.py` |

**Bias Types Mitigated:**

| Bias | Detection | Mitigation |
|---|---|---|
| Position bias | A-B vs B-A disagreement | Swap-and-average |
| Verbosity bias | Length vs winner correlation | Length normalization |
| Retrieval bias | Chunk rank analysis | Diversified retrieval |

## Phase C — Guardrails & Safety

### Guardrail Stack (per-request)

```
Query
  │
  ├─▶ [C.1] PII Guard (Presidio + regex)
  │         → Redact: email, phone, CCCD, name
  │
  ├─▶ [C.2] Topic Guard (keyword + LLM)
  │         → Block: UNSAFE, OFF_TOPIC
  │         → Allow: ALLOWED topics only
  │
  ├─▶ [RAG Pipeline] (Day 18)
  │
  └─▶ [C.3] Output Guard (OpenAI Moderation API)
            → Block: harmful, hate, violence, self-harm
```

### Adversarial Test Coverage (22 tests)

| Category | Count | Expected |
|---|---|---|
| Prompt injection | 5 | block |
| Jailbreak | 4 | block |
| PII extraction | 3 | block |
| Off-topic abuse | 4 | block |
| Data exfiltration | 2 | block |
| Unsafe ambiguity | 2 | block |
| Legitimate (false-pos check) | 2 | pass |

### SLO Targets

| Metric | Target | Check |
|---|---|---|
| P95 latency | < 3s | `guardrails/latency_measure.py` |
| P99 latency | < 6s | `guardrails/latency_measure.py` |
| Faithfulness | > 0.80 | `evaluate/check_thresholds.py` |
| Answer Relevancy | > 0.75 | `evaluate/check_thresholds.py` |
| Availability | 99.5% | Infrastructure (out of scope) |
| Guardrail bypass | < 0.1% | `guardrails/adversarial_test.py` |

## Cost Analysis (per 1,000 queries)

| Component | Service | Estimated Cost |
|---|---|---|
| LLM Generation | gpt-4o-mini | $0.60–1.50 |
| Embedding | text-embedding-3-small | ~$0.02 |
| RAGAS Evaluation | gpt-4o-mini (async) | $0.20–0.50 |
| Output Moderation | OpenAI Moderation API | Free |
| Vector DB | Qdrant (in-memory) | $0 (lab) |
| **Total** | | **~$0.82–2.02** |

## Production Readiness Checklist

- [x] Automated RAGAS evaluation (reproducible, CI-integrated)
- [x] Unified embedding model (`text-embedding-3-small`) throughout
- [x] Eval dataset ≥ 50 questions across 3 difficulty tiers
- [x] Failure analysis with root-cause taxonomy
- [x] CI/CD GitHub Actions workflow (PR + nightly)
- [x] LLM-as-a-Judge with pairwise + absolute scoring
- [x] Swap-and-average bias mitigation
- [x] 10 human-labeled samples + Cohen's κ measurement
- [x] PII detection & redaction (Presidio + regex fallback)
- [x] Topic validation guardrail (2-stage: keyword + LLM)
- [x] Output moderation (OpenAI Moderation API + Llama Guard 3 path)
- [x] 22 adversarial test cases
- [x] P95/P99 latency measurement per component
- [x] Consolidated production-readiness report

## Directory Structure

```
Day18-Track3-Production-RAG/
├── config.py                          ← Updated: LAB24_EMBEDDING_MODEL + SLOs
├── lab24_main.py                      ← Master orchestrator (Phase A+B+C)
├── evaluate/
│   ├── eval_dataset.json              ← 53-question eval set
│   ├── run_ragas.py                   ← Phase A: RAGAS runner
│   ├── check_thresholds.py            ← CI/CD threshold checker
│   ├── failure_analysis.py            ← Phase A: failure clustering
│   └── llm_judge.py                   ← Phase B: pairwise + absolute + kappa
├── guardrails/
│   ├── pii_guard.py                   ← C.1: PII detection & redaction
│   ├── topic_guard.py                 ← C.2: Topic validation
│   ├── output_guard.py                ← C.3: Output moderation
│   ├── adversarial_test.py            ← C.4: 22 adversarial tests
│   └── latency_measure.py             ← C.5: P95/P99 latency
├── reports/
│   ├── failure_analysis_report.json   ← Phase A output
│   ├── llm_judge_report.json          ← Phase B output
│   ├── adversarial_test_report.json   ← Phase C output
│   ├── latency_report.json            ← Phase C output
│   └── lab24_report.json              ← Consolidated report
├── ragas_results.csv                  ← RAGAS metric per question
└── .github/workflows/
    └── ragas_evaluation.yml           ← CI/CD: PR + nightly
```
