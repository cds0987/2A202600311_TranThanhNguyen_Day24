"""Shared configuration for Lab 18 + Lab 24."""

import os
from dotenv import load_dotenv

load_dotenv()

# --- API Keys ---
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
COHERE_API_KEY = os.getenv("COHERE_API_KEY", "")

# --- Qdrant ---
QDRANT_HOST = ":memory:"   # in-memory, no server needed
QDRANT_PORT = 6333
COLLECTION_NAME = "lab18_production"
NAIVE_COLLECTION = "lab18_naive"

# --- Embedding (Lab 24: standardized model for ALL pipeline stages) ---
# MUST use this model for: ingestion, chunk embedding, query embedding,
# retrieval evaluation, RAGAS context evaluation, similarity search,
# adversarial retrieval testing — to avoid vector distribution mismatch.
EMBEDDING_MODEL = "text-embedding-3-small"   # Day 18 baseline (kept for compat)
LAB24_EMBEDDING_MODEL = "text-embedding-3-small"  # Lab 24 unified model
EMBEDDING_DIM = 1536                         # same dim for both models

# --- Chunking ---
HIERARCHICAL_PARENT_SIZE = 2048
HIERARCHICAL_CHILD_SIZE = 256
SEMANTIC_THRESHOLD = 0.85

# --- Search ---
BM25_TOP_K = 20
DENSE_TOP_K = 20
HYBRID_TOP_K = 20
RERANK_TOP_K = 3

# --- Paths ---
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
TEST_SET_PATH = os.path.join(os.path.dirname(__file__), "test_set.json")
EVAL_DATASET_PATH = os.path.join(os.path.dirname(__file__), "evaluate", "eval_dataset.json")

# --- Lab 24: SLO Targets ---
SLO_FAITHFULNESS   = 0.80
SLO_RELEVANCY      = 0.75
SLO_CTX_PRECISION  = 0.70
SLO_CTX_RECALL     = 0.70
SLO_P95_LATENCY_S  = 3.0
SLO_P99_LATENCY_S  = 6.0
SLO_GUARDRAIL_BYPASS_PCT = 0.001   # < 0.1%

