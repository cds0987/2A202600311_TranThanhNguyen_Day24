"""
Module 1: Advanced Chunking Strategies
=======================================
Implement semantic, hierarchical, và structure-aware chunking.
So sánh với basic chunking (baseline) để thấy improvement.

Test: pytest tests/test_m1.py
"""

import os, sys, glob, re
from dataclasses import dataclass, field

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (DATA_DIR, HIERARCHICAL_PARENT_SIZE, HIERARCHICAL_CHILD_SIZE,
                    SEMANTIC_THRESHOLD)


@dataclass
class Chunk:
    text: str
    metadata: dict = field(default_factory=dict)
    parent_id: str | None = None


def _load_pdf(fp: str) -> str:
    """Extract text from a PDF file using pdfplumber."""
    import pdfplumber
    pages = []
    with pdfplumber.open(fp) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                pages.append(text)
    return "\n\n".join(pages)


def load_documents(data_dir: str = DATA_DIR) -> list[dict]:
    """Load all markdown/text/PDF files from data/."""
    docs = []
    for fp in sorted(glob.glob(os.path.join(data_dir, "*.md"))):
        with open(fp, encoding="utf-8") as f:
            docs.append({"text": f.read(), "metadata": {"source": os.path.basename(fp)}})
    for fp in sorted(glob.glob(os.path.join(data_dir, "*.pdf"))):
        text = _load_pdf(fp)
        if text.strip():
            docs.append({"text": text, "metadata": {"source": os.path.basename(fp)}})
    return docs


# ─── Baseline: Basic Chunking (để so sánh) ──────────────


def chunk_basic(text: str, chunk_size: int = 500, metadata: dict | None = None) -> list[Chunk]:
    """Basic chunking: split theo paragraph (\\n\\n). Baseline."""
    metadata = metadata or {}
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = []
    current = ""
    for i, para in enumerate(paragraphs):
        if len(current) + len(para) > chunk_size and current:
            chunks.append(Chunk(text=current.strip(), metadata={**metadata, "chunk_index": len(chunks)}))
            current = ""
        current += para + "\n\n"
    if current.strip():
        chunks.append(Chunk(text=current.strip(), metadata={**metadata, "chunk_index": len(chunks)}))
    return chunks


# ─── Strategy 1: Semantic Chunking ───────────────────────


def chunk_semantic(text: str, threshold: float = SEMANTIC_THRESHOLD,
                   metadata: dict | None = None) -> list[Chunk]:
    """Split text by sentence similarity — nhóm câu cùng chủ đề."""
    metadata = metadata or {}
    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+|\n\n', text) if s.strip()]
    if not sentences:
        return []

    try:
        from openai import OpenAI
        import numpy as np
        client = OpenAI()
        resp = client.embeddings.create(model="text-embedding-3-small", input=sentences)
        embeddings = np.array([d.embedding for d in resp.data])

        def cosine_sim(a, b):
            return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)

        chunks = []
        current_group = [sentences[0]]
        for i in range(1, len(sentences)):
            sim = cosine_sim(embeddings[i - 1], embeddings[i])
            if sim < threshold:
                chunks.append(Chunk(
                    text=" ".join(current_group),
                    metadata={**metadata, "chunk_index": len(chunks), "strategy": "semantic"}
                ))
                current_group = []
            current_group.append(sentences[i])
        if current_group:
            chunks.append(Chunk(
                text=" ".join(current_group),
                metadata={**metadata, "chunk_index": len(chunks), "strategy": "semantic"}
            ))
        return chunks
    except Exception:
        # fallback to basic if OpenAI unavailable
        return chunk_basic(text, metadata=metadata)


# ─── Strategy 2: Hierarchical Chunking ──────────────────


def chunk_hierarchical(text: str, parent_size: int = HIERARCHICAL_PARENT_SIZE,
                       child_size: int = HIERARCHICAL_CHILD_SIZE,
                       metadata: dict | None = None) -> tuple[list[Chunk], list[Chunk]]:
    """Parent-child hierarchy: retrieve child (precision) → return parent (context)."""
    metadata = metadata or {}
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

    # Build parents by accumulating paragraphs up to parent_size
    parents = []
    current = ""
    p_index = 0
    for para in paragraphs:
        if len(current) + len(para) > parent_size and current:
            pid = f"parent_{p_index}"
            parents.append(Chunk(
                text=current.strip(),
                metadata={**metadata, "chunk_type": "parent", "parent_id": pid},
                parent_id=pid,
            ))
            current = ""
            p_index += 1
        current += para + "\n\n"
    if current.strip():
        pid = f"parent_{p_index}"
        parents.append(Chunk(
            text=current.strip(),
            metadata={**metadata, "chunk_type": "parent", "parent_id": pid},
            parent_id=pid,
        ))

    # Build children from each parent using sliding window
    children = []
    c_index = 0
    for parent in parents:
        pid = parent.parent_id
        ptext = parent.text
        start = 0
        while start < len(ptext):
            end = start + child_size
            child_text = ptext[start:end].strip()
            if child_text:
                children.append(Chunk(
                    text=child_text,
                    metadata={**metadata, "chunk_type": "child", "chunk_index": c_index},
                    parent_id=pid,
                ))
                c_index += 1
            start += child_size  # no overlap for simplicity

    return parents, children


# ─── Strategy 3: Structure-Aware Chunking ────────────────


def chunk_structure_aware(text: str, metadata: dict | None = None) -> list[Chunk]:
    """Parse markdown headers → chunk theo logical structure."""
    metadata = metadata or {}
    sections = re.split(r'(^#{1,3}\s+.+$)', text, flags=re.MULTILINE)

    chunks = []
    current_header = ""
    current_content = ""
    for part in sections:
        if re.match(r'^#{1,3}\s+', part):
            if current_content.strip():
                chunks.append(Chunk(
                    text=f"{current_header}\n{current_content}".strip(),
                    metadata={**metadata, "section": current_header, "strategy": "structure",
                               "chunk_index": len(chunks)}
                ))
            current_header = part.strip()
            current_content = ""
        else:
            current_content += part

    if current_content.strip():
        chunks.append(Chunk(
            text=f"{current_header}\n{current_content}".strip(),
            metadata={**metadata, "section": current_header, "strategy": "structure",
                       "chunk_index": len(chunks)}
        ))
    return chunks


# ─── A/B Test: Compare All Strategies ────────────────────


def compare_strategies(documents: list[dict]) -> dict:
    """Run all strategies on documents and compare."""
    results = {}
    for strategy_name, fn in [
        ("basic", lambda d: chunk_basic(d["text"], metadata=d["metadata"])),
        ("hierarchical", lambda d: chunk_hierarchical(d["text"], metadata=d["metadata"])[1]),
        ("structure", lambda d: chunk_structure_aware(d["text"], metadata=d["metadata"])),
    ]:
        all_chunks = []
        for doc in documents:
            all_chunks.extend(fn(doc))
        if all_chunks:
            lengths = [len(c.text) for c in all_chunks]
            results[strategy_name] = {
                "num_chunks": len(all_chunks),
                "avg_len": int(sum(lengths) / len(lengths)),
                "min_len": min(lengths),
                "max_len": max(lengths),
            }
    return results


if __name__ == "__main__":
    docs = load_documents()
    print(f"Loaded {len(docs)} documents")
    results = compare_strategies(docs)
    for name, stats in results.items():
        print(f"  {name}: {stats}")
