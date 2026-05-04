"""
Generate test_set.json from the PDF documents using OpenAI.
Run once: python create_test_set.py
"""

import json, os, sys
from dotenv import load_dotenv

load_dotenv()

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.m1_chunking import load_documents, chunk_basic
from config import OPENAI_API_KEY


def generate_qa_pairs(text: str, source: str, n: int = 5) -> list[dict]:
    from openai import OpenAI
    client = OpenAI(api_key=OPENAI_API_KEY)

    prompt = (
        f"Dựa trên đoạn văn bản sau từ tài liệu '{source}', tạo {n} cặp câu hỏi - câu trả lời "
        f"bằng tiếng Việt. Câu hỏi phải cụ thể và câu trả lời phải trực tiếp lấy từ văn bản.\n\n"
        f"Văn bản:\n{text[:2000]}\n\n"
        f"Trả về JSON array:\n"
        f'[{{"question": "...", "ground_truth": "..."}}, ...]'
    )

    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "Tạo câu hỏi trả lời chính xác từ văn bản. Trả về JSON hợp lệ."},
                {"role": "user", "content": prompt},
            ],
            max_tokens=800,
            temperature=0.3,
        )
        raw = resp.choices[0].message.content.strip()
        start = raw.find("[")
        end = raw.rfind("]") + 1
        pairs = json.loads(raw[start:end])
        for p in pairs:
            p["source"] = source
        return pairs
    except Exception as e:
        print(f"  Error generating QA for {source}: {e}")
        return []


def main():
    print("Generating test set from PDFs...")
    docs = load_documents()
    print(f"  Loaded {len(docs)} documents")

    all_pairs = []
    for doc in docs:
        source = doc["metadata"]["source"]
        print(f"  Processing {source}...")
        # Use first ~3000 chars for each doc to keep cost low
        pairs = generate_qa_pairs(doc["text"][:3000], source, n=5)
        all_pairs.extend(pairs)
        print(f"    -> {len(pairs)} Q&A pairs")

    print(f"\nTotal: {len(all_pairs)} Q&A pairs")

    with open("test_set.json", "w", encoding="utf-8") as f:
        json.dump(all_pairs, f, ensure_ascii=False, indent=2)
    print("Saved to test_set.json")


if __name__ == "__main__":
    main()
