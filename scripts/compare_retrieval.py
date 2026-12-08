"""Compare BM25, sparse TF-IDF vector search, and hybrid RRF on gold questions."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from assistant.chunking import section_chunks
from assistant.qa import load_handbook
from assistant.retrieval import BM25Index, HybridIndex, TfidfVectorIndex
questions = json.loads((ROOT / "tests" / "gold_questions.json").read_text(encoding="utf-8"))
answerable = [item for item in questions if item["expected_section"] is not None]
chunks = section_chunks(load_handbook())
indexes = {
    "BM25": BM25Index(chunks),
    "TF-IDF vector": TfidfVectorIndex(chunks),
    "Hybrid RRF": HybridIndex(chunks),
}

print(f"Answerable questions: {len(answerable)}")
print(f"{'Method':<18} {'Recall@1':>10} {'Recall@3':>10} {'Recall@5':>10}")
print("-" * 52)
for name, index in indexes.items():
    scores = []
    for k in (1, 3, 5):
        hits = sum(
            any(result.chunk.section == item["expected_section"] for result in index.search(item["question"], top_k=k))
            for item in answerable
        )
        scores.append(f"{hits}/{len(answerable)} ({hits / len(answerable) * 100:.1f}%)")
    print(f"{name:<18} {scores[0]:>10} {scores[1]:>10} {scores[2]:>10}")
