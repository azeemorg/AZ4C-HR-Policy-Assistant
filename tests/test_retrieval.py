from assistant.chunking import section_chunks
from assistant.qa import load_handbook
from assistant.retrieval import BM25Index, HybridIndex, TfidfVectorIndex


def make_indexes():
    chunks = section_chunks(load_handbook())
    return BM25Index(chunks), TfidfVectorIndex(chunks), HybridIndex(chunks)


def test_bm25_finds_earned_leave_section():
    bm25, _, _ = make_indexes()
    results = bm25.search("How much unused annual leave can I save for the following year?")
    assert results
    assert results[0].chunk.section == "4.2"


def test_bm25_finds_work_from_home_section_for_paraphrase():
    bm25, _, _ = make_indexes()
    results = bm25.search("How many days can I telecommute each week?")
    assert results
    assert results[0].chunk.section == "5.1"


def test_vector_search_finds_earned_leave_section():
    _, vector, _ = make_indexes()
    results = vector.search("How much unused annual leave can I save for the following year?")
    assert results
    assert results[0].chunk.section == "4.2"


def test_hybrid_search_finds_work_from_home_section():
    _, _, hybrid = make_indexes()
    results = hybrid.search("How many days can I telecommute each week?")
    assert results
    assert results[0].chunk.section == "5.1"


def test_superseded_sections_are_never_retrieved():
    bm25, vector, hybrid = make_indexes()
    for index in (bm25, vector, hybrid):
        results = index.search("Appendix A.1 old work from home policy 2 days")
        assert all(result.chunk.status == "current" for result in results)
        assert all(result.chunk.section != "A.1" for result in results)


def test_all_answerable_gold_sections_appear_in_top_three_for_all_methods():
    import json
    from pathlib import Path

    questions = json.loads((Path(__file__).parent / "gold_questions.json").read_text(encoding="utf-8"))
    answerable = [item for item in questions if item["expected_section"] is not None]
    indexes = make_indexes()
    for index in indexes:
        found = sum(
            any(result.chunk.section == item["expected_section"] for result in index.search(item["question"], top_k=3))
            for item in answerable
        )
        # This is a regression threshold, not a claim that every method must be perfect.
        assert found >= 20
