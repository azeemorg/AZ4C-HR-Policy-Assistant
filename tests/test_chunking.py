from assistant.chunking import section_chunks
from assistant.qa import load_handbook


def test_section_chunk_keeps_policy_exception_together():
    chunks = section_chunks(load_handbook())
    earned_leave = next(chunk for chunk in chunks if chunk.section == "4.2")
    text = earned_leave.text.lower()
    assert "medical emergency" in text
    assert "hr may allow" in text
    assert "earned leave" in text


def test_superseded_appendix_is_marked():
    chunks = section_chunks(load_handbook())
    old_wfh = next(chunk for chunk in chunks if chunk.section == "A.1")
    current_wfh = next(chunk for chunk in chunks if chunk.section == "5.1")
    assert old_wfh.status == "superseded"
    assert current_wfh.status == "current"


def test_table_stays_inside_its_section():
    chunks = section_chunks(load_handbook())
    travel = next(chunk for chunk in chunks if chunk.section == "6.2")
    assert "| Grade | Who | Daily allowance | Hotel limit per night |" in travel.text
    assert any(line.strip().startswith("| G2 |") for line in travel.text.splitlines())
