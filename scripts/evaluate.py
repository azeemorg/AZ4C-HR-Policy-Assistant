"""Evaluate answer(question) against the labelled gold-question set."""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from assistant.qa import answer


def normalise(value: str) -> str:
    """Ignore spaces, punctuation and currency separators for fact checks."""
    return re.sub(r"[^a-z0-9]+", "", value.lower())


questions = json.loads((ROOT / "tests" / "gold_questions.json").read_text(encoding="utf-8"))
answerable = [item for item in questions if item["expected_section"] is not None]
unsupported = [item for item in questions if item["expected_section"] is None]
right_fact = 0
right_section = 0
correct_refusal = 0
false_refusal = 0
failures = []

for item in questions:
    result = answer(item["question"])
    answer_text = result.get("answer", "")
    clean_answer = normalise(answer_text)
    if item["expected_section"] is None:
        refused = "pleaseaskhr" in clean_answer
        correct_refusal += int(refused)
        if not refused:
            failures.append((item["id"], "should refuse", result))
        continue

    fact_ok = all(normalise(str(fact)) in clean_answer for fact in item["must_include"])
    section_ok = bool(
        result.get("section")
        and result["section"].startswith(item["expected_section"] + " ")
    )
    right_fact += int(fact_ok)
    right_section += int(section_ok)
    refused = "pleaseaskhr" in clean_answer
    false_refusal += int(refused)
    if not fact_ok or not section_ok or refused:
        failures.append((item["id"], "answerable question failed", result))

print(f"Questions: {len(questions)} ({len(answerable)} answerable, {len(unsupported)} unsupported)")
print(f"Right fact: {right_fact}/{len(answerable)} ({right_fact / len(answerable) * 100:.1f}%)")
print(f"Right section: {right_section}/{len(answerable)} ({right_section / len(answerable) * 100:.1f}%)")
print(f"Correct refusal: {correct_refusal}/{len(unsupported)} ({correct_refusal / len(unsupported) * 100:.1f}%)")
print(f"False refusal: {false_refusal}/{len(answerable)} ({false_refusal / len(answerable) * 100:.1f}%)")

if failures:
    print("\nFailures:")
    for question_id, reason, result in failures:
        print(f"- {question_id} ({reason}): {result}")
else:
    print("\nAll gold questions passed.")
