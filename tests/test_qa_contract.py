import json

import assistant.qa as qa


def test_supported_answer_is_returned_with_full_section(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "test-model")
    monkeypatch.setattr(
        qa,
        "chat",
        lambda *args, **kwargs: json.dumps({"answer": "The handbook provides earned leave each year.", "section": "4.2"}),
    )
    result = qa.answer("How many earned leave days do I get?")
    assert result == {
        "answer": "The handbook provides earned leave each year.",
        "section": "4.2 Earned leave",
    }


def test_unsupported_answer_has_no_section(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "test-model")
    monkeypatch.setattr(
        qa,
        "chat",
        lambda *args, **kwargs: json.dumps({"answer": "The handbook does not cover this. Please ask HR.", "section": None}),
    )
    result = qa.answer("Does the company reimburse gym membership?")
    assert result["section"] is None
    assert "please ask hr" in result["answer"].lower()


def test_unknown_section_fails_closed(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "test-model")
    monkeypatch.setattr(
        qa,
        "chat",
        lambda *args, **kwargs: json.dumps({"answer": "The policy provides an allowance.", "section": "99.9"}),
    )
    result = qa.answer("How many earned leave days do I get?")
    assert result == {"answer": qa.FALLBACK, "section": None}


def test_no_model_uses_conservative_extractive_fallback(monkeypatch):
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    result = qa.answer("How many earned leave days do I get?")
    assert result["section"] == "4.2 Earned leave"
    assert "earned leave" in result["answer"].lower()



def test_model_answer_with_unsupported_number_fails_closed(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "test-model")
    monkeypatch.setattr(
        qa,
        "chat",
        lambda *args, **kwargs: json.dumps({
            "answer": "Employees receive 99 earned leave days each year.",
            "section": "4.2 Earned leave",
        }),
    )
    result = qa.answer("How many earned leave days do I get?")
    assert result == {"answer": qa.FALLBACK, "section": None}


def test_empty_model_answer_fails_closed(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "test-model")
    monkeypatch.setattr(
        qa,
        "chat",
        lambda *args, **kwargs: json.dumps({"answer": "   ", "section": "4.2"}),
    )
    result = qa.answer("How many earned leave days do I get?")
    assert result == {"answer": qa.FALLBACK, "section": None}


def test_overlong_model_answer_fails_closed(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "test-model")
    monkeypatch.setattr(
        qa,
        "chat",
        lambda *args, **kwargs: json.dumps({"answer": "A" * 801, "section": "4.2"}),
    )
    result = qa.answer("How many earned leave days do I get?")
    assert result == {"answer": qa.FALLBACK, "section": None}


def test_supported_model_number_is_accepted(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "test-model")
    monkeypatch.setattr(
        qa,
        "chat",
        lambda *args, **kwargs: json.dumps({
            "answer": "Employees receive 24 earned leave days each year.",
            "section": "4.2 Earned leave",
        }),
    )
    result = qa.answer("How many earned leave days do I get?")
    assert result["answer"] == "Employees receive 24 earned leave days each year."
    assert result["section"] == "4.2 Earned leave"



def test_handbook_defined_travel_uplift_number_is_accepted(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "test-model")
    monkeypatch.setattr(
        qa,
        "chat",
        lambda *args, **kwargs: json.dumps({
            "answer": "For G2 travel to Bengaluru, the daily allowance is ₹900 and the hotel limit is ₹4,600 per night.",
            "section": "6.2 Travel allowances",
        }),
    )
    result = qa.answer("I am grade G2 and travelling to Bengaluru. What is my daily allowance and increased hotel limit per night?")
    assert result["answer"].startswith("For G2 travel")
    assert result["section"].startswith("6.2")
