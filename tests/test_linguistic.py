import pytest

from interview_analysis.features.linguistic import answer_type, classify_question


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Okay. Did you feel lighter this time?", "closed"),
        ("How did you find it this time?", "open"),
        ("Can you describe what you saw?", "open"),
        ("So you mean you were above your body?", "confirmation"),
        ("It was quite strong, right?", "confirmation"),
        ("Was it stronger in the first part or in the second?", "alternative"),
        ("And nausea?", "other"),
    ],
)
def test_question_types(text, expected):
    is_question, qtype, _ = classify_question(text)
    assert is_question and qtype == expected


def test_statement_is_not_a_question():
    assert classify_question("Okay, thank you.")[0] is False


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Yes, definitely.", "yes"),
        ("Uh, no, not really.", "no"),
        ("Maybe a little bit.", "hedged"),
        ("It was like floating above the lake.", "descriptive"),
        ("Mm.", "backchannel"),
        ("What do you mean? The second part?", "clarification"),
    ],
)
def test_answer_types(text, expected):
    assert answer_type(text) == expected
