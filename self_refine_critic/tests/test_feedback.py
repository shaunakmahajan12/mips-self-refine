import pytest

from src.utils.feedback import (
    NEEDS_IMPROVEMENT_MAX_SCORE,
    build_critique_prompt,
    build_draft_prompt,
    feedback_says_sufficient,
    parse_score,
)


@pytest.mark.parametrize("feedback, score", [
    ("Issues...\nSCORE: 8/10", 8.0),
    ("x\n**SCORE: 7/10**", 7.0),
    ("**SCORE:** 9/10", 9.0),
    ("SCORE: 9 / 10", 9.0),
    ("SCORE: 6.5/10", 6.5),
    ("score: 4/10", 4.0),
    ("SCORE: 3/10 at first... final SCORE: 9/10", 9.0),  # the last score wins
    ("no score here", None),
    (None, None),
])
def test_parse_score(feedback, score):
    assert parse_score(feedback) == score


def test_threshold_is_inclusive():
    assert not feedback_says_sufficient(f"SCORE: {NEEDS_IMPROVEMENT_MAX_SCORE}/10")
    assert feedback_says_sufficient(f"SCORE: {NEEDS_IMPROVEMENT_MAX_SCORE + 1}/10")


@pytest.mark.parametrize("feedback, sufficient", [
    ("old style\nVERDICT: SUFFICIENT", True),
    ("old style\nVERDICT: NEEDS IMPROVEMENT", False),
    ("The answer is complete and accurate.", True),
    ("The answer is not complete and accurate.", False),
    ("This is unsatisfactory.", False),
    ("", False),
    (None, False),
])
def test_feedback_without_score_falls_back(feedback, sufficient):
    assert feedback_says_sufficient(feedback) is sufficient


def test_prompts_include_inputs_and_format_instructions():
    draft = build_draft_prompt("What is Git?")
    assert "What is Git?" in draft and "3-5 sentences" in draft
    critique = build_critique_prompt("What is Git?", "A version control system.")
    assert "A version control system." in critique and "SCORE: N/10" in critique
