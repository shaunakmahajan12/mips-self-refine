import pytest

from src.core.critics.advanced_critic import AdvancedCritic
from analysis.analyze_results import categorize_questions


@pytest.mark.parametrize("prompt, question_type", [
    ("Show the output of ls", "factual"),         # "how" inside "show" used to match
    ("How does DNS work?", "process"),
    ("What causes rain?", "explanation"),          # plural of "cause"
    ("Explain the canvas element", "definition"),
    ("Draw a canvas", "factual"),                  # "vs" inside "canvas" used to match
    ("Compare TCP and UDP", "comparison"),
])
def test_question_types_use_whole_words(prompt, question_type):
    assert AdvancedCritic()._classify_question_type(prompt) == question_type


def test_answer_type_matches_plurals_only():
    critic = AdvancedCritic()
    assert critic._classify_answer_type("Follow these steps to install it.") == "procedural"
    assert critic._classify_answer_type("It is authentic and short.") == "concise"


def test_detailed_feedback_shape():
    feedback = AdvancedCritic().generate_detailed_feedback(
        "How does photosynthesis work?", "Plants make food. First light is absorbed, then sugar is made.")
    assert 0 <= feedback["overall_score"] <= 1
    assert isinstance(feedback["needs_improvement"], bool)
    assert set(feedback["categories"]) == {"clarity", "completeness", "structure", "alignment"}


def test_categorize_questions_uses_whole_words():
    assert categorize_questions(["Show me a list", "How do magnets work?", "Who wrote Hamlet?"]) == \
        ["other", "how", "factual"]
