import re

# Answers scoring at or below this are labelled NEEDS IMPROVEMENT. Tune this (not the
# prompt wording) if labels come out lopsided; batch runs save the raw score for that.
NEEDS_IMPROVEMENT_MAX_SCORE = 7

# Appended to critique prompts so the score can be parsed reliably instead of
# guessed from free text.
SCORE_INSTRUCTION = "End your response with exactly one final line in the form 'SCORE: N/10'."


def build_draft_prompt(question):
    """Prompt for the first draft that the refinement loop then improves.

    Drafts are kept short on purpose: unconstrained answers from current models are long
    and almost uniformly good (scored 8-9/10), which leaves nothing for refinement to fix
    and no weak examples for the critic to learn from.
    """
    return (
        "Answer the following question in 3-5 sentences. Write a quick first draft; "
        "do not use headings or bullet points.\n\n"
        f"Question: {question}"
    )


def build_critique_prompt(question, answer):
    """Critique prompt that rates the answer 1-10 against a fixed rubric.

    Earlier pass/fail prompts flipped all answers to one label with small wording
    changes (strict: every answer failed on nitpicks; lenient: every answer passed),
    leaving the critic only one class to learn from. A score plus a threshold can be
    tuned without rewording the prompt.
    """
    return (
        "You are a careful, critical reviewer. Evaluate the answer below.\n\n"
        f"Question: {question}\n"
        f"Answer: {answer}\n\n"
        "Check for each of the following:\n"
        "1. Factual errors, or claims that are imprecise or misleading\n"
        "2. Important aspects of the question that are missing or only briefly covered\n"
        "3. A missing concrete example where one would make the answer clearer\n"
        "4. Unclear, poorly organized, or unnecessarily verbose explanation\n\n"
        "List the specific issues you find, then rate the answer using this rubric:\n"
        "9-10: accurate and complete; any remaining issues are trivial nitpicks\n"
        "7-8: accurate and mostly complete, with minor gaps or imprecision\n"
        "5-6: noticeable gaps, imprecision, or clarity problems a reader would notice\n"
        "3-4: a factual error or an important part of the question missing\n"
        "1-2: mostly wrong, off-topic, or unhelpful\n"
        "Use the full range and do not inflate the score.\n"
        f"{SCORE_INSTRUCTION}"
    )


_SCORE_RE = re.compile(r"SCORE:\s*\**\s*(\d+(?:\.\d+)?)\s*(?:/\s*10)?", re.IGNORECASE)


def parse_score(feedback):
    """Return the 1-10 score from the last SCORE line, or None if there isn't one."""
    if not isinstance(feedback, str):
        return None
    scores = _SCORE_RE.findall(feedback)
    return float(scores[-1]) if scores else None


_VERDICT_RE = re.compile(r"VERDICT:\s*(SUFFICIENT|NEEDS\s+IMPROVEMENT)", re.IGNORECASE)

# Fallback phrases, only trusted when not negated (e.g. "not complete and accurate",
# "unsatisfactory").
_POSITIVE_PHRASES = [
    "good answer",
    "complete and accurate",
    "no improvement needed",
    "well answered",
    "satisfactory",
    "excellent",
    "correct and complete",
    "fully answered",
    "no issues",
    "no problems",
]
_NEGATION_RE = re.compile(r"\b(not|isn't|is not|un|no longer|hardly|far from|lacks?)\W*$")


def _has_unnegated_phrase(text, phrase):
    for match in re.finditer(r"(?<![a-z])" + re.escape(phrase) + r"(?![a-z])", text):
        preceding = text[max(0, match.start() - 20):match.start()]
        if not _NEGATION_RE.search(preceding):
            return True
    return False


def feedback_says_sufficient(feedback):
    """Return True if critique feedback judges the answer sufficient.

    Uses the SCORE line when present (sufficient above NEEDS_IMPROVEMENT_MAX_SCORE).
    Older feedback without a score falls back to its VERDICT line (the last one
    wins), then to positive phrases that are not negated.
    """
    if not isinstance(feedback, str):
        return False
    score = parse_score(feedback)
    if score is not None:
        return score > NEEDS_IMPROVEMENT_MAX_SCORE
    verdicts = _VERDICT_RE.findall(feedback)
    if verdicts:
        return verdicts[-1].upper() == "SUFFICIENT"
    text = feedback.lower()
    return any(_has_unnegated_phrase(text, phrase) for phrase in _POSITIVE_PHRASES)
