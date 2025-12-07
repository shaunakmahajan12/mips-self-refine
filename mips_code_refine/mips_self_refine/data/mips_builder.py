# mips_self_refine/data/mips_builder.py

from dataclasses import dataclass
from typing import List

from .datasets.unified_local_loader import load_all_local_datasets


@dataclass
class ReasonerExample:
    """
    Unified container for one problem across datasets.

    category:
      - 'mbpp'  -> coding problem
      - 'gsm8k' -> math word problem
      - 'boolq' -> yes/no question
    """
    problem_id: str
    category: str
    prompt: str
    gold_answer: str


def build_reasoner_training_pairs() -> List[ReasonerExample]:
    """
    Build a flat list of examples from the local MBPP / GSM8K / BoolQ JSONL files.

    For MBPP, there isn't a single 'gold answer' string (the truth is in test_code),
    so we leave gold_answer empty. For GSM8K and BoolQ we use their final answers.
    """
    datasets = load_all_local_datasets()
    examples: List[ReasonerExample] = []

    # MBPP (coding)
    for item in datasets.coding:
        examples.append(
            ReasonerExample(
                problem_id=str(item.problem_id),
                category="mbpp",
                prompt=item.description,
                gold_answer="",  # tests live in test_code, not here
            )
        )

    # GSM8K (math)
    for item in datasets.math:
        examples.append(
            ReasonerExample(
                problem_id=str(item.problem_id),
                category="gsm8k",
                prompt=item.question,
                gold_answer=item.answer,
            )
        )

    # BoolQ (yes/no)
    for item in datasets.boolq:
        examples.append(
            ReasonerExample(
                problem_id=str(item.problem_id),
                category="boolq",
                prompt=item.question,
                gold_answer=item.answer,
            )
        )

    return examples
