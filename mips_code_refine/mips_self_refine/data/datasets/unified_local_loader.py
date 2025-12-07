import json
import os
from dataclasses import dataclass
from typing import List

from ...config import N_MBPP, N_GSM8K, N_BOOLQ


ROOT = os.path.dirname(os.path.abspath(__file__))
LOCAL_DIR = ROOT  # Use the directory where this file is located

MBPP_PATH  = os.path.join(LOCAL_DIR, "mbpp.jsonl")
GSM8K_PATH = os.path.join(LOCAL_DIR, "gsm8k.jsonl")
BOOLQ_PATH = os.path.join(LOCAL_DIR, "boolq.jsonl")


# ======================================================
# Dataclasses
# ======================================================

@dataclass
class MBPPItem:
    problem_id: str
    description: str
    signature: str
    test_code: str

    @property
    def prompt(self) -> str:
        desc = (self.description or "").strip()
        sig = (self.signature or "").strip()

        return (
            "Solve the following coding problem. Write ONLY Python code.\n\n"
            "Problem:\n"
            f"{desc}\n\n"
            "Signature:\n"
            f"{sig}\n"
        )


@dataclass
class GSM8KItem:
    problem_id: str
    question: str
    answer: str


@dataclass
class BoolQItem:
    problem_id: str
    question: str
    answer: str  # "yes"/"no"


@dataclass
class AllDatasets:
    coding: List[MBPPItem]
    math: List[GSM8KItem]
    boolq: List[BoolQItem]


# ======================================================
# Helper: Extract GSM8K final answer
# ======================================================

def _extract_gsm8k_numeric_answer(ans_text: str) -> str:
    """
    GSM8K format: rationale ending with "#### <number>"
    """
    import re
    m = re.search(r"####\s*([^\n]+)", ans_text)
    if not m:
        return ans_text.strip()
    return m.group(1).strip()


# ======================================================
# MBPP Loader (local)
# ======================================================

def load_mbpp_items(n: int) -> List[MBPPItem]:
    items: List[MBPPItem] = []

    with open(MBPP_PATH, "r") as f:
        for i, line in enumerate(f):
            if i >= n:
                break

            row = json.loads(line)

            # description from "text"
            description = row.get("text", "")

            # signature from first "def ..." in code
            signature = ""
            code = row.get("code", "")
            for ln in code.splitlines():
                stripped = ln.strip()
                if stripped.startswith("def "):
                    signature = stripped
                    break

            # test code
            test_list = row.get("test_list") or []
            if isinstance(test_list, str):
                test_code = test_list
            else:
                test_code = "\n".join(test_list)

            test_imports = row.get("test_setup_code") or ""
            test_code = (test_imports + "\n" + test_code).strip()

            items.append(
                MBPPItem(
                    problem_id=str(row.get("task_id", f"mbpp_{i}")),
                    description=description,
                    signature=signature,
                    test_code=test_code,
                )
            )

    return items


# ======================================================
# GSM8K Loader (local)
# ======================================================

def load_gsm8k_items(n: int) -> List[GSM8KItem]:
    items: List[GSM8KItem] = []

    with open(GSM8K_PATH, "r") as f:
        for i, line in enumerate(f):
            if i >= n:
                break

            row = json.loads(line)

            question = row["question"]
            answer = _extract_gsm8k_numeric_answer(row["answer"])

            items.append(
                GSM8KItem(
                    problem_id=f"gsm8k_{i}",
                    question=question,
                    answer=answer,
                )
            )

    return items


# ======================================================
# BoolQ Loader (local)
# ======================================================

def load_boolq_items(n: int) -> List[BoolQItem]:
    items: List[BoolQItem] = []

    with open(BOOLQ_PATH, "r") as f:
        for i, line in enumerate(f):
            if i >= n:
                break

            row = json.loads(line)

            question = row["question"]
            answer = "yes" if row.get("answer") is True else "no"

            items.append(
                BoolQItem(
                    problem_id=f"boolq_{i}",
                    question=question,
                    answer=answer,
                )
            )

    return items


# ======================================================
# Combined loader
# ======================================================

def load_all_local_datasets() -> AllDatasets:
    return AllDatasets(
        coding=load_mbpp_items(N_MBPP),
        math=load_gsm8k_items(N_GSM8K),
        boolq=load_boolq_items(N_BOOLQ),
    )
