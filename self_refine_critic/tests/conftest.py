import os
import random

import matplotlib
import pandas as pd
import pytest

# Analysis scripts plot; never open windows during tests
os.environ.setdefault("MPLBACKEND", "Agg")
matplotlib.use("Agg")

WORDS = "the a model data plant energy light python code system process value function cell water".split()


def make_refine_data(n=80, signal=False, seed=1):
    """Synthetic refine_outputs rows shaped like the real pipeline's output.

    Sufficient answers (label 0) are copied unchanged into revised_answer, exactly as the
    batch script does, which is what made revised_answer leak the label. With signal=True,
    answers that need improvement are also shorter, giving the critic something real to learn.
    """
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        label = rng.randint(0, 1)
        k = rng.randint(8, 25) if (signal and label) else rng.randint(15, 60)
        original = " ".join(rng.choices(WORDS, k=k))
        revised = original if label == 0 else original + " " + " ".join(rng.choices(WORDS, k=20))
        rows.append({"prompt": f"q{i}", "original_answer": original, "feedback": "x",
                     "revised_answer": revised, "needs_improvement": label})
    return pd.DataFrame(rows)


@pytest.fixture
def refine_data():
    return make_refine_data
