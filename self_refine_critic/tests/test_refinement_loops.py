import contextlib
import io

import pandas as pd

import src.core.refinement.batch_self_refine as batch
import src.core.refinement.test_with_critic as critic_loop
from src.utils.gemini import QuotaExhaustedError


class AlwaysNeedsImprovementUntilRevised:
    """Fake critic: a draft needs improvement, a revision is sufficient."""

    def predict(self, answer):
        return {"needs_improvement": not answer.startswith("revised")}


def fake_gemini(budget):
    """Fake call_gemini that answers by prompt type and runs out of quota after `budget` calls."""
    calls = {"n": 0}

    def call(prompt):
        calls["n"] += 1
        if calls["n"] > budget:
            raise QuotaExhaustedError("fake quota exhausted")
        if "reviewer" in prompt:
            return "Minor issues.\nSCORE: 8/10" if "revised" in prompt else "Gaps.\nSCORE: 5/10"
        if prompt.startswith("Answer the following question"):
            return "draft answer"
        return "revised answer"
    return call, calls


def test_critic_loop_stops_on_quota_and_resumes_without_repeating(tmp_path, monkeypatch):
    prompts = tmp_path / "test_prompts.csv"
    pd.DataFrame({"prompt": [f"question {i}" for i in range(4)]}).to_csv(prompts, index=False)
    monkeypatch.setattr(critic_loop, "TEST_PROMPTS_FILE", prompts)
    monkeypatch.setattr(critic_loop, "TEST_OUTPUTS_FILE", tmp_path / "out.csv")
    monkeypatch.setattr(critic_loop, "exclude_training_prompts", lambda p: p)
    monkeypatch.setattr(critic_loop, "get_critic", lambda: AlwaysNeedsImprovementUntilRevised())
    monkeypatch.setattr(critic_loop.time, "sleep", lambda s: None)

    # Each prompt takes 4 calls: draft, score, revision, score. Day 1 has budget for 2 prompts.
    call, calls = fake_gemini(budget=9)
    monkeypatch.setattr(critic_loop, "call_gemini", call)
    with contextlib.redirect_stdout(io.StringIO()):
        critic_loop.main()
    day1 = pd.read_csv(tmp_path / "out.csv")
    assert day1["prompt"].nunique() == 2

    call, calls = fake_gemini(budget=100)
    monkeypatch.setattr(critic_loop, "call_gemini", call)
    with contextlib.redirect_stdout(io.StringIO()):
        critic_loop.main()
    day2 = pd.read_csv(tmp_path / "out.csv")
    assert calls["n"] == 8                       # only the 2 remaining prompts were run
    assert day2["prompt"].nunique() == 4 and not day2.duplicated().any()
    first = day2[day2["iteration"] == 1]
    assert (first["answer_score"] == 5).all()    # scored before and after each revision
    assert (day2[day2["feedback"].str.contains("needs")]["revised_score"] == 8).all()


def test_training_prompts_are_excluded_from_tests(tmp_path):
    training = tmp_path / "refine.csv"
    pd.DataFrame({"prompt": ["What is Git?", "Define ecosystem."]}).to_csv(training, index=False)
    kept = critic_loop.exclude_training_prompts(
        ["what is  git?", "Explain DNS.", "Define ecosystem."], training_file=training)
    assert kept == ["Explain DNS."]


def test_batch_revises_and_scores_only_weak_drafts(tmp_path, monkeypatch):
    prompts = tmp_path / "prompts.csv"
    pd.DataFrame({"prompt": ["weak question", "strong question"]}).to_csv(prompts, index=False)
    monkeypatch.setattr(batch, "PROMPTS_FILE", prompts)
    monkeypatch.setattr(batch, "LOGS_DIR", tmp_path)
    monkeypatch.setattr(batch, "CHECKPOINT_PATH", tmp_path / "checkpoint.csv")
    monkeypatch.setattr(batch.time, "sleep", lambda s: None)

    def call(prompt):
        if "reviewer" in prompt:
            if "revised" in prompt:
                return "SCORE: 9/10"
            return "SCORE: 5/10" if "weak" in prompt else "SCORE: 9/10"
        if prompt.startswith("Answer the following question"):
            return "draft answer"
        return "revised answer"
    monkeypatch.setattr(batch, "call_gemini", call)

    with contextlib.redirect_stdout(io.StringIO()):
        batch.process_all_prompts(checkpoint_interval=1)
    out = pd.read_csv(next(tmp_path.glob("refine_outputs_*.csv")), quoting=1).set_index("prompt")
    assert out.loc["weak question", ["needs_improvement", "score", "revised_score"]].tolist() == [1, 5, 9]
    assert out.loc["strong question", "revised_answer"] == "draft answer"   # copied unchanged
    assert out.loc["strong question", ["needs_improvement", "score", "revised_score"]].tolist() == [0, 9, 9]
    assert not (tmp_path / "checkpoint.csv").exists()
