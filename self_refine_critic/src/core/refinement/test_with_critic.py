import argparse
import time
from functools import lru_cache

import pandas as pd

from ...utils.config import (
    TEST_PROMPTS_FILE,
    TEST_OUTPUTS_FILE,
    REFINE_OUTPUTS_FILE,
    LOGS_DIR,
    MODELS_DIR,
)
from ...utils.gemini import call_gemini, QuotaExhaustedError
from ...utils.feedback import build_draft_prompt, build_critique_prompt, parse_score

@lru_cache(maxsize=1)
def get_critic():
    """Load the improved SVM critic on first use (not at import time)."""
    from ..critics.improved_svm_critic import ImprovedSVMCritic
    return ImprovedSVMCritic.load_model(MODELS_DIR)

def score_answer(prompt, answer):
    """1-10 Gemini rubric score, the same one used to label the training data."""
    return parse_score(call_gemini(build_critique_prompt(prompt, answer)))

# Core refine loop with external critic
def self_refine_with_external_critic(prompt: str, max_passes: int = 3) -> list[dict]:
    critic = get_critic()
    history = []
    current_answer = call_gemini(build_draft_prompt(prompt))
    # Gemini scores are only used to measure the loop; the critic alone decides when to stop
    current_score = score_answer(prompt, current_answer)

    for i in range(1, max_passes + 1):
        # Use external critic
        result = critic.predict(current_answer)
        if not result["needs_improvement"]:
            print(f"✅ Critic judged answer sufficient at pass {i}.")
            history.append({
                "iteration": i,
                "prompt": prompt,
                "answer": current_answer,
                "feedback": "Critic: Answer is sufficient.",
                "revised": current_answer,
                "answer_score": current_score,
                "revised_score": current_score,
            })
            break

        # Otherwise, ask Gemini to revise
        refinement_prompt = (
            f"Question: {prompt}\n"
            f"Previous Answer: {current_answer}\n"
            "Revise and improve the answer without additional commentary. Keep it focused: "
            "at most 8 sentences, no headings or bullet points."
        )
        revised_answer = call_gemini(refinement_prompt)
        revised_score = score_answer(prompt, revised_answer)

        history.append({
            "iteration": i,
            "prompt": prompt,
            "answer": current_answer,
            "feedback": "Critic: Answer needs improvement.",
            "revised": revised_answer,
            "answer_score": current_score,
            "revised_score": revised_score,
        })

        current_answer, current_score = revised_answer, revised_score

    return history


def _normalize(prompt):
    return " ".join(str(prompt).lower().split())


def exclude_training_prompts(test_prompts, training_file=REFINE_OUTPUTS_FILE):
    """Drop test prompts the critic was trained on, so the test measures unseen questions."""
    if not training_file.exists() or training_file.stat().st_size <= 1:
        return test_prompts
    seen = {_normalize(p) for p in pd.read_csv(training_file, quoting=1)['prompt']}
    kept = [p for p in test_prompts if _normalize(p) not in seen]
    if len(kept) < len(test_prompts):
        print(f"ℹ️  Skipping {len(test_prompts) - len(kept)} test prompt(s) that appear in the training data")
    return kept


RESULT_COLUMNS = ["iteration", "prompt", "answer", "feedback", "revised", "answer_score", "revised_score"]


def save_results(rows):
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=RESULT_COLUMNS).to_csv(TEST_OUTPUTS_FILE, index=False)


def main(limit=None, resume=True):
    """Run external critic refinement on test prompts.

    Args:
        limit: Optional cap on number of test prompts to process
        resume: Skip prompts already in TEST_OUTPUTS_FILE instead of starting over
    """
    # 🔍 Testing on prompts from CSV file
    test_prompts = exclude_training_prompts(pd.read_csv(TEST_PROMPTS_FILE)['prompt'].tolist())
    if limit is not None:
        test_prompts = test_prompts[:int(limit)]

    all_results = []
    if resume and TEST_OUTPUTS_FILE.exists() and TEST_OUTPUTS_FILE.stat().st_size > 1:
        all_results = pd.read_csv(TEST_OUTPUTS_FILE).to_dict('records')
    done_prompts = {row["prompt"] for row in all_results}
    pending = [p for p in test_prompts if p not in done_prompts]
    if done_prompts:
        print(f"↩️  Resuming: {len(test_prompts) - len(pending)}/{len(test_prompts)} prompts already done")

    for i, prompt in enumerate(pending):
        print("\n====================")
        print(f"🔍 Processing prompt {i+1}/{len(pending)}")
        print("Prompt:", prompt)

        try:
            refinement_results = self_refine_with_external_critic(prompt)
        except QuotaExhaustedError as e:
            print(f"\n⛔ {e}. Results so far are saved; rerun after the quota resets to resume.")
            break
        except Exception as e:
            print(f"\n❌ Error processing prompt: {str(e)}")
            print("Results so far are saved; rerun to resume.")
            break

        for step in refinement_results:
            print("\n--- Iteration", step['iteration'], "---")
            print("Answer:", step['answer'])
            print("Feedback:", step['feedback'])
            print("Revised:", step['revised'])
        # A prompt is only recorded once all its passes succeed, so resuming never repeats or skips work
        all_results.extend(refinement_results)
        save_results(all_results)

        # Add delay between prompts to avoid rate limits
        if i < len(pending) - 1:  # Don't delay after the last prompt
            delay = 5  # 5 second delay between prompts
            print(f"\nWaiting {delay} seconds before next prompt...")
            time.sleep(delay)

    # 🔧 Save results to logs
    save_results(all_results)
    print(f"\n✅ Refinement results saved to:\n{TEST_OUTPUTS_FILE}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the external-critic refinement loop on the test prompts")
    parser.add_argument("--limit", type=int, help="only process the first N test prompts")
    parser.add_argument("--fresh", action="store_true", help="discard previous results instead of resuming")
    args = parser.parse_args()
    main(limit=args.limit, resume=not args.fresh)
