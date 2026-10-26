import csv
from ...utils.config import LOGS_DIR
from ...utils.feedback import build_draft_prompt, build_critique_prompt, feedback_says_sufficient
from ...utils.gemini import call_gemini


# Separate from refine_outputs.csv, which has a different schema and is used for training
LOG_PATH = LOGS_DIR / "one_shot_outputs.csv"

q = "When did the first man land on Mars?"

def self_refine(prompt: str, max_passes: int = 3) -> list[dict]:
    history = []

    current_answer = call_gemini(build_draft_prompt(prompt))

    for i in range(1, max_passes + 1):
        feedback = call_gemini(build_critique_prompt(prompt, current_answer))

        # Check for stopping condition
        if feedback_says_sufficient(feedback):
            print(f"Stopping after {i} pass(es): Answer judged sufficient.\n")
            history.append({
                "iteration": i,
                "answer": current_answer,
                "feedback": feedback,
                "revised": current_answer  # No revision needed
            })
            break

        revision_prompt = (
            f"Question: {prompt}\n"
            f"Previous Answer: {current_answer}\n"
            f"Feedback: {feedback}\n\n"
            "Rewrite the answer to fix the issues raised in the feedback. Keep it focused: "
            "at most 8 sentences, no headings or bullet points."
        )
        revised = call_gemini(revision_prompt)

        history.append({
            "iteration": i,
            "answer": current_answer,
            "feedback": feedback,
            "revised": revised
        })

        current_answer = revised  # Continue loop with revised answer

    return history

def one_shot_refinement(prompt: str, max_passes: int = 3) -> list[dict]:
    """Compatibility wrapper for package exports."""
    return self_refine(prompt, max_passes=max_passes)

def log_to_csv(prompt, ans1, feedback, ans2):
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    header = ["prompt", "original_answer", "feedback", "revised_answer"]
    write_header = not LOG_PATH.exists()

    with open(LOG_PATH, mode="a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header, quoting=csv.QUOTE_ALL)
        if write_header:
            writer.writeheader()
        writer.writerow({
            "prompt": prompt,
            "original_answer": ans1,
            "feedback": feedback,
            "revised_answer": ans2
        })

if __name__ == "__main__":
    # q = "When did the Eiffel Tower open to the public?"
    results = self_refine(q, max_passes=3)

    for step in results:
        print(f"\n--- Iteration {step['iteration']} ---")
        print("Answer:", step['answer'])
        print("Feedback:", step['feedback'])
        print("Revised:", step['revised'])

        log_to_csv(q, step['answer'], step['feedback'], step['revised'])
