import numpy as np
import pandas as pd
import csv
import time
from datetime import datetime
from ...utils.config import PROMPTS_FILE, LOGS_DIR
from ...utils.feedback import build_draft_prompt, build_critique_prompt, feedback_says_sufficient, parse_score
from ...utils.gemini import call_gemini, QuotaExhaustedError

# Stable path so an interrupted run can be resumed
CHECKPOINT_PATH = LOGS_DIR / "batch_checkpoint.csv"

def save_checkpoint(rows, checkpoint_path):
    """Save current progress to a checkpoint file"""
    pd.DataFrame(rows).to_csv(
        checkpoint_path,
        index=False,
        quoting=csv.QUOTE_ALL,
        escapechar="\\",
        doublequote=True,
    )

def load_checkpoint(checkpoint_path):
    """Load progress from checkpoint if it exists"""
    if checkpoint_path.exists():
        return pd.read_csv(checkpoint_path, quoting=1).to_dict('records')
    return []

def revise_and_score(prompt, answer, feedback):
    """Revise an answer using its critique, then score the revision with the same rubric.

    Revisions are length-capped so a higher score reflects fixed issues, not just a
    longer answer (uncapped revisions grew from ~90 to 400-800 words).
    """
    revision_prompt = (
        f"Question: {prompt}\n"
        f"Previous Answer: {answer}\n"
        f"Feedback: {feedback}\n\n"
        "Rewrite the answer to fix the issues raised in the feedback. Keep it focused: "
        "at most 8 sentences, no headings or bullet points."
    )
    revised = call_gemini(revision_prompt)
    time.sleep(1)
    revised_score = parse_score(call_gemini(build_critique_prompt(prompt, revised)))
    time.sleep(1)
    return revised, revised_score

def rescore_revisions(path):
    """Redo the revision + scoring step for an existing results file, keeping drafts and labels.

    Lets the refinement step be changed and re-measured without regenerating drafts.
    Progress is saved after every row, and rows that already have a revised_score are skipped.
    """
    df = pd.read_csv(path, quoting=1)
    if "revised_score" not in df.columns:
        df["revised_score"] = np.nan
    df["revised_score"] = df["revised_score"].astype(float)
    df["revised_answer"] = df["revised_answer"].astype(object)
    for i, row in df.iterrows():
        if pd.notna(row["revised_score"]):
            continue
        if row["needs_improvement"] == 0:
            df.at[i, "revised_score"] = row["score"]
        else:
            revised, revised_score = revise_and_score(row["prompt"], row["original_answer"], row["feedback"])
            df.at[i, "revised_answer"], df.at[i, "revised_score"] = revised, revised_score
            print(f"  {i+1}/{len(df)}: score {row['score']} -> {revised_score}")
        df.to_csv(path, index=False, quoting=csv.QUOTE_ALL, escapechar="\\", doublequote=True)
    return df

def process_all_prompts(checkpoint_interval=10, limit=None, resume=True):
    """
    Process all prompts from the dataset with checkpointing.
    Args:
        checkpoint_interval: How often to save progress (default: every 10 prompts)
        limit: Optional cap on number of prompts to process
        resume: Continue from logs/batch_checkpoint.csv if a previous run was interrupted
    """
    df = pd.read_csv(PROMPTS_FILE, quoting=1)
    if limit is not None:
        df = df.head(int(limit))

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = LOGS_DIR / f"refine_outputs_{timestamp}.csv"

    rows = load_checkpoint(CHECKPOINT_PATH) if resume else []
    done_prompts = {row["prompt"] for row in rows}
    if rows:
        print(f"↩️  Resuming from checkpoint with {len(rows)} completed prompts")
    pending = df[~df["prompt"].isin(done_prompts)]

    start_time = time.time()
    processed_this_run = 0

    for position, (_, row) in enumerate(pending.iterrows(), 1):
        prompt = row["prompt"]

        try:
            # Step 1: Initial Answer
            original_answer = call_gemini(build_draft_prompt(prompt))
            time.sleep(1)

            # Step 2: Critique and 1-10 score
            feedback = call_gemini(build_critique_prompt(prompt, original_answer))
            time.sleep(1)

            # Step 3: Revise only if needed, then score the revision with the same rubric
            if feedback_says_sufficient(feedback):
                needs_improvement = 0
                revised_answer, revised_score = original_answer, parse_score(feedback)
            else:
                needs_improvement = 1
                revised_answer, revised_score = revise_and_score(prompt, original_answer, feedback)

        except QuotaExhaustedError as e:
            save_checkpoint(rows, CHECKPOINT_PATH)
            print(f"⛔ {e}. {len(rows)}/{len(df)} prompts done; progress saved to {CHECKPOINT_PATH}. "
                  "Rerun after the quota resets to resume.")
            raise
        except Exception as e:
            # Failed calls are never recorded as data; save progress so the run can be resumed
            print(f"❌ Error processing prompt {position}/{len(pending)}: {str(e)}")
            save_checkpoint(rows, CHECKPOINT_PATH)
            print(f"💾 Progress saved to {CHECKPOINT_PATH}; rerun to resume.")
            raise

        rows.append({
            "prompt": prompt,
            "original_answer": original_answer,
            "feedback": feedback,
            "score": parse_score(feedback),
            "revised_answer": revised_answer,
            "revised_score": revised_score,
            "needs_improvement": needs_improvement
        })
        processed_this_run += 1

        # Save checkpoint periodically
        if processed_this_run % checkpoint_interval == 0:
            save_checkpoint(rows, CHECKPOINT_PATH)
            elapsed = time.time() - start_time
            remaining = elapsed / processed_this_run * (len(pending) - position)
            print(f"💾 Checkpoint: {len(rows)}/{len(df)} prompts done, ~{remaining/60:.1f} min remaining")

        # Optional: slow down to avoid burst limits
        time.sleep(1.5)

    # Save final results
    pd.DataFrame(rows).to_csv(
        output_path,
        index=False,
        quoting=csv.QUOTE_ALL,
        escapechar="\\",
        doublequote=True,
    )
    if CHECKPOINT_PATH.exists():
        CHECKPOINT_PATH.unlink()

    total_time = time.time() - start_time
    print(f"\n✅ Successfully processed all {len(rows)} prompts!")
    print(f"⏱️  Total processing time: {total_time/60:.1f} minutes")
    if processed_this_run:
        print(f"📊 Average time per prompt: {total_time/processed_this_run:.1f} seconds")
    print(f"💾 Final results saved to: {output_path}")

if __name__ == "__main__":
    process_all_prompts()
