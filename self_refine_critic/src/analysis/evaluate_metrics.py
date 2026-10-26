import pandas as pd
from evaluate import load
import os
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))
from utils.config import REFINE_OUTPUTS_FILE, EVALUATED_OUTPUTS_FILE, LOGS_DIR
from utils.csv_loader import load_training_data

# Create logs folder if it doesn't exist
LOGS_DIR.mkdir(parents=True, exist_ok=True)

# Load cleaned CSV (drops missing/empty answers and failed "[ERROR]" rows)
df = load_training_data(REFINE_OUTPUTS_FILE)
if df.empty:
    raise SystemExit(f"❌ No usable rows in {REFINE_OUTPUTS_FILE}")

# Answers judged sufficient are copied unchanged (BLEU/ROUGE = 1 by construction), so
# similarity is only meaningful for answers that were actually revised.
df = df[df["needs_improvement"] == 1].reset_index(drop=True)
if df.empty:
    raise SystemExit("❌ No revised answers to compare")

# Load evaluation metrics
bleu = load("bleu")
rouge = load("rouge")

# Initialize storage
bleu_scores, rouge_scores = [], []

# Iterate over all rows
for _, row in df.iterrows():
    ref = [row["revised_answer"].strip()]
    hyp = row["original_answer"].strip()

    # BLEU expects list of predictions and list of list of references
    bleu_score = bleu.compute(predictions=[hyp], references=[[ref[0]]])["bleu"]
    rouge_score = rouge.compute(predictions=[hyp], references=ref)["rougeL"]

    bleu_scores.append(bleu_score)
    rouge_scores.append(rouge_score)

# Note: these scores measure how similar the original answer is to its revision
# (i.e. how much refinement changed it), not answer quality.

# Add metrics to DataFrame
df["BLEU_Original_vs_Revised"] = bleu_scores
df["ROUGE-L_Original_vs_Revised"] = rouge_scores

# Save to logs folder
df.to_csv(EVALUATED_OUTPUTS_FILE, index=False)

print(f"✅ BLEU and ROUGE evaluation complete for {len(df)} revised answers. Results saved to:\n{EVALUATED_OUTPUTS_FILE}")
print(f"   Mean BLEU {df['BLEU_Original_vs_Revised'].mean():.3f}, ROUGE-L {df['ROUGE-L_Original_vs_Revised'].mean():.3f}")

# Did refinement help? Compare the Gemini rubric score of each draft and its revision.
if "revised_score" in df.columns:
    scored = df.dropna(subset=["score", "revised_score"])
    if not scored.empty:
        delta = scored["revised_score"] - scored["score"]
        print(f"\n📈 Refinement effect on {len(scored)} revised answers (1-10 rubric):")
        print(f"   Mean score {scored['score'].mean():.2f} -> {scored['revised_score'].mean():.2f} ({delta.mean():+.2f})")
        print(f"   Improved {(delta > 0).mean():.0%}, unchanged {(delta == 0).mean():.0%}, worse {(delta < 0).mean():.0%}")
        words = lambda col: scored[col].str.split().str.len().mean()
        print(f"   Mean length {words('original_answer'):.0f} -> {words('revised_answer'):.0f} words")
