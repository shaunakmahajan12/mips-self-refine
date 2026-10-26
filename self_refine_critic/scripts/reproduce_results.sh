#!/usr/bin/env bash
set -euo pipefail

# Run from the project root regardless of where the script is invoked from
cd "$(dirname "$0")/.."

echo "[1/5] Setting up environment"
python3 -V
pip3 install -r config/requirements.txt >/dev/null

PROMPT_LIMIT="${PROMPT_LIMIT:-10}"
echo "[2/5] Generating refinement data (this uses GOOGLE_API_KEY)"
echo "Using PROMPT_LIMIT=${PROMPT_LIMIT}"
python3 - <<PY
from src.core.refinement.batch_self_refine import process_all_prompts
process_all_prompts(checkpoint_interval=25, limit=${PROMPT_LIMIT})
PY

# Normalize latest timestamped output to logs/refine_outputs.csv for downstream scripts
python3 - <<'PY'
import glob
from pathlib import Path
logs = sorted(glob.glob('logs/refine_outputs_*.csv'))
if logs:
    latest = logs[-1]
    target = Path('logs/refine_outputs.csv')
    target.write_text(Path(latest).read_text())
    print(f"Copied {latest} -> {target}")
else:
    raise SystemExit("No refine_outputs_*.csv found in logs/")
PY

# Skip training/eval if dataset is too small or lacks class diversity
if python3 - <<'PY'
from src.utils.config import REFINE_OUTPUTS_FILE
from src.utils.csv_loader import load_training_data
df = load_training_data(REFINE_OUTPUTS_FILE)
class_counts = df["needs_improvement"].value_counts()
min_per_class = int(class_counts.min()) if len(class_counts) == 2 else 0
if min_per_class < 2:
    print(f"[3/5] Skipping training and evaluation (usable rows={len(df)}, class counts={class_counts.to_dict()}); "
          "need at least 2 rows of each class. Increase PROMPT_LIMIT.")
    print("Done. See logs/ for CSVs.")
    raise SystemExit(2)
PY
then
  : # continue
else
  status=$?
  if [ "$status" -eq 2 ]; then
    exit 0
  else
    exit "$status"
  fi
fi

echo "[3/5] Training improved SVM critic"
python3 -m src.core.critics.improved_svm_critic | sed -n '1,200p'

echo "[4/5] Evaluating BLEU/ROUGE on revisions"
python3 -m src.analysis.evaluate_metrics | sed -n '1,200p'

echo "[5/5] Running robust evaluation (CV + held-out + calibration)"
python3 -m src.analysis.robust_evaluation | sed -n '1,400p'

echo "Done. See logs/ for CSVs and figures."
