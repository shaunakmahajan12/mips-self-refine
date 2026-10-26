# 🔄 Self-Refinement Loop Project

A system that iteratively improves AI-generated answers using a self-refinement loop and a separate ML critic.

## 📁 Project Structure

```
self-refine/
├── config/                    # Configuration files
│   └── requirements.txt      # Python dependencies
├── data/                      # Input data
│   ├── prompts.csv           # Training prompts
│   └── test_prompts.csv      # Test prompts
├── models/                    # Trained models
│   ├── improved_svm_critic_model.pkl
│   ├── improved_svm_critic_vectorizer.pkl
│   └── improved_svm_text_extractor.pkl
├── logs/                      # Output logs and results
├── scripts/                   # Main execution scripts
│   ├── reproduce_results.sh  # End-to-end pipeline
│   ├── run_demo.py           # Demo launcher
│   └── test_improved_critic.py # Critic testing
├── src/                       # Source code
│   ├── core/                  # Core functionality
│   │   ├── critics/          # Critic implementations
│   │   └── refinement/       # Refinement logic
│   ├── analysis/             # Analysis tools
│   └── utils/                # Utilities
├── tests/                     # pytest suite
└── ui/                        # Streamlit demo
```

## 🚀 Quick Start

### 1. Setup Environment

```bash
# Clone the repository
git clone <your-repo-url>
cd self-refine

# Install dependencies
pip install -r config/requirements.txt

# Create a .env with your key (preferred)
echo "GOOGLE_API_KEY=your-api-key-here" > .env
```

### 2. Generate Data, Train the Critic, Run Analysis

Run these from the project root:

```bash
# Generate refinement data (writes logs/refine_outputs_<timestamp>.csv; resumes after interruptions)
python -m src.core.refinement.batch_self_refine
cp logs/refine_outputs_<timestamp>.csv logs/refine_outputs.csv

# Train the critic (saves to models/)
python -m src.core.critics.improved_svm_critic

# Run the critic-driven refinement loop on data/test_prompts.csv (writes logs/test_refine_outputs.csv)
# Resumes where it stopped (e.g. after a quota limit); --limit N runs only the first N prompts, --fresh starts over
python -m src.core.refinement.test_with_critic

# Analyses
python -m src.analysis.evaluate_metrics
python -m src.analysis.robust_evaluation
python -m src.analysis.enhanced_evaluation
python -m src.analysis.analyze_results
```

### 3. Launch Interactive Demo

```bash
# Start the Streamlit demo
python scripts/run_demo.py

# Or run directly with streamlit
streamlit run ui/demo_app.py
```

### 4. Reproduce Results

```bash
# Run the test suite (offline, no API calls)
python -m pytest

# End-to-end reproduction (generate data → train critic → eval → print metrics)
bash scripts/reproduce_results.sh
```

## 📊 Results (October 2026 run, `gemini-3.5-flash`)

**Setup.** 60 prompts from `data/prompts.csv`. Gemini writes a short first draft (3–5
sentences), then a critique prompt scores it 1–10 against a fixed rubric; drafts scoring ≤ 7
are labelled *needs improvement* and revised using the critique (capped at 8 sentences), and
the revision is scored with the same rubric.

| Result | Value |
|---|---|
| Draft labels | 32 needs improvement / 28 sufficient (scores 4–10, mean 7.55) |
| **Refinement effect** (32 revised drafts) | **mean score 6.56 → 8.38 (+1.81)**; 30 improved, 1 unchanged, 1 worse |
| Length change on revision | 96 → 161 words (capped, so gains aren't just from padding) |
| Critic (scaled TF-IDF + text-feature SVM) | 65–73% cross-validated accuracy vs. 53% majority baseline |
| Critic-driven loop (20 test prompts) | no measurable gain: drafts already averaged 9.05/10; the critic missed both weak drafts |

**Takeaways.** Gemini's own critique is an effective refinement signal (+1.8 points). A
lightweight critic trained on surface text features beats chance but is not reliable enough to
decide when to refine; with 60 examples it mostly learns length and vocabulary, not quality.

**Caveats.** Gemini scores its own answers, so the scores measure agreement with its rubric,
not ground truth. 60 training examples is small (see the ± in the cross-validation output).
One of the 20 test prompts also appeared in the training prompts (21 of the 94 overlap;
`test_with_critic` now skips them automatically). The held-out split in
`robust_evaluation` has only 12 answers, so its single-split numbers swing widely; prefer the
cross-validated figures.

## 🔧 Key Components

### Core Functionality (`src/core/`)
- **Critics** (`critics/`): ML-powered critic implementations
- **Refinement** (`refinement/`): Self-refinement logic and batch processing

### Analysis Tools (`src/analysis/`)
- Performance evaluation and visualization
- Model improvement analysis
- Results analysis and metrics

### User Interface (`ui/`)
- Interactive Streamlit demo

## 📝 Notes

- The critic scores a single answer (`critic.predict(answer)`) and is trained on
  `original_answer` → `needs_improvement`. Models saved by older versions (trained on
  original + revised answer + feedback) are incompatible and must be retrained.
- `robust_evaluation` and `enhanced_evaluation` use the same original-answer features as
  the critic. Earlier versions also used `revised_answer`, which equals the original
  answer exactly when it was judged sufficient, so their reported scores were inflated
  (they scored ~1.0 F1 even on random labels).
- Critique prompts ask Gemini to end with `SCORE: N/10`; answers scoring at or below
  `NEEDS_IMPROVEMENT_MAX_SCORE` (7, in `src/utils/feedback.py`) are labelled needs improvement.
  The raw score is saved, so the threshold can be changed without new API calls.
- Failed Gemini calls are no longer saved as `[ERROR]` rows; training and evaluation
  also skip any such rows in older logs.

## 🎯 Features

- Batch processing with checkpointing
- ML-powered critics for answer quality
- Analysis tools and visualizations
- Interactive demo for quick testing

The project is organized for maintainability and easy navigation.
