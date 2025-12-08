# Efficient Test-Time Scaling through Execution-Supervised Refinement

Small research harness that runs a Gemini-backed generate → execute → refine loop on MBPP (coding), GSM8K (math), and BoolQ (yes/no). The pipeline samples a solution, executes it locally, and iteratively repairs errors before writing JSONL traces and offline verification reports.

## Key Results

| Benchmark | Baseline (MiPS) | Ours (Self-Refine) | Improvement |
|-----------|----------------|--------------------|-------------|
| **MBPP**  | 57.8%          | **88.3%**          | +30.5%      |
| **GSM8K** | ~80.0%         | **98.3%**          | +18.3%      |

## What's Inside
- `mips_code_refine/mips_self_refine/pipeline/train_reasoner.py`: main loop; calls Gemini, executes MBPP tests in a subprocess, and saves generations to `reasoner_outputs/`.
- `mips_code_refine/mips_self_refine/pipeline/evaluate_results.py`: offline evaluator that reads the latest reasoner JSONL and scores MBPP/GSM8K/BoolQ into `verifier_results/`.
- `mips_code_refine/mips_self_refine/models/gemini_client.py`: thin Gemini 2.0 Flash wrapper with relaxed safety settings and configurable temperature.
- `mips_code_refine/mips_self_refine/data/datasets/*.jsonl`: local slices of MBPP, GSM8K, and BoolQ used by default loaders.
- `mips_code_refine/mips_self_refine/config.py`: knobs for dataset sizes, model name, temperature, rate limits, and self-refine depth.
- `scripts/`: quick utilities (connectivity check, dataset loader smoke test, plot scripts).

## Setup
1) Python ≥3.10 recommended. Install deps:
```bash
pip install -r requirements.txt
```
2) Provide a Gemini key:
- Export `GEMINI_API_KEY` in your shell, or
- Place it in a `.env` loaded before running.

## Running the Pipeline
- Generate reasoning traces (respects limits in `config.py`):
```bash
python -m mips_code_refine.mips_self_refine.pipeline.train_reasoner
```
Outputs land in `reasoner_outputs/reasoner_generations_<timestamp>.jsonl`.

- Verify the latest run (executes MBPP code in a short sandbox and parses answers for GSM8K/BoolQ):
```bash
python -m mips_code_refine.mips_self_refine.pipeline.evaluate_results
```
Results are written to `verifier_results/verifier_results_<timestamp>.jsonl` with an accuracy summary in stdout.

## Configuration Notes
- Dataset caps: `N_MBPP`, `N_GSM8K`, `N_BOOLQ`.
- Model + decoding: `LLM_MODEL`, `LLM_TEMPERATURE`, `N_GENERATIONS`, `MAX_SELF_REFINE_STEPS`.
- Throughput/safety: `MAX_WORKERS`, `REQUESTS_PER_MINUTE`, `TASK_TIMEOUT`.
Edit `mips_code_refine/mips_self_refine/config.py` to adjust.

## Data & Utilities
- Local loaders read from `mips_code_refine/mips_self_refine/data/datasets/mbpp.jsonl`, `gsm8k.jsonl`, and `boolq.jsonl`. Update these files or the loader if you want different splits.
- Quick checks:
  - `python scripts/test-local-loader.py` confirms dataset files are readable.
  - `python scripts/test-gemini.py` pings the Gemini API (replace the placeholder key before use).
  - `python scripts/graphs1.py` produces comparison plots from hard-coded numbers.

## Tips
- MBPP execution runs in a subprocess with a small timeout; pathological code may be terminated.
- If Gemini returns empty text due to safety filters, the pipeline skips that generation and continues.
