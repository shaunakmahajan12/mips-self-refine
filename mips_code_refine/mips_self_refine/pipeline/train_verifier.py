# mips_self_refine/pipeline/train_verifier.py

import os
import json
import traceback
import multiprocessing
import re
from datetime import datetime
from glob import glob
from typing import Dict, Any

REASONER_DIR = "reasoner_outputs"
VERIFIER_DIR = "verifier_results"
EXECUTION_TIMEOUT = 2 

os.makedirs(VERIFIER_DIR, exist_ok=True)

def load_latest_reasoner_file() -> str:
    files = sorted(glob(os.path.join(REASONER_DIR, "reasoner_generations_*.jsonl")))
    if not files:
        raise FileNotFoundError(f"No reasoner_generations_*.jsonl found in {REASONER_DIR}")
    return files[-1]

def clean_code_block(text: str) -> str:
    """Extracts Python code, stripping chat and markdown."""
    if not text: return ""
    t = text.strip()
    
    pattern = r"```(?:\w+)?\s*(.*?)```"
    matches = re.findall(pattern, t, re.DOTALL)
    if matches:
        return max(matches, key=len).strip()
    
    code_start = re.search(r"(?:^|\n)(import\s+\w+|from\s+\w+|def\s+[a-zA-Z_]\w*\(|class\s+[a-zA-Z_])", t)
    if code_start:
        return t[code_start.start():].strip()

    return t

def extract_answer_number(text: str) -> str:
    """
    "Nuclear Option" for Math Extraction.
    Tries multiple patterns to find the answer.
    """
    if not text: return ""
    text = text.replace(",", "") # Remove commas (1,000 -> 1000)

    # Pattern 1: GSM8K Standard "#### 72"
    match = re.search(r"####\s*(-?[\d\.]+)", text)
    if match: return match.group(1)

    # Pattern 2: LaTeX Boxed "\boxed{72}"
    match = re.search(r"\\boxed\{([^{}]+)\}", text)
    if match: return match.group(1)

    # Pattern 3: "Final Answer: 72" or "The answer is 72"
    match = re.search(r"(?:final answer|the answer|result) is[:\s]*\**([-\d\.]+)", text, re.IGNORECASE)
    if match: return match.group(1)

    # Pattern 4: The very last number in the entire text (High risk, high reward)
    numbers = re.findall(r"[-+]?\d*\.\d+|[-+]?\d+", text)
    if numbers:
        return numbers[-1]
        
    return ""

def _unsafe_exec(queue, full_src):
    try:
        local_scope = {}
        exec(full_src, local_scope)
        queue.put("success")
    except Exception:
        # Capture the full traceback error message
        queue.put(traceback.format_exc())

def run_with_timeout(code: str, timeout: int) -> Dict[str, Any]:
    queue = multiprocessing.Queue()
    p = multiprocessing.Process(target=_unsafe_exec, args=(queue, code))
    p.start()
    p.join(timeout=timeout)
    
    if p.is_alive():
        p.terminate()
        p.join()
        return {"passed": False, "details": "TimeoutError: Infinite Loop detected", "error_type": "Timeout"}
    
    if not queue.empty():
        result = queue.get()
        if result == "success":
            return {"passed": True, "details": "All tests passed", "error_type": None}
        else:
            # Parse the traceback to get the actual error type (e.g., NameError)
            error_lines = result.strip().split('\n')
            # The last line usually has the error message "NameError: ..."
            error_msg = error_lines[-1]
            error_type = error_msg.split(':')[0] if ':' in error_msg else "RuntimeError"
            return {"passed": False, "details": result, "error_type": error_type}
            
    return {"passed": False, "details": "Process crashed silently", "error_type": "Crash"}

def main():
    try:
        in_path = load_latest_reasoner_file()
    except FileNotFoundError as e:
        print(e)
        return

    print(f"[INFO] Evaluating: {os.path.basename(in_path)}")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(VERIFIER_DIR, f"verifier_results_{timestamp}.jsonl")

    stats = {
        "mbpp": {"correct": 0, "total": 0, "errors": {}},
        "gsm8k": {"correct": 0, "total": 0},
        "boolq": {"correct": 0, "total": 0},
    }

    with open(in_path, "r", encoding="utf-8") as fin, open(out_path, "w", encoding="utf-8") as fout:
        lines = fin.readlines()
        for i, line in enumerate(lines):
            if not line.strip(): continue
            ex = json.loads(line)
            ds = ex.get("dataset")
            if ds not in stats: continue

            if ds == "mbpp":
                # MBPP Code Eval
                raw_pred = ex.get("prediction", "")
                code = clean_code_block(raw_pred)
                if not code:
                    res = {"passed": False, "details": "No code found", "error_type": "NoCode"}
                else:
                    res = run_with_timeout(f"{code}\n\n{ex.get('test_code','')}", EXECUTION_TIMEOUT)
                
                if not res["passed"]:
                    etype = res.get("error_type", "Unknown")
                    stats["mbpp"]["errors"][etype] = stats["mbpp"]["errors"].get(etype, 0) + 1
            
            elif ds == "gsm8k":
                # GSM8K Math Eval
                pred_num = extract_answer_number(ex.get("prediction", ""))
                gold_num = extract_answer_number(ex.get("answer", ""))
                # Float comparison
                try:
                    is_correct = abs(float(pred_num) - float(gold_num)) < 1e-6
                except:
                    is_correct = (pred_num == gold_num) and (pred_num != "")
                res = {"passed": is_correct, "details": f"pred={pred_num}, gold={gold_num}"}
            
            elif ds == "boolq":
                # BoolQ Eval
                pred = "yes" if "yes" in ex.get("prediction", "").lower() else "no"
                gold = "yes" if "yes" in ex.get("answer", "").lower() else "no"
                res = {"passed": pred == gold, "details": f"pred={pred}, gold={gold}"}

            # Update Stats
            stats[ds]["total"] += 1
            if res["passed"]:
                stats[ds]["correct"] += 1

            fout.write(json.dumps({"task_id": ex.get("task_id"), "dataset": ds, "passed": res["passed"], "details": res["details"]}) + "\n")

    print("\n" + "="*60)
    print("FINAL RESULTS")
    print("="*60)
    for ds in stats:
        t = stats[ds]["total"]
        if t == 0: continue
        print(f"{ds.upper()}: {stats[ds]['correct']}/{t} ({stats[ds]['correct']/t*100:.1f}%)")
        if ds == "mbpp" and stats["mbpp"]["errors"]:
            print(f"  Top Errors: {sorted(stats['mbpp']['errors'].items(), key=lambda x: x[1], reverse=True)[:3]}")

if __name__ == "__main__":
    main()