import os
import json
import traceback
import threading
import multiprocessing
import re
import time
from datetime import datetime
from typing import Dict, Any, Tuple, List
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

from ..models.gemini_client import GeminiClient
from ..data.datasets.unified_local_loader import load_all_local_datasets


from ..config import (
    LLM_MODEL, 
    N_MBPP, N_GSM8K, N_BOOLQ,
    N_GENERATIONS,             
    MAX_SELF_REFINE_STEPS, 
    MAX_WORKERS, 
    REQUESTS_PER_MINUTE,
    LLM_TEMPERATURE,
    TASK_TIMEOUT
)

MODEL_NAME = LLM_MODEL
OUT_DIR = "reasoner_outputs"

LIMITS = {
    "mbpp": N_MBPP,
    "gsm8k": N_GSM8K,
    "boolq": N_BOOLQ
}

os.makedirs(OUT_DIR, exist_ok=True)
print_lock = threading.Lock()

def safe_print(*args, **kwargs):
    with print_lock:
        print(*args, **kwargs)


STANDARD_MBPP_HEADER = """
# Helper classes often used in MBPP problems
class Pair:
    def __init__(self, a, b):
        self.a = a
        self.b = b
    def __getitem__(self, i):
        return self.a if i == 0 else self.b

class Node:
    def __init__(self, data):
        self.data = data
        self.left = None
        self.right = None

class TreeNode:
    def __init__(self, val=0, left=None, right=None):
        self.val = val
        self.left = left
        self.right = right
"""


class RateLimiter:
    def __init__(self, max_per_minute):
        self.delay = 60.0 / max_per_minute
        self.lock = threading.Lock()
        self.last_call = 0.0

    def wait(self):
        with self.lock:
            now = time.time()
            elapsed = now - self.last_call
            wait_time = self.delay - elapsed
            if wait_time > 0:
                time.sleep(wait_time)
            self.last_call = time.time()

limiter = RateLimiter(REQUESTS_PER_MINUTE)

def clean_generation(text: str) -> str:
    if not text: return ""
    t = text.strip()
    pattern = r"```(?:\w+)?\s*(.*?)```"
    match = re.search(pattern, t, re.DOTALL)
    if match: t = match.group(1)
    else: t = t.replace("```python", "").replace("```", "").replace("`", "")
    
    lines = t.splitlines()
    if lines and lines[0].strip().lower() in ["python", "py", "python3"]:
        t = "\n".join(lines[1:])
    
    if t.strip().endswith(":"): t += "\n    pass"
    return t

def extract_function_name_from_tests(test_code: str) -> str:
    if not test_code: return ""
    matches = re.findall(r'\b([a-z_][a-z0-9_]*)\s*\(', test_code)
    if matches:
        keywords = {'assert', 'print', 'len', 'str', 'int', 'float', 'list', 'dict', 'set', 'tuple'}
        candidates = [m for m in matches if m not in keywords]
        if candidates:
            return Counter(candidates).most_common(1)[0][0]
    return ""

def safe_generate(reasoner: GeminiClient, prompt: str, n: int = 1) -> List[str]:
    """
    Robust generation that handles Rate Limits (Wait) and Safety Blocks (Skip).
    """
    retries = 0
    max_retries = 5
    
    while retries < max_retries:
        try:
            # Enforce rate limit
            limiter.wait()
            
            result = reasoner.generate(prompt, n=n)
            
            # Valid result check
            if result and "GENERATION_ERROR" not in result[0]:
                return result
            
            # If empty or error string, raise to catch block
            if not result or (result and not result[0]):
                 raise ValueError("Empty response (Safety Block?)")

            raise ValueError("API returned error message")

        except Exception as e:
            error_msg = str(e).lower()
            
            # CASE 1: Rate Limit (Wait and Retry)
            if "429" in error_msg or "quota" in error_msg or "resource exhausted" in error_msg:
                wait_time = min(300, (2 ** retries) * 10)
                safe_print(f"   [RATE LIMIT] 429 Hit. Sleeping {wait_time}s...")
                time.sleep(wait_time)
                retries += 1
            
            # CASE 2: Safety Filter / Empty Response (SKIP IT)
            elif "quick accessor" in error_msg or "valid part" in error_msg or "safety" in error_msg:
                safe_print(f"   [SAFETY BLOCK] Model refused response. Skipping task.")
                return [""]  
            
            # CASE 3: Other Errors (Retry a few times)
            else:
                safe_print(f"   [API ERROR] {str(e)[:50]}... Retrying.")
                time.sleep(5)
                retries += 1

    return [""] 

def _unsafe_exec(queue, full_src):
    try:
        # Inject the helper classes into the execution scope
        local_scope = {}
        exec(STANDARD_MBPP_HEADER, local_scope)
        exec(full_src, local_scope)
        queue.put("success")
    except Exception:
        queue.put(traceback.format_exc())

def run_mbpp_tests(code: str, test_code: str) -> Tuple[bool, str]:
    if not code.strip(): return False, "Error: No code generated."
    
    full_src = f"{STANDARD_MBPP_HEADER}\n{code.strip()}\n\n{test_code or ''}"
    
    queue = multiprocessing.Queue()
    p = multiprocessing.Process(target=_unsafe_exec, args=(queue, full_src))
    
    try:
        p.start()
        p.join(timeout=TASK_TIMEOUT)
        
        if p.is_alive():
            p.terminate()
            p.join()
            return False, "Error: Execution timed out (Possible Infinite Loop)"
        
        if not queue.empty():
            result = queue.get()
            if result == "success": return True, "All tests passed"
            return False, result 
        return False, "Error: Process produced no output"
        
    except Exception as e:
        return False, f"Error: System execution failed ({str(e)})"

def build_mbpp_prompt(item) -> str:
    expected_func = extract_function_name_from_tests(item.test_code)
    prompt = (
        "You are an expert Python programmer.\n"
        f"Task: {item.description}\n"
        "Requirements:\n"
        "- Return ONLY the function definition inside ```python``` blocks.\n"
        "- Import necessary libraries (math, re, collections, etc) inside the code.\n"
        "- **I have already defined helper classes like Pair and Node. You can use them directly.**\n"
    )
    if expected_func:
        prompt += f"- **IMPORTANT: You MUST name the function exactly:** `{expected_func}`\n"
    
    prompt += f"\nHere is how your function will be tested:\n```python\n{item.test_code}\n```\n"
    return prompt

def build_mbpp_refine_prompt(item, current_code, test_code, error_text) -> str:
    failed_line = next((line.strip() for line in error_text.splitlines() if "assert " in line), "")
    
    prompt = (
        "You are an expert Python programmer. Fix the bugs in the code below.\n"
        f"Task: {item.description}\n"
        f"Current Code:\n```python\n{current_code}\n```\n"
        f"Error Trace:\n{error_text}\n"
    )
    if failed_line:
        prompt += f"\n**FOCUS ON THIS FAILED TEST:**\n`{failed_line}`\n"

    prompt += "\nChecklist for Fixing:\n"
    if "NameError" in error_text:
        prompt += "- **Did you name the function correctly?** Check the error for the expected name.\n"
        prompt += "- **Did you forget an import?**\n"
    elif "AssertionError" in error_text:
        prompt += "- Trace the logic manually. Your code returns the wrong result.\n"
    
    prompt += "Return the COMPLETE corrected function inside ```python``` blocks."
    return prompt

def build_gsm8k_cot_prompt(item) -> str:
    return (
        f"Solve this math problem step-by-step: {item.question}\n"
        "End with 'Final Answer: [number]'."
    )

def build_boolq_prompt(item) -> str:
    return f"Answer yes or no: {item.question}"

def process_mbpp_item(item, reasoner: GeminiClient) -> Dict[str, Any]:
    prompt = build_mbpp_prompt(item)
    
    # 1. Initial Attempt
    reasoner.temperature = LLM_TEMPERATURE
    gens = safe_generate(reasoner, prompt, n=N_GENERATIONS)
    initial_code = clean_generation(gens[0] if gens else "")
    
    passed, err = run_mbpp_tests(initial_code, item.test_code)
    refinement_steps = []
    final_code = initial_code

    # 2. Refine Loop
    if not passed:
        reasoner.temperature = 0.7 if "AssertionError" in err else 0.1

        for step in range(1, MAX_SELF_REFINE_STEPS + 1):
            refine_prompt = build_mbpp_refine_prompt(item, final_code, item.test_code, err)
            refine_gens = safe_generate(reasoner, refine_prompt, n=1)
            
            refine_code = clean_generation(refine_gens[0] if refine_gens else "")
            if not refine_code: break
            
            new_passed, new_err = run_mbpp_tests(refine_code, item.test_code)
            refinement_steps.append({
                "step": step, "passed": new_passed, "error": err, "code": refine_code
            })
            
            final_code = refine_code
            err = new_err
            if new_passed: break

    return {
        "task_id": str(item.problem_id),
        "dataset": "mbpp",
        "prompt": prompt,
        "initial_prediction": initial_code,
        "prediction": final_code,
        "test_code": item.test_code,
        "self_refine": {"steps": refinement_steps}
    }

def process_gsm8k_item(item, reasoner: GeminiClient) -> Dict[str, Any]:
    prompt = build_gsm8k_cot_prompt(item)
    reasoner.temperature = LLM_TEMPERATURE
    gens = safe_generate(reasoner, prompt, n=N_GENERATIONS)
    return {
        "task_id": str(item.problem_id),
        "dataset": "gsm8k",
        "prompt": prompt,
        "prediction": gens[0] if gens else "",
        "answer": item.answer
    }

def process_boolq_item(item, reasoner: GeminiClient) -> Dict[str, Any]:
    prompt = build_boolq_prompt(item)
    reasoner.temperature = 0.1
    gens = safe_generate(reasoner, prompt, n=N_GENERATIONS)
    pred_raw = gens[0] if gens else ""
    pred = "yes" if "yes" in pred_raw.lower() else "no"
    return {
        "task_id": str(item.problem_id),
        "dataset": "boolq",
        "prompt": prompt,
        "prediction": pred,
        "answer": item.answer
    }

def main():
    print(f"[INFO] Initializing {MODEL_NAME} (Max Workers: {MAX_WORKERS})...")
    datasets = load_all_local_datasets()
    reasoner = GeminiClient(model=MODEL_NAME, temperature=LLM_TEMPERATURE)
    
    if not safe_generate(reasoner, "Hi", n=1):
        print("[ERROR] API Check Failed. Verify Key/Connection.")
        return

    all_examples = []
    
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {}
        
        def submit_batch(data_list, limit, proc_func, label):
            sample = data_list[:limit]
            print(f"[INFO] Submitting {len(sample)} {label} tasks...")
            for it in sample:
                futures[executor.submit(proc_func, it, reasoner)] = label
                time.sleep(0.05)

        submit_batch(datasets.coding, LIMITS["mbpp"], process_mbpp_item, "MBPP")
        submit_batch(datasets.math, LIMITS["gsm8k"], process_gsm8k_item, "GSM8K")
        submit_batch(datasets.boolq, LIMITS["boolq"], process_boolq_item, "BoolQ")

        total_tasks = len(futures)
        print(f"[INFO] Processing {total_tasks} total tasks. Please wait...")
        
        count = 0
        for future in as_completed(futures):
            try:
                all_examples.append(future.result())
                count += 1
                if count % 10 == 0 or count == total_tasks:
                    safe_print(f"   Progress: {count}/{total_tasks} ({count/total_tasks*100:.1f}%)")
            except Exception as e:
                safe_print(f"   [ERROR] Task failed: {e}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(OUT_DIR, f"reasoner_generations_FINAL_{timestamp}.jsonl")
    
    with open(out_path, "w", encoding="utf-8") as f:
        for ex in sorted(all_examples, key=lambda x: (x["dataset"], x["task_id"])):
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
            
    print(f"[INFO] Done! Results saved to: {out_path}")

if __name__ == "__main__":
    main()