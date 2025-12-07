from pathlib import Path
import os

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data_store"
DATA_DIR.mkdir(exist_ok=True)

N_MBPP = 60
N_GSM8K = 60
N_BOOLQ = 30

LLM_MODEL = "gemini-2.0-flash"  

LLM_API_KEY = os.getenv("GEMINI_API_KEY", "dummy")
LLM_MAX_TOKENS = 8192
LLM_TEMPERATURE = 0.2
LLM_TIMEOUT = 300
LLM_MAX_RETRIES = 3


N_GENERATIONS = 1         
MAX_SELF_REFINE_STEPS = 3
MAX_WORKERS = 2             
REQUESTS_PER_MINUTE = 15
TASK_TIMEOUT = 10