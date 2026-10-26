import random
import re
import time
from functools import lru_cache

import google.generativeai as genai

from .config import get_api_key, GEMINI_MODEL

# Server-suggested waits longer than this mean the quota won't recover soon
# (e.g. a daily free-tier limit), so retrying is pointless.
MAX_RETRY_WAIT = 120

_RETRY_DELAY_RE = re.compile(r"retry_delay\s*\{\s*seconds:\s*(\d+)")


class QuotaExhaustedError(RuntimeError):
    """Raised when Gemini's quota won't reset within MAX_RETRY_WAIT seconds."""


@lru_cache(maxsize=1)
def get_gemini_model():
    """Configure Gemini on first use (not at import time) and return the model."""
    genai.configure(api_key=get_api_key())
    return genai.GenerativeModel(GEMINI_MODEL)


def _is_rate_limit(error):
    message = str(error)
    return "429" in message or "ResourceExhausted" in type(error).__name__ or "ResourceExhausted" in message


def _suggested_retry_delay(error):
    """Seconds the API asked us to wait before retrying, if it said."""
    match = _RETRY_DELAY_RE.search(str(error))
    return int(match.group(1)) if match else None


def call_gemini(prompt: str, max_retries: int = 8) -> str:
    """Call Gemini, retrying rate-limit errors with exponential backoff.

    If the API reports a daily quota or asks for a wait longer than MAX_RETRY_WAIT,
    QuotaExhaustedError is raised immediately. Any other error (or running out of
    retries) is raised, so failures are never silently recorded as answers.
    """
    model = get_gemini_model()
    for attempt in range(max_retries):
        try:
            return model.generate_content(prompt).text.strip()
        except Exception as e:
            if not _is_rate_limit(e):
                raise
            if "credits are depleted" in str(e).lower():
                # Billing problem (prepaid balance is zero), not a rate limit: retrying can't help
                raise QuotaExhaustedError(f"Gemini prepaid credits are depleted for this API key's project: {e}") from e
            suggested = _suggested_retry_delay(e)
            if "PerDay" in str(e) or (suggested is not None and suggested > MAX_RETRY_WAIT):
                hours = f" (retry in ~{suggested / 3600:.1f} h)" if suggested else ""
                raise QuotaExhaustedError(f"Gemini quota exhausted for {GEMINI_MODEL}{hours}") from e
            if attempt == max_retries - 1:
                raise
            if suggested is not None:
                wait_time = suggested + random.uniform(0, 1)
            else:
                base_delay = 2 ** attempt
                wait_time = min(base_delay + random.uniform(0, 0.1 * base_delay), MAX_RETRY_WAIT)
            print(f"\n⚠️ Rate limit hit. Waiting {wait_time:.1f} seconds before retry...")
            time.sleep(wait_time)
