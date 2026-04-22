from __future__ import annotations

import os
import time
import logging
from typing import Optional

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

LOGGER = logging.getLogger(__name__)

# Maximum number of retries on rate-limit (429) errors.
_MAX_RETRIES = 5
_BASE_DELAY = 5  # seconds


def ensure_google_api_key() -> str:
    """Load and validate the Google API key from environment variables."""
    load_dotenv()
    api_key: Optional[str] = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError(
            "Missing API key. Set GOOGLE_API_KEY (or GEMINI_API_KEY) in your .env file."
        )
    os.environ.setdefault("GOOGLE_API_KEY", api_key)
    return api_key


def get_llm(temperature: float = 0.1) -> ChatGoogleGenerativeAI:
    """Create a Gemini 2.5 Flash chat model client."""
    ensure_google_api_key()
    return ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=temperature,
        max_retries=_MAX_RETRIES,
        max_output_tokens=256,
    )


def invoke_with_retry(llm, prompt, *, max_retries: int = _MAX_RETRIES):
    """Invoke the LLM with automatic retry on rate-limit (429) errors."""
    for attempt in range(max_retries + 1):
        try:
            return llm.invoke(prompt)
        except Exception as exc:
            err_str = str(exc)
            if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                if attempt < max_retries:
                    delay = _BASE_DELAY * (2 ** attempt)
                    LOGGER.warning(
                        "Rate limited (attempt %d/%d). Retrying in %ds...",
                        attempt + 1, max_retries, delay,
                    )
                    time.sleep(delay)
                    continue
            raise
