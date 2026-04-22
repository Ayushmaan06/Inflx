from __future__ import annotations

import os
from typing import Optional

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI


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
    """Create a Gemini 1.5 Flash chat model client."""
    ensure_google_api_key()
    return ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        temperature=temperature,
        max_retries=2,
    )
