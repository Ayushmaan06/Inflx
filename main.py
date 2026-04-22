from __future__ import annotations

import logging
from typing import List

from dotenv import load_dotenv

from agent.graph import create_agent

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
LOGGER = logging.getLogger(__name__)

DEMO_CONVERSATION: List[str] = [
    "Hi, tell me pricing for AutoStream.",
    "What does the Pro plan include?",
    "That sounds good, I want the Pro plan for my YouTube channel.",
    "My name is Alex Carter.",
    "alex.carter@example.com",
    "YouTube",
]


def run_demo() -> None:
    """Run a fixed multi-turn demo that exercises classification, RAG, and lead capture."""
    load_dotenv()

    try:
        app, config = create_agent(session_id="autostream-demo")
    except Exception as exc:
        LOGGER.exception("Failed to initialize agent: %s", exc)
        print("Startup failed. Check your .env file and installed dependencies.")
        return

    print("=== AutoStream Social-to-Lead Agent Demo ===")
    for user_message in DEMO_CONVERSATION:
        print(f"\nUser: {user_message}")
        try:
            result = app.invoke({"user_message": user_message}, config=config)
            print(f"Agent: {result.get('response', 'Sorry, something went wrong.')}")
        except Exception as exc:
            LOGGER.exception("Turn execution failed: %s", exc)
            print("Agent: Sorry, something went wrong while processing your message.")


if __name__ == "__main__":
    run_demo()
