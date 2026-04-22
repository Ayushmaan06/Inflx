from __future__ import annotations

import logging
import os
import sys
import time
from typing import List

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from dotenv import load_dotenv

from agent.graph import create_agent

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
LOGGER = logging.getLogger(__name__)

DEMO_CONVERSATION: List[str] = [
    "Hi, tell me about your pricing.",
    "What does the Pro plan include?",
    "That sounds good, I want to try the Pro plan for my YouTube channel.",
    "My name is Alex Carter.",
    "alex.carter@example.com",
    "YouTube",
]


def run_demo(app, config) -> None:
    """Run a fixed multi-turn demo that exercises classification, RAG, and lead capture."""
    print("\n=== AutoStream Social-to-Lead Agent — Scripted Demo ===\n")
    for user_message in DEMO_CONVERSATION:
        print(f"User: {user_message}")
        try:
            result = app.invoke({"user_message": user_message}, config=config)
            print(f"Agent: {result.get('response', 'Sorry, something went wrong.')}\n")
        except Exception as exc:
            LOGGER.exception("Turn execution failed: %s", exc)
            print("Agent: Sorry, something went wrong while processing your message.\n")

        # Small delay between turns to stay within free-tier rate limits.
        if user_message != DEMO_CONVERSATION[-1]:
            print("\nWaiting 25 seconds to respect Gemini API rate limits...")
            time.sleep(25)


def run_interactive(app, config) -> None:
    """Run an interactive chat session — type 'quit' or 'exit' to stop."""
    print("\n=== AutoStream Social-to-Lead Agent — Interactive Chat ===")
    print("Type 'quit' or 'exit' to end the session.\n")

    while True:
        try:
            user_message = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_message:
            continue
        if user_message.lower() in {"quit", "exit", "q"}:
            print("Goodbye!")
            break

        try:
            result = app.invoke({"user_message": user_message}, config=config)
            print(f"Agent: {result.get('response', 'Sorry, something went wrong.')}\n")
        except Exception as exc:
            LOGGER.exception("Turn execution failed: %s", exc)
            print("Agent: Sorry, something went wrong while processing your message.\n")


def main() -> None:
    load_dotenv()

    try:
        app, config = create_agent(session_id="autostream-session")
    except Exception as exc:
        LOGGER.exception("Failed to initialize agent: %s", exc)
        print("Startup failed. Check your .env file and installed dependencies.")
        sys.exit(1)

    mode = "demo"
    if len(sys.argv) > 1 and sys.argv[1] in {"--interactive", "-i", "chat"}:
        mode = "interactive"

    if mode == "interactive":
        run_interactive(app, config)
    else:
        run_demo(app, config)


if __name__ == "__main__":
    main()
