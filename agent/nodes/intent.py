from __future__ import annotations

import logging
from typing import Dict, List

from langchain_core.prompts import ChatPromptTemplate

from agent.state import AgentState, IntentLabel
from utils.llm import invoke_with_retry

LOGGER = logging.getLogger(__name__)
ALLOWED_INTENTS = {"greeting", "product_query", "high_intent"}

INTENT_PROMPT = ChatPromptTemplate.from_template(
    """
You are an intent classifier for the AutoStream assistant.
Classify the latest user message into exactly one label from:
[greeting, product_query, high_intent]

Definitions:
- greeting: small talk, hello, or generic greeting.
- product_query: asks about product details, plans, pricing, features, or policies.
- high_intent: user expresses intent to sign up, start plan, purchase, or proceed.

If lead collection is already in progress, classify user replies that provide lead details as high_intent.

Conversation history:
{history}

Lead in progress: {lead_in_progress}
Latest user message: {message}

Return only one label and nothing else.
""".strip()
)


def _history_to_text(history: List[Dict[str, str]]) -> str:
    if not history:
        return "No prior history"
    return "\n".join(f"{item.get('role', 'unknown')}: {item.get('content', '')}" for item in history)


def _normalize_intent(raw_output: str) -> IntentLabel:
    cleaned = raw_output.strip().lower()
    if cleaned in ALLOWED_INTENTS:
        return cleaned  # type: ignore[return-value]
    for label in ALLOWED_INTENTS:
        if label in cleaned:
            return label  # type: ignore[return-value]
    return "greeting"


def build_intent_node(llm):
    """Create an LLM-based intent classifier node."""

    def intent_node(state: AgentState) -> AgentState:
        try:
            result = invoke_with_retry(
                llm,
                INTENT_PROMPT.format(
                    history=_history_to_text(state.get("conversation_history", [])),
                    lead_in_progress=bool(state.get("lead_in_progress")),
                    message=state.get("user_message", ""),
                ),
            )
            intent = _normalize_intent(str(result.content))
            return {"intent": intent, "error": None}
        except Exception as exc:
            LOGGER.exception("Intent classification failed: %s", exc)
            return {
                "intent": "greeting",
                "error": str(exc),
            }

    return intent_node
