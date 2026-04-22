from __future__ import annotations

import logging
from typing import Dict, List

from langchain_core.prompts import ChatPromptTemplate

from agent.state import AgentState
from utils.llm import invoke_with_retry

LOGGER = logging.getLogger(__name__)

PRODUCT_RESPONSE_PROMPT = ChatPromptTemplate.from_template(
    """
You are the AutoStream assistant.
Answer the question using ONLY the provided context.
If the context is insufficient, respond exactly with:
I don't have information on that.

Context:
{context}

Question:
{question}
""".strip()
)

GREETING_PROMPT = ChatPromptTemplate.from_template(
    """
You are a concise and friendly AutoStream assistant.
Reply naturally to the greeting and offer help with plans, pricing, and policies in one short paragraph.

Conversation history:
{history}
Latest user message:
{message}
""".strip()
)


def _history_to_text(history: List[Dict[str, str]]) -> str:
    if not history:
        return "No prior history"
    return "\n".join(f"{item.get('role', 'unknown')}: {item.get('content', '')}" for item in history)


def _lead_followup_prompt(missing_field: str) -> str:
    if missing_field == "name":
        return "Great choice. Could you share your name?"
    if missing_field == "email":
        return "Thanks. What is your email address?"
    if missing_field == "platform":
        return "Perfect. Which creator platform do you primarily use (for example, YouTube or Instagram)?"
    return "I need a few details to proceed."


def build_response_node(llm):
    """Create response generation node for greeting, RAG answers, and lead flow prompts."""

    def response_node(state: AgentState) -> AgentState:
        try:
            message = ""

            if state.get("error") and not state.get("tool_executed"):
                message = "Sorry, something went wrong. Please try again."
            elif state.get("tool_executed"):
                user_name = state.get("user_name") or "there"
                message = (
                    f"Thanks {user_name}. Your lead has been captured successfully. "
                    "Our team will contact you soon."
                )
            elif state.get("intent") == "product_query":
                contexts = state.get("retrieved_context") or []
                if not contexts:
                    message = "I don't have information on that."
                else:
                    context_blob = "\n\n".join(contexts)
                    response = invoke_with_retry(
                        llm,
                        PRODUCT_RESPONSE_PROMPT.format(
                            context=context_blob,
                            question=state.get("user_message", ""),
                        ),
                    )
                    message = str(response.content).strip() or "I don't have information on that."
            elif state.get("intent") == "high_intent" or state.get("lead_in_progress"):
                missing_field = state.get("missing_field")
                message = _lead_followup_prompt(str(missing_field))
            else:
                response = invoke_with_retry(
                    llm,
                    GREETING_PROMPT.format(
                        history=_history_to_text(state.get("conversation_history", [])),
                        message=state.get("user_message", ""),
                    ),
                )
                message = str(response.content).strip()

            history = list(state.get("conversation_history") or [])
            history.append({"role": "assistant", "content": message})

            return {
                "response": message,
                "conversation_history": history,
                "error": None,
            }
        except Exception as exc:
            LOGGER.exception("Response generation failed: %s", exc)
            fallback = "Sorry, something went wrong. Please try again."
            history = list(state.get("conversation_history") or [])
            history.append({"role": "assistant", "content": fallback})
            return {
                "response": fallback,
                "conversation_history": history,
                "error": str(exc),
            }

    return response_node
