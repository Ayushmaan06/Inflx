from __future__ import annotations

from typing import Dict, List, Literal, Optional, TypedDict

IntentLabel = Literal["greeting", "product_query", "high_intent"]
MissingField = Literal["name", "email", "platform"]


class AgentState(TypedDict, total=False):
    user_message: str
    intent: IntentLabel
    retrieved_context: List[str]
    response: str
    user_name: Optional[str]
    user_email: Optional[str]
    user_platform: Optional[str]
    lead_complete: bool
    lead_in_progress: bool
    missing_field: Optional[MissingField]
    should_run_tool: bool
    tool_executed: bool
    tool_result: Optional[str]
    conversation_history: List[Dict[str, str]]
    error: Optional[str]


def initial_state() -> AgentState:
    """Return a default state shape for readability and local testing."""
    return {
        "intent": "greeting",
        "retrieved_context": [],
        "response": "",
        "user_name": None,
        "user_email": None,
        "user_platform": None,
        "lead_complete": False,
        "lead_in_progress": False,
        "missing_field": None,
        "should_run_tool": False,
        "tool_executed": False,
        "tool_result": None,
        "conversation_history": [],
        "error": None,
    }
