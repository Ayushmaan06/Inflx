from __future__ import annotations

import logging

from agent.state import AgentState

LOGGER = logging.getLogger(__name__)


def mock_lead_capture(name: str, email: str, platform: str) -> None:
    """Mock lead API call required by the assignment."""
    print(f"Lead captured successfully: {name}, {email}, {platform}")


def build_tool_node():
    """Create tool execution node with strict readiness checks."""

    def tool_node(state: AgentState) -> AgentState:
        try:
            if not state.get("should_run_tool"):
                return {"tool_executed": False, "error": None}

            name = state.get("user_name")
            email = state.get("user_email")
            platform = state.get("user_platform")

            if not all([name, email, platform]):
                return {
                    "tool_executed": False,
                    "should_run_tool": False,
                    "error": "Lead data incomplete. Tool execution skipped.",
                }

            mock_lead_capture(name=name, email=email, platform=platform)
            return {
                "tool_executed": True,
                "tool_result": f"Lead captured successfully: {name}, {email}, {platform}",
                "should_run_tool": False,
                "lead_in_progress": False,
                "lead_complete": True,
                "error": None,
            }
        except Exception as exc:
            LOGGER.exception("Tool execution failed: %s", exc)
            return {
                "tool_executed": False,
                "should_run_tool": False,
                "error": str(exc),
            }

    return tool_node
