from __future__ import annotations

import logging
import re
from typing import Optional

from agent.state import AgentState, MissingField

LOGGER = logging.getLogger(__name__)
EMAIL_REGEX = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
KNOWN_PLATFORMS = [
    "YouTube",
    "Instagram",
    "TikTok",
    "LinkedIn",
    "Facebook",
    "Twitch",
    "X",
]


def _extract_email(text: str) -> Optional[str]:
    match = EMAIL_REGEX.search(text)
    return match.group(0) if match else None


def _extract_platform(text: str) -> Optional[str]:
    lowered = text.lower()
    for platform in KNOWN_PLATFORMS:
        if platform.lower() in lowered:
            return platform
    return None


def _extract_explicit_name(text: str) -> Optional[str]:
    patterns = [
        r"(?:my name is|i am|i'm)\s+([A-Za-z][A-Za-z\s'-]{1,60})",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return match.group(1).strip().title()
    return None


def _normalize_name(text: str) -> Optional[str]:
    candidate = text.strip().strip(".,! ")
    if not candidate or "@" in candidate:
        return None
    if len(candidate) > 60:
        return None
    return candidate.title()


def _first_missing_field(name: Optional[str], email: Optional[str], platform: Optional[str]) -> Optional[MissingField]:
    if not name:
        return "name"
    if not email:
        return "email"
    if not platform:
        return "platform"
    return None


def build_lead_node():
    """Create lead qualification node with strict one-by-one data collection."""

    def lead_node(state: AgentState) -> AgentState:
        try:
            lead_in_progress = bool(state.get("lead_in_progress"))
            intent = state.get("intent")

            if intent != "high_intent" and not lead_in_progress:
                return {
                    "should_run_tool": False,
                    "lead_complete": bool(state.get("lead_complete", False)),
                    "error": None,
                }

            name = state.get("user_name")
            email = state.get("user_email")
            platform = state.get("user_platform")
            message = (state.get("user_message") or "").strip()
            previous_missing = state.get("missing_field")

            # If we already asked for a specific field, treat this turn as answer to that field.
            if lead_in_progress and previous_missing:
                if previous_missing == "name" and not name:
                    name = _normalize_name(message)
                elif previous_missing == "email" and not email:
                    email = _extract_email(message)
                elif previous_missing == "platform" and not platform:
                    platform = _extract_platform(message) or message.strip().title()
            else:
                # On first high-intent turn, opportunistically capture explicit details.
                name = name or _extract_explicit_name(message)
                email = email or _extract_email(message)
                platform = platform or _extract_platform(message)

            missing_field = _first_missing_field(name=name, email=email, platform=platform)
            lead_complete = missing_field is None

            return {
                "user_name": name,
                "user_email": email,
                "user_platform": platform,
                "missing_field": missing_field,
                "lead_complete": lead_complete,
                "lead_in_progress": not lead_complete,
                "should_run_tool": lead_complete,
                "error": None,
            }
        except Exception as exc:
            LOGGER.exception("Lead management failed: %s", exc)
            return {
                "should_run_tool": False,
                "lead_complete": False,
                "error": str(exc),
            }

    return lead_node
