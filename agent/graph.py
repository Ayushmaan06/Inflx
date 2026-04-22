from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Tuple

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from agent.nodes.intent import build_intent_node
from agent.nodes.lead import build_lead_node
from agent.nodes.rag import build_rag_node
from agent.nodes.response import build_response_node
from agent.nodes.tool import build_tool_node
from agent.state import AgentState
from utils.embeddings import KnowledgeBaseRetriever
from utils.llm import get_llm

LOGGER = logging.getLogger(__name__)
KNOWLEDGE_PATH = Path(__file__).resolve().parents[1] / "knowledge" / "autostream.json"


def create_agent(session_id: str = "default-session") -> Tuple[Any, Dict[str, Dict[str, str]]]:
    """Build and compile the LangGraph application for the AutoStream agent."""
    llm = get_llm()
    retriever = KnowledgeBaseRetriever(KNOWLEDGE_PATH)

    workflow = StateGraph(AgentState)

    def input_node(state: AgentState) -> AgentState:
        try:
            user_message = (state.get("user_message") or "").strip()
            history = list(state.get("conversation_history") or [])

            if user_message:
                history.append({"role": "user", "content": user_message})

            return {
                "conversation_history": history,
                "retrieved_context": [],
                "response": "",
                "tool_executed": False,
                "should_run_tool": False,
                "tool_result": None,
                "error": None,
            }
        except Exception as exc:
            LOGGER.exception("Input node failed: %s", exc)
            return {
                "error": str(exc),
                "response": "Sorry, something went wrong while reading your message.",
            }

    intent_node = build_intent_node(llm)
    rag_node = build_rag_node(retriever, llm)
    lead_node = build_lead_node()
    tool_node = build_tool_node()
    response_node = build_response_node(llm)

    workflow.add_node("input", input_node)
    workflow.add_node("intent_classifier", intent_node)
    workflow.add_node("rag_retrieval", rag_node)
    workflow.add_node("lead_manager", lead_node)
    workflow.add_node("tool_execution", tool_node)
    workflow.add_node("response_generator", response_node)

    workflow.add_edge(START, "input")
    workflow.add_edge("input", "intent_classifier")

    def route_from_intent(state: AgentState) -> str:
        if bool(state.get("lead_in_progress")):
            return "high_intent"
        if state.get("intent") == "product_query":
            return "product_query"
        if state.get("intent") == "high_intent":
            return "high_intent"
        return "greeting"

    workflow.add_conditional_edges(
        "intent_classifier",
        route_from_intent,
        {
            "product_query": "rag_retrieval",
            "high_intent": "lead_manager",
            "greeting": "response_generator",
        },
    )

    workflow.add_edge("rag_retrieval", "response_generator")

    def route_from_lead(state: AgentState) -> str:
        if bool(state.get("should_run_tool")) and bool(state.get("lead_complete")):
            return "execute_tool"
        return "ask_next"

    workflow.add_conditional_edges(
        "lead_manager",
        route_from_lead,
        {
            "execute_tool": "tool_execution",
            "ask_next": "response_generator",
        },
    )

    workflow.add_edge("tool_execution", "response_generator")
    workflow.add_edge("response_generator", END)

    app = workflow.compile(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": session_id}}
    return app, config
