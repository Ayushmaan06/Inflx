from __future__ import annotations

import logging
from typing import List

from langchain_core.prompts import ChatPromptTemplate

from agent.state import AgentState
from utils.embeddings import KnowledgeBaseRetriever
from utils.llm import invoke_with_retry

LOGGER = logging.getLogger(__name__)

RELEVANCE_PROMPT = ChatPromptTemplate.from_template(
    """
Determine if the context can answer the user query with explicit facts.
Return only one word: relevant or irrelevant.

Query: {query}
Context:
{context}
""".strip()
)


def build_rag_node(retriever: KnowledgeBaseRetriever, llm):
    """Create RAG retrieval node with relevance gating."""

    def rag_node(state: AgentState) -> AgentState:
        try:
            if state.get("intent") != "product_query":
                return {"retrieved_context": [], "error": None}

            query = (state.get("user_message") or "").strip()
            results = retriever.retrieve(query=query, k=3)
            if not results:
                return {"retrieved_context": []}

            contexts: List[str] = [doc.page_content for doc, _ in results]
            context_blob = "\n\n".join(contexts)

            relevance = invoke_with_retry(
                llm,
                RELEVANCE_PROMPT.format(query=query, context=context_blob),
            ).content
            verdict = str(relevance).strip().lower().split()[0]

            if verdict != "relevant":
                return {"retrieved_context": []}

            return {"retrieved_context": contexts, "error": None}
        except Exception as exc:
            LOGGER.exception("RAG retrieval failed: %s", exc)
            return {
                "retrieved_context": [],
                "error": str(exc),
            }

    return rag_node
