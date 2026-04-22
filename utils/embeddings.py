from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from utils.llm import ensure_google_api_key


class KnowledgeBaseRetriever:
    """Build and query a FAISS index from a local knowledge file."""

    def __init__(self, knowledge_path: Path) -> None:
        self.knowledge_path = knowledge_path
        self.vector_store = self._build_vector_store()

    def _build_vector_store(self) -> FAISS:
        ensure_google_api_key()
        if not self.knowledge_path.exists():
            raise FileNotFoundError(f"Knowledge base not found: {self.knowledge_path}")

        with self.knowledge_path.open("r", encoding="utf-8") as file:
            payload = json.load(file)

        docs = self._json_to_documents(payload)
        splitter = RecursiveCharacterTextSplitter(chunk_size=220, chunk_overlap=40)
        chunks = splitter.split_documents(docs)

        embeddings = GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001",
            task_type="retrieval_document",
        )
        return FAISS.from_documents(chunks, embeddings)

    @staticmethod
    def _json_to_documents(payload: dict) -> List[Document]:
        product = payload.get("product", "AutoStream")
        docs: List[Document] = []

        for plan in payload.get("plans", []):
            feature_text = ", ".join(plan.get("features", []))
            docs.append(
                Document(
                    page_content=(
                        f"{product} {plan.get('name', 'Plan')} plan costs {plan.get('price', 'N/A')}. "
                        f"Features: {feature_text}."
                    ),
                    metadata={"type": "plan", "plan": plan.get("name", "unknown")},
                )
            )

        for policy in payload.get("policies", []):
            docs.append(
                Document(
                    page_content=f"Policy: {policy}",
                    metadata={"type": "policy"},
                )
            )

        return docs

    def retrieve(self, query: str, k: int = 3) -> List[Tuple[Document, float]]:
        """Return top-k similarity results as (document, distance-score)."""
        if not query.strip():
            return []
        return self.vector_store.similarity_search_with_score(query, k=k)
