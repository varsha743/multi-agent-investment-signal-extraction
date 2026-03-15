from __future__ import annotations

import logging

import config
from agents.state import AgentState
from vectorstore.store import VectorStore

logger = logging.getLogger(__name__)


def reader_agent(state: AgentState) -> dict:
    logs = list(state.get("agent_logs", []))
    logs.append("[Reader] Extracting relevant passages via RAG…")

    query = state["query"]
    retrieved_docs = state.get("retrieved_docs", [])

    if not retrieved_docs:
        logs.append("[Reader] No retrieved docs; performing fresh similarity search…")
        store = VectorStore()
        results = store.similarity_search(query=query, k=config.TOP_K_PASSAGES)
        passages = [r["text"] for r in results]
    else:
        scored = sorted(retrieved_docs, key=lambda d: d.get("score", 0), reverse=True)
        passages = [d["text"] for d in scored[: config.TOP_K_PASSAGES]]

    logs.append(f"[Reader] Selected top {len(passages)} passages.")
    return {
        "passages": passages,
        "agent_logs": logs,
    }
