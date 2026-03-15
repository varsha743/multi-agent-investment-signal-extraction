from __future__ import annotations

import json
import logging

import config
from agents.llm import get_llm
from agents.state import AgentState
from prompts.templates import EXTRACT_QUERY_PARAMS
from vectorstore.store import VectorStore

logger = logging.getLogger(__name__)


def _parse_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1].rsplit("```", 1)[0]
    return json.loads(text)


def retriever_agent(state: AgentState) -> dict:
    logs = list(state.get("agent_logs", []))
    logs.append("[Retriever] Starting document retrieval…")

    query = state["query"]
    llm = get_llm()

    prompt = EXTRACT_QUERY_PARAMS.format(query=query)
    response = llm.invoke(prompt)
    raw = response.content if hasattr(response, "content") else str(response)

    try:
        params = _parse_json(raw)
    except (json.JSONDecodeError, Exception):
        logger.warning("Failed to parse LLM response for query params: %s", raw)
        params = {"company": "unknown", "time_period": "recent"}

    company = params.get("company", "unknown")
    time_period = params.get("time_period", "recent")
    logs.append(f"[Retriever] Extracted: company={company}, time_period={time_period}")

    store = VectorStore()
    filter_dict = None
    if company and company.lower() != "unknown":
        filter_dict = {"company": {"$eq": company}}

    results = store.similarity_search(
        query=query,
        k=config.TOP_K_PASSAGES * 3,
        filter_dict=filter_dict,
    )

    if not results and filter_dict:
        logs.append("[Retriever] No results with company filter; retrying without filter…")
        results = store.similarity_search(query=query, k=config.TOP_K_PASSAGES * 3)

    logs.append(f"[Retriever] Retrieved {len(results)} document chunks.")
    return {
        "company": company,
        "time_period": time_period,
        "retrieved_docs": results,
        "agent_logs": logs,
    }
