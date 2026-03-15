from __future__ import annotations

import json
import logging

import config
from agents.llm import get_llm
from agents.state import AgentState
from prompts.templates import SENTIMENT_ANALYSIS

logger = logging.getLogger(__name__)


def _parse_json_array(text: str) -> list[dict]:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1].rsplit("```", 1)[0]
    start = text.find("[")
    end = text.rfind("]")
    if start != -1 and end != -1:
        text = text[start : end + 1]
    return json.loads(text)


def sentiment_agent(state: AgentState) -> dict:
    logs = list(state.get("agent_logs", []))
    logs.append("[Sentiment] Analyzing tone, risk signals, and forward-looking statements…")

    passages = state.get("passages", [])
    company = state.get("company", "unknown")

    if not passages:
        logs.append("[Sentiment] No passages to analyze.")
        return {"signals": [], "agent_logs": logs}

    passages_text = "\n\n---\n\n".join(
        f"Passage {i+1}:\n{p}" for i, p in enumerate(passages)
    )

    llm = get_llm()
    prompt = SENTIMENT_ANALYSIS.format(company=company, passages=passages_text)
    response = llm.invoke(prompt)
    raw = response.content if hasattr(response, "content") else str(response)

    try:
        signals = _parse_json_array(raw)
    except (json.JSONDecodeError, Exception):
        logger.warning("Failed to parse sentiment signals: %s", raw[:500])
        signals = [
            {
                "category": "unknown",
                "signal": "LLM returned unstructured analysis",
                "evidence": raw[:300],
                "severity": "medium",
            }
        ]

    logs.append(f"[Sentiment] Extracted {len(signals)} signals.")
    return {
        "signals": signals,
        "agent_logs": logs,
    }
