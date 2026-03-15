from __future__ import annotations

import json
import logging

import config
from agents.llm import get_llm
from agents.state import AgentState
from prompts.templates import CRITIC_VALIDATION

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


def critic_agent(state: AgentState) -> dict:
    logs = list(state.get("agent_logs", []))
    logs.append("[Critic] Cross-validating extracted signals…")

    signals = state.get("signals", [])
    passages = state.get("passages", [])
    company = state.get("company", "unknown")

    if not signals:
        logs.append("[Critic] No signals to validate.")
        return {"validated_signals": [], "agent_logs": logs}

    signals_text = json.dumps(signals, indent=2)
    passages_text = "\n\n---\n\n".join(
        f"Passage {i+1}:\n{p}" for i, p in enumerate(passages)
    )

    llm = get_llm()
    prompt = CRITIC_VALIDATION.format(
        company=company,
        signals=signals_text,
        passages=passages_text,
    )
    response = llm.invoke(prompt)
    raw = response.content if hasattr(response, "content") else str(response)

    try:
        validated = _parse_json_array(raw)
    except (json.JSONDecodeError, Exception):
        logger.warning("Failed to parse critic validation: %s", raw[:500])
        validated = [
            {**s, "confidence": 0.5, "validation_note": "Could not auto-validate"}
            for s in signals
        ]

    high_confidence = [s for s in validated if s.get("confidence", 0) >= 0.3]
    logs.append(
        f"[Critic] Validated {len(high_confidence)}/{len(validated)} signals "
        f"(removed {len(validated) - len(high_confidence)} low-confidence)."
    )
    return {
        "validated_signals": high_confidence,
        "agent_logs": logs,
    }
