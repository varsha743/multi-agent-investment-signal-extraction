from __future__ import annotations

import json
import logging

import config
from agents.llm import get_llm
from agents.state import AgentState
from prompts.templates import MEMO_GENERATION

logger = logging.getLogger(__name__)


def memo_agent(state: AgentState) -> dict:
    logs = list(state.get("agent_logs", []))
    logs.append("[Memo] Generating structured analyst report…")

    validated_signals = state.get("validated_signals", [])
    company = state.get("company", "unknown")
    time_period = state.get("time_period", "recent")

    if not validated_signals:
        memo = (
            f"# Investment Memo: {company}\n\n"
            "No validated signals were found for this query. "
            "This may indicate insufficient data coverage or an overly narrow search. "
            "Try broadening your query or ingesting additional data."
        )
        logs.append("[Memo] No signals available; generated placeholder memo.")
        return {"memo": memo, "agent_logs": logs}

    signals_text = json.dumps(validated_signals, indent=2)

    llm = get_llm()
    prompt = MEMO_GENERATION.format(
        company=company,
        time_period=time_period,
        signals=signals_text,
    )
    response = llm.invoke(prompt)
    memo = response.content if hasattr(response, "content") else str(response)

    logs.append("[Memo] Report generated successfully.")
    return {
        "memo": memo,
        "agent_logs": logs,
    }
