from __future__ import annotations

from typing import TypedDict


class AgentState(TypedDict, total=False):
    query: str
    company: str
    time_period: str
    retrieved_docs: list[dict]
    passages: list[str]
    signals: list[dict]
    validated_signals: list[dict]
    memo: str
    agent_logs: list[str]
