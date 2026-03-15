from langgraph.graph import END, StateGraph

from agents.critic_agent import critic_agent
from agents.memo_agent import memo_agent
from agents.reader_agent import reader_agent
from agents.retriever_agent import retriever_agent
from agents.sentiment_agent import sentiment_agent
from agents.state import AgentState


def build_graph() -> StateGraph:
    workflow = StateGraph(AgentState)

    workflow.add_node("retriever", retriever_agent)
    workflow.add_node("reader", reader_agent)
    workflow.add_node("sentiment", sentiment_agent)
    workflow.add_node("critic", critic_agent)
    workflow.add_node("memo", memo_agent)

    workflow.set_entry_point("retriever")
    workflow.add_edge("retriever", "reader")
    workflow.add_edge("reader", "sentiment")
    workflow.add_edge("sentiment", "critic")
    workflow.add_edge("critic", "memo")
    workflow.add_edge("memo", END)

    return workflow.compile()


graph = build_graph()
