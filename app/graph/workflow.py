from langgraph.graph import END, START, StateGraph
from app.config import settings
from app.graph.nodes import execute_tool_node, plan_node, synthesize_node, verify_node
from app.graph.state import AgentState


def _route_after_verify(state: AgentState) -> str:
    if state.get("status") == "budget_exceeded":
        return END
    if state.get("verified"):
        return "synthesize"
    if state.get("retries", 0) <= settings.max_retries:
        return "plan"
    return "synthesize"


def _route_after_plan(state: AgentState) -> str:
    if state.get("status") == "budget_exceeded":
        return END
    return "execute_tool"


def build_workflow(checkpointer=None):
    graph = StateGraph(AgentState)

    graph.add_node("plan", plan_node)
    graph.add_node("execute_tool", execute_tool_node)
    graph.add_node("verify", verify_node)
    graph.add_node("synthesize", synthesize_node)

    graph.add_edge(START, "plan")
    graph.add_conditional_edges("plan", _route_after_plan, {"execute_tool": "execute_tool", END: END})
    graph.add_edge("execute_tool", "verify")
    graph.add_conditional_edges(
        "verify",
        _route_after_verify,
        {"plan": "plan", "synthesize": "synthesize", END: END},
    )
    graph.add_edge("synthesize", END)

    return graph.compile(checkpointer=checkpointer)