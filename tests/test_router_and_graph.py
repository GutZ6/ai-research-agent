from app.router import CostTracker, choose_tier
from app.graph.workflow import build_workflow


def test_choose_tier_small_for_simple_query():
    assert choose_tier("What is the default port for PostgreSQL?") == "small"


def test_choose_tier_frontier_for_complex_query():
    task = "Compare the trade-offs between pgvector and Qdrant for production RAG architecture."
    assert choose_tier(task) == "frontier"


def test_choose_tier_respects_force_tier():
    assert choose_tier("Simple question", force_tier="frontier") == "frontier"
    assert choose_tier("Compare architecture trade-offs", force_tier="small") == "small"


def test_cost_tracker_accumulates_correctly():
    tracker = CostTracker()
    c1 = tracker.record("small", input_tokens=1_000_000, output_tokens=0)
    c2 = tracker.record("frontier", input_tokens=0, output_tokens=1_000_000)
    assert c1 > 0
    assert c2 > c1
    assert len(tracker.calls) == 2
    assert tracker.total_usd == c1 + c2


def test_workflow_compiles_without_checkpointer():
    agent = build_workflow(checkpointer=None)
    assert agent is not None