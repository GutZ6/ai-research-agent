from typing import Literal, TypedDict


class AgentState(TypedDict):
    run_id: str
    task: str
    force_tier: Literal["small", "frontier"] | None

    # Execution state
    plan: list[str]
    search_results: list[dict]
    draft_answer: str
    final_answer: str

    # Reliability & verification
    verified: bool
    feedback: str
    retries: int
    status: Literal["running", "completed", "failed", "budget_exceeded"]
    error: str | None

    # Routing & cost accounting
    selected_tier: Literal["small", "frontier"]
    total_cost_usd: float
    call_log: list[dict]