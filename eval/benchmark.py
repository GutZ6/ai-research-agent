import time
from app.graph.workflow import build_workflow

EVAL_TASKS = [
    "What is the default port for PostgreSQL?",
    "When was FastAPI first released?",
    "Compare the trade-offs between PostgreSQL pgvector and dedicated vector databases for production RAG architecture.",
    "Synthesize the key differences between optimistic and pessimistic locking in distributed job queues.",
    "What HTTP status code represents Too Many Requests?",
]


def run_mode(mode: str):
    force_tier = "frontier" if mode == "all-frontier" else None
    agent = build_workflow(checkpointer=None)

    passed = 0
    total_cost = 0.0
    total_retries = 0
    t0 = time.perf_counter()

    for idx, task in enumerate(EVAL_TASKS, start=1):
        state = {
            "run_id": f"{mode}-{idx}",
            "task": task,
            "force_tier": force_tier,
            "plan": [],
            "search_results": [],
            "draft_answer": "",
            "final_answer": "",
            "verified": False,
            "feedback": "",
            "retries": 0,
            "status": "running",
            "error": None,
            "selected_tier": "small",
            "total_cost_usd": 0.0,
            "call_log": [],
        }
        result = agent.invoke(state)
        if result.get("verified") or result.get("status") == "completed":
            passed += 1
        total_cost += result.get("total_cost_usd", 0.0)
        total_retries += result.get("retries", 0)

    elapsed = time.perf_counter() - t0
    return {
        "mode": mode,
        "tasks": len(EVAL_TASKS),
        "pass_rate": round((passed / len(EVAL_TASKS)) * 100, 1),
        "total_cost_usd": round(total_cost, 6),
        "avg_retries": round(total_retries / len(EVAL_TASKS), 2),
        "elapsed_s": round(elapsed, 2),
    }


def main():
    print("Running benchmark: all-frontier vs routed...\n")
    frontier_stats = run_mode("all-frontier")
    routed_stats = run_mode("routed")

    header = f"{'Mode':<15} {'Pass %':<10} {'Cost (USD)':<14} {'Avg Retries':<13} {'Time (s)':<10}"
    print(header)
    print("-" * len(header))
    for s in (frontier_stats, routed_stats):
        print(
            f"{s['mode']:<15} {s['pass_rate']:<10} {s['total_cost_usd']:<14.6f} "
            f"{s['avg_retries']:<13} {s['elapsed_s']:<10}"
        )

    if frontier_stats["total_cost_usd"] > 0:
        savings = (
            (frontier_stats["total_cost_usd"] - routed_stats["total_cost_usd"])
            / frontier_stats["total_cost_usd"]
            * 100
        )
        print(f"\nEstimated cost savings with routing: {savings:.1f}%")


if __name__ == "__main__":
    main()