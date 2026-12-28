import argparse
import json
import math
import time
from pathlib import Path
from app.graph.workflow import build_workflow

EVAL_TASKS = [
    # Easy / single-fact lookups (should stay on small)
    "What is the default port for PostgreSQL?",
    "When was FastAPI first released?",
    "What HTTP status code represents Too Many Requests?",
    "What is the default port for Redis?",
    "Which SQL clause filters grouped rows after GROUP BY?",
    "What does HMAC stand for in webhook security?",
    "What is the time complexity of binary search on a sorted array?",
    "Which HTTP method is defined as idempotent for replacing a resource?",
    "What is the default TTL for a standard DNS record typically measured in?",
    "In Python, what library is commonly used for schema validation in FastAPI?",
    # Medium / conceptual explanations
    "Explain how Reciprocal Rank Fusion (RRF) combines dense and sparse retrieval scores.",
    "Why is exponential backoff with jitter used in webhook delivery retries?",
    "What is the difference between a process and a thread in operating systems?",
    "Explain how HTTP/2 multiplexing reduces head-of-line blocking compared to HTTP/1.1.",
    "How does PostgreSQL MVCC avoid blocking reads during concurrent writes?",
    # Hard / multi-hop & architecture trade-offs (good candidates for frontier or escalation)
    "Compare the trade-offs between PostgreSQL pgvector and dedicated vector databases for production RAG architecture.",
    "Synthesize the key differences between optimistic and pessimistic locking in distributed job queues.",
    "Compare stateless JWT authentication versus server-side opaque sessions for horizontal API scaling.",
    "Evaluate the latency, cost, and accuracy trade-offs between cross-encoder reranking and bi-encoder retrieval in RAG.",
    "Compare event-driven webhook architectures versus polling for third-party payment integrations.",
    "Analyze the trade-offs between write-through and write-back caching strategies under heavy write workloads.",
    "Compare LangGraph checkpointing in PostgreSQL versus Redis for durable multi-step AI agent workflows.",
    "Explain the CAP theorem trade-offs when choosing between PostgreSQL and Cassandra for a multi-region system.",
    "Compare vertical scaling versus horizontal sharding for a time-series metrics database.",
    "Compare idempotency keys stored in Redis versus a unique database constraint for preventing duplicate webhook processing.",
]

RESULTS_DIR = Path("eval")


def results_path(mode: str) -> Path:
    safe = mode.replace("-", "_")
    return RESULTS_DIR / f"results_{safe}.jsonl"


def load_completed(mode: str) -> dict[int, dict]:
    path = results_path(mode)
    if not path.exists():
        return {}
    records: dict[int, dict] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            records[row["idx"]] = row
    return records


def append_record(mode: str, record: dict) -> None:
    path = results_path(mode)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    idx = max(0, math.ceil((pct / 100) * len(sorted_vals)) - 1)
    return sorted_vals[idx]


def run_mode(mode: str, sleep_s: float = 1.0) -> None:
    force_tier = "frontier" if mode == "all-frontier" else None
    completed = load_completed(mode)
    n = len(EVAL_TASKS)
    print(f"Running mode='{mode}' (N={n}, already completed={len(completed)}/{n})...", flush=True)

    if len(completed) == n:
        print(f"  All {n} tasks already saved in {results_path(mode)}.", flush=True)
        return

    agent = build_workflow(checkpointer=None)

    for idx, task in enumerate(EVAL_TASKS, start=1):
        if idx in completed:
            continue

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

        t0 = time.perf_counter()
        try:
            result = agent.invoke(state)
        except Exception as e:
            print(
                f"  [{mode}] {idx:02d}/{n} ERROR: {type(e).__name__}: {e}\n"
                f"  Progress saved in {results_path(mode)}. Re-run the command to resume from task {idx}.",
                flush=True,
            )
            return

        dt = time.perf_counter() - t0
        ok = bool(result.get("verified"))
        retries = int(result.get("retries", 0))
        cost = float(result.get("total_cost_usd", 0.0))
        calls = result.get("call_log", [])
        started_tier = calls[0].get("tier") if calls else result.get("selected_tier", "small")

        record = {
            "idx": idx,
            "task": task,
            "passed": ok,
            "cost_usd": round(cost, 6),
            "retries": retries,
            "latency_s": round(dt, 2),
            "started_tier": started_tier,
            "escalated": started_tier == "small" and retries >= 1,
        }
        append_record(mode, record)

        status_label = "PASS" if ok else "FAIL"
        print(
            f"  [{mode}] {idx:02d}/{n} {status_label} "
            f"| {dt:.1f}s | tier={started_tier} | retries={retries} | ${cost:.5f} | {task[:42]}...",
            flush=True,
        )
        time.sleep(sleep_s)

    print(f"Finished mode='{mode}'. Saved to {results_path(mode)}.", flush=True)


def summarize(mode: str) -> dict | None:
    completed = load_completed(mode)
    if not completed:
        return None
    rows = [completed[k] for k in sorted(completed)]
    n = len(rows)
    passed = sum(1 for r in rows if r["passed"])
    total_cost = sum(r["cost_usd"] for r in rows)
    total_retries = sum(r["retries"] for r in rows)
    latencies = [r["latency_s"] for r in rows]
    total_time = sum(latencies)
    started_small = sum(1 for r in rows if r["started_tier"] == "small")
    escalated_tasks = [f"[{r['idx']}] {r['task'][:60]}..." for r in rows if r["escalated"]]
    failed_tasks = [f"[{r['idx']}] {r['task'][:60]}..." for r in rows if not r["passed"]]

    return {
        "mode": mode,
        "n": n,
        "passed": passed,
        "pass_rate": round((passed / n) * 100, 1),
        "total_cost_usd": round(total_cost, 6),
        "cost_per_pass": round(total_cost / passed, 6) if passed else 0.0,
        "avg_retries": round(total_retries / n, 2),
        "elapsed_s": round(total_time, 2),
        "p50_s": round(percentile(latencies, 50), 2),
        "p95_s": round(percentile(latencies, 95), 2),
        "small_pct": round((started_small / n) * 100, 1),
        "escalated": len(escalated_tasks),
        "escalated_tasks": escalated_tasks,
        "failed_tasks": failed_tasks,
    }


def print_report() -> None:
    frontier_stats = summarize("all-frontier")
    routed_stats = summarize("routed")

    if not frontier_stats and not routed_stats:
        print("No saved benchmark results found in eval/results_*.jsonl yet.")
        return

    header = (
        f"{'Mode':<14} {'N':<4} {'Pass %':<8} {'Cost (USD)':<12} {'$/Pass':<11} "
        f"{'Retries':<9} {'Time(s)':<9} {'p50(s)':<8} {'p95(s)':<8} "
        f"{'Small%':<8} {'Escalated'}"
    )
    print(header)
    print("-" * len(header))
    for s in (frontier_stats, routed_stats):
        if not s:
            continue
        print(
            f"{s['mode']:<14} {s['n']:<4} {s['pass_rate']:<8} {s['total_cost_usd']:<12.6f} {s['cost_per_pass']:<11.6f} "
            f"{s['avg_retries']:<9} {s['elapsed_s']:<9} {s['p50_s']:<8} {s['p95_s']:<8} "
            f"{s['small_pct']:<8} {s['escalated']}"
        )

    if frontier_stats and routed_stats and frontier_stats["cost_per_pass"] > 0 and routed_stats["cost_per_pass"] > 0:
        eff_savings = (
            (frontier_stats["cost_per_pass"] - routed_stats["cost_per_pass"])
            / frontier_stats["cost_per_pass"]
        ) * 100
        print(f"\nEffective cost savings per passed task: {eff_savings:.1f}%")

    if routed_stats and routed_stats["escalated_tasks"]:
        print("\nRouted tasks that escalated to frontier:")
        for t in routed_stats["escalated_tasks"]:
            print(f"  - {t}")
    if routed_stats and routed_stats["failed_tasks"]:
        print("\nRouted tasks that failed verification:")
        for t in routed_stats["failed_tasks"]:
            print(f"  - {t}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Resumable benchmark for ai-research-agent")
    parser.add_argument(
        "--mode",
        choices=["all-frontier", "routed", "report", "all"],
        default="all",
        help="Run a specific mode, print the saved report, or run both modes + report.",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=1.0,
        help="Seconds to sleep between tasks (helps avoid 429 rate limits).",
    )
    args = parser.parse_args()

    if args.mode == "all":
        run_mode("all-frontier", sleep_s=args.sleep)
        print("", flush=True)
        run_mode("routed", sleep_s=args.sleep)
        print("", flush=True)
        print_report()
    elif args.mode in ("all-frontier", "routed"):
        run_mode(args.mode, sleep_s=args.sleep)
        print("", flush=True)
        print_report()
    else:
        print_report()


if __name__ == "__main__":
    main()