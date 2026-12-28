import json
from langchain_core.messages import HumanMessage, SystemMessage
from app.config import settings
from app.graph.state import AgentState
from app.router import CostTracker, choose_tier, get_llm
from app.tools.search import web_search


def _extract_tokens(response) -> tuple[int, int]:
    meta = getattr(response, "usage_metadata", None) or {}
    in_tok = int(meta.get("input_tokens", 0))
    out_tok = int(meta.get("output_tokens", 0))
    return in_tok, out_tok


def _record_call(state: AgentState, tier: str, response) -> tuple[float, list[dict]]:
    tracker = CostTracker(total_usd=state.get("total_cost_usd", 0.0), calls=list(state.get("call_log", [])))
    in_tok, out_tok = _extract_tokens(response)
    tracker.record(tier, in_tok, out_tok)
    return tracker.total_usd, tracker.calls


def _budget_exceeded(total_cost_usd: float) -> bool:
    return total_cost_usd >= settings.max_run_budget_usd


def plan_node(state: AgentState) -> dict:
    if _budget_exceeded(state.get("total_cost_usd", 0.0)):
        return {"status": "budget_exceeded", "error": "Max run budget exceeded before planning."}

    tier = choose_tier(state["task"], state.get("force_tier"))
    # Escalate to frontier on retry so stuck tasks don't loop on the small model
    if state.get("retries", 0) >= 1:
        tier = "frontier"
    llm = get_llm(tier)

    feedback = state.get("feedback", "")
    feedback_clause = f"\nPrevious verification feedback to address: {feedback}" if feedback else ""

    messages = [
        SystemMessage(
            content=(
                "You are a research planner. Break the user task into 2 to 3 short, specific search queries. "
                "Return ONLY a JSON array of strings, nothing else."
            )
        ),
        HumanMessage(content=f"Task: {state['task']}{feedback_clause}"),
    ]

    response = llm.invoke(messages)
    total_cost, call_log = _record_call(state, tier, response)

    raw = response.content if isinstance(response.content, str) else str(response.content)
    try:
        parsed = json.loads(raw.strip().removeprefix("```json").removesuffix("```").strip())
        queries = [str(q) for q in parsed][:3] if isinstance(parsed, list) else [state["task"]]
    except json.JSONDecodeError:
        queries = [state["task"]]

    return {
        "selected_tier": tier,
        "plan": queries,
        "total_cost_usd": total_cost,
        "call_log": call_log,
        "status": "running",
    }


def execute_tool_node(state: AgentState) -> dict:
    all_results: list[dict] = []
    for query in state.get("plan", []):
        hits = web_search(query, max_results=3)
        for hit in hits:
            hit["query"] = query
            all_results.append(hit)
    return {"search_results": all_results}


def verify_node(state: AgentState) -> dict:
    if _budget_exceeded(state.get("total_cost_usd", 0.0)):
        return {"status": "budget_exceeded", "verified": False, "error": "Max run budget exceeded before verify."}

    results = state.get("search_results", [])
    if not results or all(r.get("error") for r in results):
        retries = state.get("retries", 0) + 1
        feedback = "Search returned only errors or empty results. Broaden the queries."
        print(
            f"[verify] tier={state.get('selected_tier')} verified=False retries={retries} reason={feedback}",
            flush=True,
        )
        return {
            "verified": False,
            "feedback": feedback,
            "retries": retries,
        }

    # Verification stays on small model unless forced frontier to keep costs down
    verify_tier = state.get("force_tier") or "small"
    llm = get_llm(verify_tier)

    compact_results = "\n".join(
        f"- [{r.get('query', '')}] {r.get('title', '')}: {r.get('snippet', '')[:250]}"
        for r in results[:6]
    )

    messages = [
        SystemMessage(
            content=(
                "Evaluate whether the search snippets provide enough relevant info to answer the task. "
                'Return ONLY JSON: {"pass": true/false, "feedback": "short reason"}.'
            )
        ),
        HumanMessage(content=f"Task: {state['task']}\n\nResults:\n{compact_results}"),
    ]

    response = llm.invoke(messages)
    total_cost, call_log = _record_call(state, verify_tier, response)

    raw = response.content if isinstance(response.content, str) else str(response.content)
    try:
        verdict = json.loads(raw.strip().removeprefix("```json").removesuffix("```").strip())
        passed = bool(verdict.get("pass", True))
        feedback = str(verdict.get("feedback", ""))
    except json.JSONDecodeError:
        passed = True
        feedback = "Verifier output unparseable; proceeding with available evidence."

    retries = state.get("retries", 0)
    if not passed:
        retries += 1

    print(
        f"[verify] tier={state.get('selected_tier')} verified={passed} retries={retries} reason={feedback}",
        flush=True,
    )

    return {
        "verified": passed,
        "feedback": feedback,
        "retries": retries,
        "total_cost_usd": total_cost,
        "call_log": call_log,
    }


def synthesize_node(state: AgentState) -> dict:
    if _budget_exceeded(state.get("total_cost_usd", 0.0)):
        return {
            "status": "budget_exceeded",
            "final_answer": "Stopped before synthesis because max run budget was reached.",
        }

    tier = state.get("selected_tier") or choose_tier(state["task"], state.get("force_tier"))
    llm = get_llm(tier)

    evidence = "\n".join(
        f"- {r.get('title', '')} ({r.get('url', '')}): {r.get('snippet', '')}"
        for r in state.get("search_results", [])[:8]
    )

    messages = [
        SystemMessage(
            content=(
                "Synthesize a concise, grounded answer to the task using the provided evidence. "
                "If the evidence is incomplete or limited, explicitly say what is missing instead of inventing facts."
            )
        ),
        HumanMessage(content=f"Task: {state['task']}\n\nEvidence:\n{evidence}"),
    ]

    response = llm.invoke(messages)
    total_cost, call_log = _record_call(state, tier, response)
    answer = response.content if isinstance(response.content, str) else str(response.content)

    return {
        "final_answer": answer,
        "total_cost_usd": total_cost,
        "call_log": call_log,
        "status": "completed",
    }