from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.db import close_pool, init_checkpointer
from app.graph.workflow import build_workflow

_agent = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _agent
    checkpointer = init_checkpointer()
    _agent = build_workflow(checkpointer=checkpointer)
    yield
    close_pool()


app = FastAPI(title="AI Research Agent", version="0.1.0", lifespan=lifespan)


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


class RunRequest(BaseModel):
    task: str = Field(..., min_length=3, description="Research task or question")
    force_tier: Literal["small", "frontier"] | None = None


class RunResponse(BaseModel):
    run_id: str
    status: str
    selected_tier: str | None = None
    verified: bool | None = None
    retries: int = 0
    total_cost_usd: float = 0.0
    final_answer: str | None = None
    plan: list[str] = []
    error: str | None = None


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/runs", response_model=RunResponse)
def create_run(payload: RunRequest):
    if _agent is None:
        raise HTTPException(status_code=503, detail="Agent workflow not initialized")

    run_id = str(uuid4())
    config = {"configurable": {"thread_id": run_id}}

    initial_state = {
        "run_id": run_id,
        "task": payload.task,
        "force_tier": payload.force_tier,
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

    result = _agent.invoke(initial_state, config=config)

    return RunResponse(
        run_id=run_id,
        status=result.get("status", "completed"),
        selected_tier=result.get("selected_tier"),
        verified=result.get("verified"),
        retries=result.get("retries", 0),
        total_cost_usd=round(result.get("total_cost_usd", 0.0), 6),
        final_answer=result.get("final_answer"),
        plan=result.get("plan", []),
        error=result.get("error"),
    )


@app.get("/runs/{run_id}", response_model=RunResponse)
def get_run(run_id: str):
    if _agent is None:
        raise HTTPException(status_code=503, detail="Agent workflow not initialized")

    config = {"configurable": {"thread_id": run_id}}
    snapshot = _agent.get_state(config)
    if not snapshot or not snapshot.values:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")

    state = snapshot.values
    return RunResponse(
        run_id=run_id,
        status=state.get("status", "unknown"),
        selected_tier=state.get("selected_tier"),
        verified=state.get("verified"),
        retries=state.get("retries", 0),
        total_cost_usd=round(state.get("total_cost_usd", 0.0), 6),
        final_answer=state.get("final_answer"),
        plan=state.get("plan", []),
        error=state.get("error"),
    )