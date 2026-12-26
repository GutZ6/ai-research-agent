# AI Research Agent

A FastAPI + LangGraph research agent with complexity-based model routing, web search (`ddgs`), verification retries with escalation to a frontier model, and PostgreSQL (Neon) checkpointing.

## Benchmark: All-Frontier vs. Routed (with Escalation on Retry)

Evaluated on 5 research tasks (`eval/benchmark.py`) using Groq (`openai/gpt-oss-120b` frontier vs. `openai/gpt-oss-20b` small) with DuckDuckGo web search (`ddgs`). In `routed` mode, simple tasks start on `small`, verification stays on `small`, and any failed attempt escalates to `frontier` on retry (`retries >= 1`).

| Mode | Pass Rate | Total Cost (USD) | Cost / Passed Task | Avg Retries | Total Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `all-frontier` | 100.0% | $0.086840 | $0.017368 | 0.4 | 89.77 |
| `routed` (escalate on retry) | 100.0% | $0.050772 | $0.010154 | 0.2 | 63.27 |

- **Cost savings:** **41.5%** lower total and per-passed-task cost.
- **Latency:** **29.5%** faster total runtime (`89.77s` → `63.27s`).
- **Note on sample size:** `N=5` tasks is a small smoke-test benchmark; retry counts and latency fluctuate with live search snippets and LLM variance, so these numbers are directional.

## Running Locally

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
python -m eval.benchmark
pytest