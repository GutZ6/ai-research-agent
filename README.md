# AI Research Agent

A FastAPI + LangGraph research agent with complexity-based model routing, web search (`ddgs`), verification retries with cascading escalation to a frontier model, and PostgreSQL (Neon) checkpointing.

**Live Demo:** [ai-research-agent-z6hm.onrender.com](https://ai-research-agent-z6hm.onrender.com)  
*(Hosted on Render free tier — first request after inactivity may take ~50s to wake up.)*

## Architecture Overview

- **Complexity Routing:** Simple queries start on a fast, low-cost `small` model (`openai/gpt-oss-20b`); complex queries route directly to the `frontier` model (`openai/gpt-oss-120b`).
- **Verification & Escalation:** Outputs are verified on `small`. Any failed verification automatically retries and escalates to `frontier` (`retries >= 1`).
- **Live Web Search:** Real-time search powered by DuckDuckGo (`ddgs`).
- **Checkpointing:** Stateful execution backed by PostgreSQL (Neon) via LangGraph.
- **Resumable Benchmarking:** `eval/benchmark.py` checkpoints results per task to JSONL (`eval/results_all_frontier.jsonl` and `eval/results_routed.jsonl`) so runs can resume cleanly across API rate-limit windows.

## Benchmark: All-Frontier vs. Routed (N=25)

Evaluated across 25 diverse research and systems-engineering tasks (`eval/benchmark.py`) using Groq (`openai/gpt-oss-120b` frontier vs. `openai/gpt-oss-20b` small) with DuckDuckGo web search (`ddgs`). In `routed` mode, simple tasks start on `small`, verification stays on `small`, and any failed attempt escalates to `frontier` on retry (`retries >= 1`).

| Mode | N | Pass Rate | Total Cost (USD) | Cost / Passed Task | Avg Retries | Total Time (s) | p50 (s) | p95 (s) | Small % | Escalated |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `all-frontier` | 25 | 80.0% | $0.420774 | $0.021039 | 0.72 | 669.55 | 23.05 | 57.39 | 0.0% | 0 |
| `routed` (escalate on retry) | 25 | **96.0%** | **$0.248878** | **$0.010370** | **0.44** | **434.27** | **12.61** | **31.23** | 56.0% | 3 |

### Key Takeaways
- **50.7% effective cost savings per passed task** (`$0.010370` vs. `$0.021039`) and **40.9%** lower total spend (`$0.248878` vs. `$0.420774`).
- **Higher pass rate (+16.0 pts):** `routed` passed 24/25 tasks (only task `#18` failed verification) vs. 20/25 on `all-frontier`.
- **Faster end-to-end latency:** Median (`p50`) latency dropped from `23.05s` to `12.61s` (**45.3%** faster), and tail (`p95`) latency dropped from `57.39s` to `31.23s` (**45.6%** faster).
- **Effective escalation:** 56.0% of tasks (`14/25`) started on `small`. Three escalated to `frontier` on retry (`#8`, `#12`, `#13`), and all three passed after escalation.
- **Note on variance:** Live web search snippets and LLM outputs vary slightly between runs, so individual retry counts and latencies may fluctuate.

## Running Locally

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```

### Running the Evaluation Harness

```bash
# Run or resume individual benchmark modes (saves progress per task to JSONL)
python -m eval.benchmark --mode routed
python -m eval.benchmark --mode all-frontier

# Print the side-by-side comparison report from saved JSONL results
python -m eval.benchmark --mode report
```

### Tests & CI

Unit tests run automatically on push and pull requests to `main` via GitHub Actions (`.github/workflows/ci.yml`). To run them locally:

```bash
pytest
```