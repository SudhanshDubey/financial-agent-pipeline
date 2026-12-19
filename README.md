# Bounded Multi-Agent Financial Research Pipeline

Production-minded multi-agent research workflow built with **LangGraph**, **Pydantic**, **Tavily**, **yfinance**, and **Langfuse / local JSONL tracing**. Generates provenance-backed investment memos for both public equities and private-market entities inside explicit retry, cost, and latency budgets.

## Architecture

```mermaid
flowchart LR
    A[START] --> B[Planner]
    B --> C[Researcher: yfinance + Tavily]
    C --> D[Drafter: Strict Pydantic JSON]
    D --> E[Evaluator: URL Check + LLM Review]
    E -->|Passed| F[Finalize Passed]
    E -->|Failed & Within Budget| D
    E -->|Budget / Max Retries Hit| G[Finalize Budget Stop]
    F --> H[END]
    G --> H
```

## Key Engineering Controls
- **Strict Structured Output:** OpenAI `json_schema` strict mode validated via Pydantic (`ClaimWithProvenance`, `InvestmentMemo`).
- **Two-Stage Compliance Gate:** Deterministic Python check blocks any URL not returned by retrieval tools, paired with an LLM reviewer checking numerical support.
- **Agent Harness:** Tracks per-node token usage, estimated USD cost, wall-clock latency, retry cap (`MAX_RETRIES`), and structured errors.
- **Observability:** Writes UTF-8 JSONL traces to `traces/runs.jsonl` and optionally streams nested traces to Langfuse Cloud.
- **Offline Test Suite:** `pytest -v` validates budgets, provenance checks, and bounded LangGraph termination without live API calls.

## Quick Start (Windows 11 PowerShell)
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env   # Add OPENAI_API_KEY and TAVILY_API_KEY
pytest -v
python -m src.agent --query "BlackRock" --ticker "BLK"
python -m evals.benchmark
```

## Benchmark Results 

## Verification & Benchmark Status

### 1. Offline Deterministic Verification (Completed — No API Keys Required)
| Suite | Command | What It Verifies | Status |
| :--- | :--- | :--- | :--- |
| **Unit & Mocked Graph Tests** | `python -m pytest -v` | Pydantic schemas, URL normalization, retry cap, cost/latency budgets, offline LangGraph termination | 10 passed |
| **Golden Fixture & Trap Eval** | `python -m evals.run_golden_eval` | Clean public/private/bearish cases + planted traps (`UNGROUNDED_URL`, `UNSUPPORTED_NUMBER`, `EMPTY_SNIPPET`) | 6/6 matched |
| **Lint & Style** | `ruff check src/ evals/ tests/` | Python 3.12 typing, import ordering, explicit `# noqa: BLE001` error boundaries | Passing |


### 2. Live LLM Benchmark (Pending API Keys)

Live runs against `evals/live_eval_set.json` (BlackRock, Apple, Microsoft, Stripe, Databricks, OpenAI) require active `OPENAI_API_KEY` and `TAVILY_API_KEY` values in `.env`. Baseline vs. multi-agent citation %, latency, and USD cost will be populated after the first authenticated run.

| Entity | Mode | Citations % | URL Grounded % | Latency (s) | Tokens | Cost ($) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| BlackRock (BLK) | Baseline | Pending | Pending | Pending | Pending | Pending |
| BlackRock (BLK) | Agent | Pending | Pending | Pending | Pending | Pending |
| Apple (AAPL) | Baseline | Pending | Pending | Pending | Pending | Pending |
| Apple (AAPL) | Agent | Pending | Pending | Pending | Pending | Pending |
| Microsoft (MSFT) | Baseline | Pending | Pending | Pending | Pending | Pending |
| Microsoft (MSFT) | Agent | Pending | Pending | Pending | Pending | Pending |
| Stripe (Private) | Baseline | Pending | Pending | Pending | Pending | Pending |
| Stripe (Private) | Agent | Pending | Pending | Pending | Pending | Pending |
| Databricks (Private) | Baseline | Pending | Pending | Pending | Pending | Pending |
| Databricks (Private) | Agent | Pending | Pending | Pending | Pending | Pending |
| OpenAI (Private) | Baseline | Pending | Pending | Pending | Pending | Pending |
| OpenAI (Private) | Agent | Pending | Pending | Pending | Pending | Pending |

<!-- BENCHMARK_RESULTS_START -->
### Latest Benchmark Run (`traces/benchmark_results.json`)

- **Status:** Recorded from local benchmark output.

| Entity | Mode | Citations % | URL Grounded % | Latency (s) | Tokens | Cost ($) | Stop / Retries |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: | :--- |
| BlackRock (BLK) | baseline | 0.0 | 0.0 | 4.05 | 0 | 0.00000 | retries=0 |
| BlackRock (BLK) | agent | 0.0 | 0.0 | 1.98 | 0 | 0.00000 | Max retries (3) reached. |
| Microsoft (MSFT) | baseline | 0.0 | 0.0 | 2.31 | 0 | 0.00000 | retries=0 |
| Microsoft (MSFT) | agent | 0.0 | 0.0 | 2.63 | 0 | 0.00000 | Max retries (3) reached. |
| Apple (AAPL) | baseline | 0.0 | 0.0 | 0.73 | 0 | 0.00000 | retries=0 |
| Apple (AAPL) | agent | 0.0 | 0.0 | 2.14 | 0 | 0.00000 | Max retries (3) reached. |
| Stripe (Private) | baseline | 0.0 | 0.0 | 0.78 | 0 | 0.00000 | retries=0 |
| Stripe (Private) | agent | 0.0 | 0.0 | 2.37 | 0 | 0.00000 | Max retries (3) reached. |
<!-- BENCHMARK_RESULTS_END -->
