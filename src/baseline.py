import json
from datetime import datetime
from typing import Any

from src.config import build_llm
from src.harness import AgentHarness
from src.schemas import InvestmentMemo
from src.tools import (
    collect_allowed_urls,
    fetch_financial_snapshot,
    search_financial_news,
)


def run_baseline(query: str, ticker: str = "") -> dict[str, Any]:
    """Single-prompt baseline (no planner, no evaluator loop, no retries)."""
    harness = AgentHarness(max_retries=1)
    year = datetime.now().year
    snapshot = fetch_financial_snapshot(ticker)
    articles = search_financial_news(
        f"{query} financial results risks earnings {year}", max_results=4
    )
    allowed_urls = collect_allowed_urls(snapshot, articles)
    context = json.dumps(
        {"financial_snapshot": snapshot, "news_and_filings": articles},
        ensure_ascii=False,
    )

    structured_llm = build_llm().with_structured_output(
        InvestmentMemo, method="json_schema", strict=True, include_raw=True
    )
    memo_dict = None
    try:
        res = structured_llm.invoke(
            f"Write an investment memo for {query} ({ticker or 'Private'}) using:\n{context}"
        )
        harness.record_usage("baseline", res.get("raw"))
        if res.get("parsed") is not None:
            memo_dict = res["parsed"].model_dump()
        elif res.get("parsing_error"):
            harness.record_error("baseline", str(res["parsing_error"]))
    except Exception as exc:  # noqa: BLE001
        harness.record_error("baseline", str(exc))

    harness.save_trace(
        {"mode": "baseline", "query": query, "ticker": ticker or "PRIVATE"}
    )
    return {
        "query": query,
        "ticker": ticker or "PRIVATE",
        "memo": memo_dict,
        "allowed_urls": allowed_urls,
        "latency_sec": harness.elapsed_sec,
        "tokens_in": harness.total_input_tokens,
        "tokens_out": harness.total_output_tokens,
        "cost_usd": round(harness.current_cost_usd, 6),
        "errors": harness.errors,
    }
    