import json
from datetime import datetime
from typing import Any, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

from src.config import build_llm
from src.harness import AgentHarness, deterministic_citation_check
from src.observability import build_langfuse_callbacks, flush_langfuse
from src.schemas import EvaluationResult, InvestmentMemo, ResearchPlan
from src.tools import (
    collect_allowed_urls,
    fetch_financial_snapshot,
    search_financial_news,
)


class AgentState(TypedDict):
    query: str
    ticker: str
    plan: dict[str, Any] | None
    research_context: str
    allowed_urls: list[str]
    memo: dict[str, Any] | None
    evaluation: dict[str, Any] | None
    retry_count: int
    stop_reason: str
    harness: AgentHarness


def planner_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    """Plans targeted search queries for either public tickers or private entities."""
    year = datetime.now().year
    structured_llm = build_llm().with_structured_output(
        ResearchPlan, method="json_schema", strict=True, include_raw=True
    )
    prompt = (
        f"Create a concise financial research plan for: '{state['query']}' "
        f"(ticker hint: '{state['ticker'] or 'private / unknown'}').\n"
        f"Return 2 to 3 targeted search queries covering financial performance, "
        f"SEC filings or investor reports (if public) or revenue/funding news (if private), "
        f"and key risks in {year}."
    )
    try:
        res = structured_llm.invoke(prompt, config=config)
        state["harness"].record_usage("planner", res.get("raw"))
        if res.get("parsing_error") or res.get("parsed") is None:
            raise ValueError(str(res.get("parsing_error") or "Planner returned empty output."))
        plan = res["parsed"].model_dump()
    except Exception as exc:  # noqa: BLE001
        state["harness"].record_error("planner", str(exc))
        plan = {
            "target_entity": state["query"],
            "ticker_or_empty": state["ticker"],
            "search_queries": [
                f"{state['query']} financial results revenue {year}",
                f"{state['query']} SEC filing risks earnings {year}",
            ],
        }
    return {"plan": plan}


def research_node(state: AgentState) -> dict[str, Any]:
    """Executes snapshot + planned web/filing queries and records allowed URLs."""
    plan = state.get("plan") or {}
    ticker = state["ticker"].strip() or (plan.get("ticker_or_empty") or "").strip()
    snapshot = fetch_financial_snapshot(ticker)

    queries = (plan.get("search_queries") or [f"{state['query']} financials risks"])[:3]
    seen_urls: set[str] = set()
    articles: list[dict[str, Any]] = []
    search_errors: list[dict[str, Any]] = []

    for q in queries:
        hits = search_financial_news(q, max_results=3)
        for hit in hits:
            if "error" in hit:
                search_errors.append(hit)
                state["harness"].record_error("researcher", hit["error"])
                continue
            url = hit["url"]
            if url not in seen_urls:
                seen_urls.add(url)
                articles.append(hit)

    allowed_urls = collect_allowed_urls(snapshot, articles)
    context_payload = {
        "financial_snapshot": snapshot,
        "news_and_filings": articles,
        "tool_errors": search_errors,
    }
    return {
        "research_context": json.dumps(context_payload, indent=2, ensure_ascii=False),
        "allowed_urls": allowed_urls,
    }


def drafter_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    """Drafts (or revises) a strict Pydantic InvestmentMemo using retrieved context only."""
    structured_llm = build_llm().with_structured_output(
        InvestmentMemo, method="json_schema", strict=True, include_raw=True
    )
    eval_prev = state.get("evaluation")
    feedback_block = ""
    if eval_prev and not eval_prev.get("passed"):
        feedback_block = (
            "\n\nPREVIOUS ATTEMPT FAILED COMPLIANCE REVIEW. FIX EVERY ISSUE BELOW:\n"
            f"- Missing citations: {eval_prev.get('missing_citations')}\n"
            f"- Unsupported claims: {eval_prev.get('unsupported_claims')}\n"
            f"- Reviewer feedback: {eval_prev.get('feedback')}\n"
        )

    prompt = (
        f"You are an institutional private/public markets research analyst.\n"
        f"Write a structured investment memo for: {state['query']} "
        f"({state['ticker'] or 'Private / check context'}).\n"
        f"Rules:\n"
        f"1. Use ONLY facts and numbers explicitly present in RESEARCH CONTEXT.\n"
        f"2. Every claim MUST copy an exact source_url from ALLOWED URLS.\n"
        f"3. Every claim MUST include a verbatim evidence_snippet from the source.\n"
        f"4. Do NOT invent financial figures if missing from context.\n"
        f"{feedback_block}\n"
        f"ALLOWED URLS:\n{json.dumps(state['allowed_urls'], indent=2)}\n\n"
        f"RESEARCH CONTEXT:\n{state['research_context']}"
    )
    try:
        res = structured_llm.invoke(prompt, config=config)
        state["harness"].record_usage("drafter", res.get("raw"))
        if res.get("parsing_error") or res.get("parsed") is None:
            raise ValueError(str(res.get("parsing_error") or "Drafter returned empty output."))
        memo_dict = res["parsed"].model_dump()
    except Exception as exc:  # noqa: BLE001
        state["harness"].record_error("drafter", str(exc))
        memo_dict = None

    return {"memo": memo_dict, "retry_count": state["retry_count"] + 1}


def evaluator_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    """Runs deterministic URL checks first, then LLM factual/provenance verification."""
    memo = state.get("memo")
    if memo is None:
        return {
            "evaluation": {
                "passed": False,
                "missing_citations": ["Memo generation failed schema parsing."],
                "unsupported_claims": [],
                "feedback": "Regenerate a valid InvestmentMemo JSON matching the schema.",
            }
        }

    url_issues = deterministic_citation_check(memo, state["allowed_urls"])

    structured_llm = build_llm().with_structured_output(
        EvaluationResult, method="json_schema", strict=True, include_raw=True
    )
    prompt = (
        "You are a strict financial compliance reviewer.\n"
        "Compare the INVESTMENT MEMO against the RESEARCH CONTEXT.\n"
        "Verify that:\n"
        "1. Every number and factual claim appears verbatim or accurately in the context.\n"
        "2. Every evidence_snippet genuinely supports its claim.\n"
        "3. Every source_url matches the exact URL supporting that snippet.\n\n"
        f"INVESTMENT MEMO:\n{json.dumps(memo, ensure_ascii=False)}\n\n"
        f"RESEARCH CONTEXT:\n{state['research_context']}"
    )
    try:
        res = structured_llm.invoke(prompt, config=config)
        state["harness"].record_usage("evaluator", res.get("raw"))
        if res.get("parsing_error") or res.get("parsed") is None:
            raise ValueError(str(res.get("parsing_error") or "Evaluator returned empty output."))
        llm_eval = res["parsed"].model_dump()
    except Exception as exc:  # noqa: BLE001
        state["harness"].record_error("evaluator", str(exc))
        llm_eval = {
            "passed": False,
            "missing_citations": [],
            "unsupported_claims": [f"Evaluator runtime error: {exc}"],
            "feedback": "Retry evaluation and ensure strict provenance.",
        }

    merged_missing = list(url_issues) + list(llm_eval.get("missing_citations") or [])
    passed = bool(llm_eval.get("passed")) and len(url_issues) == 0
    feedback = llm_eval.get("feedback", "")
    if url_issues:
        feedback = f"Deterministic URL check failed: {'; '.join(url_issues)}. {feedback}".strip()

    return {
        "evaluation": {
            "passed": passed,
            "missing_citations": merged_missing,
            "unsupported_claims": list(llm_eval.get("unsupported_claims") or []),
            "feedback": feedback if not passed else "All checks passed.",
        }
    }


def route_after_eval(state: AgentState) -> str:
    """Pure conditional router (never mutates state inside edge functions)."""
    if (state.get("evaluation") or {}).get("passed"):
        return "finalize_passed"
    within_budget, _ = state["harness"].check_budget(state["retry_count"])
    return "retry" if within_budget else "finalize_budget"


def finalize_passed_node(state: AgentState) -> dict[str, Any]:
    return {"stop_reason": "Passed evaluator"}


def finalize_budget_node(state: AgentState) -> dict[str, Any]:
    within, reason = state["harness"].check_budget(state["retry_count"])
    return {"stop_reason": reason if not within else "Stopped by budget guard."}


def build_graph():
    workflow = StateGraph(AgentState)
    workflow.add_node("planner", planner_node)
    workflow.add_node("researcher", research_node)
    workflow.add_node("drafter", drafter_node)
    workflow.add_node("evaluator", evaluator_node)
    workflow.add_node("finalize_passed", finalize_passed_node)
    workflow.add_node("finalize_budget", finalize_budget_node)

    workflow.add_edge(START, "planner")
    workflow.add_edge("planner", "researcher")
    workflow.add_edge("researcher", "drafter")
    workflow.add_edge("drafter", "evaluator")
    workflow.add_conditional_edges(
        "evaluator",
        route_after_eval,
        {
            "finalize_passed": "finalize_passed",
            "finalize_budget": "finalize_budget",
            "retry": "drafter",
        },
    )
    workflow.add_edge("finalize_passed", END)
    workflow.add_edge("finalize_budget", END)
    return workflow.compile()


def run_agent(query: str, ticker: str = "") -> dict[str, Any]:
    app = build_graph()
    harness = AgentHarness()
    callbacks = build_langfuse_callbacks()

    try:
        final_state = app.invoke(
            {
                "query": query,
                "ticker": ticker,
                "plan": None,
                "research_context": "",
                "allowed_urls": [],
                "memo": None,
                "evaluation": None,
                "retry_count": 0,
                "stop_reason": "",
                "harness": harness,
            },
            config={"callbacks": callbacks},
        )
    finally:
        flush_langfuse()

    result = {
        "run_id": harness.run_id,
        "query": query,
        "ticker": ticker or "PRIVATE",
        "memo": final_state["memo"],
        "allowed_urls": final_state["allowed_urls"],
        "passed": bool((final_state.get("evaluation") or {}).get("passed")),
        "retries": final_state["retry_count"],
        "stop_reason": final_state["stop_reason"],
        "cost_usd": round(harness.current_cost_usd, 6),
        "latency_sec": harness.elapsed_sec,
        "tokens_in": harness.total_input_tokens,
        "tokens_out": harness.total_output_tokens,
        "errors": harness.errors,
    }
    harness.save_trace(
        {
            "mode": "agent",
            "query": query,
            "ticker": ticker or "PRIVATE",
            "passed": result["passed"],
            "retries": result["retries"],
            "stop_reason": result["stop_reason"],
        }
    )
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run bounded financial research agent.")
    parser.add_argument("--query", default="BlackRock", help="Company or fund name.")
    parser.add_argument("--ticker", default="BLK", help="Public ticker (blank for private).")
    args = parser.parse_args()

    output = run_agent(args.query, args.ticker)
    print(json.dumps(output, indent=2, ensure_ascii=False))
    