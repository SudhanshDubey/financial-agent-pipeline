import json
from types import SimpleNamespace

import src.agent as agent_mod
from src.config import is_reasoning_model
from src.harness import AgentHarness, deterministic_citation_check
from src.tools import fetch_financial_snapshot


def _sample_memo(url: str = "https://example.com/filing", snippet: str = "Revenue $10B") -> dict:
    claim = {"claim": "Revenue reached $10B.", "source_url": url, "evidence_snippet": snippet}
    return {
        "company_or_ticker": "TestCorp (TST)",
        "executive_summary": "Solid quarter.",
        "key_financials": [claim],
        "growth_drivers": [],
        "key_risks": [],
        "overall_sentiment": "Neutral",
    }


def test_is_reasoning_model():
    assert is_reasoning_model("gpt-5-mini") is True
    assert is_reasoning_model("o3-mini") is True
    assert is_reasoning_model("gpt-4o") is False


def test_harness_budget_max_retries():
    h = AgentHarness(max_retries=3, max_cost_usd=1.0, max_latency_sec=60.0)
    assert h.check_budget(0)[0] is True
    assert h.check_budget(2)[0] is True
    ok, reason = h.check_budget(3)
    assert ok is False and "Max retries (3)" in reason


def test_harness_budget_max_cost():
    h = AgentHarness(
        max_retries=5,
        max_cost_usd=0.01,
        input_cost_per_1m=1.0,
        output_cost_per_1m=1.0,
    )
    h.record_usage("drafter", SimpleNamespace(usage_metadata={"input_tokens": 12000, "output_tokens": 0}))
    ok, reason = h.check_budget(1)
    assert ok is False and "Cost budget exceeded" in reason


def test_harness_save_trace_jsonl(tmp_path):
    h = AgentHarness()
    trace_file = h.save_trace({"mode": "unit-test", "note": "unicode-ok — €10M"}, output_dir=tmp_path)
    lines = trace_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    parsed = json.loads(lines[0])
    assert parsed["mode"] == "unit-test"
    assert "€10M" in parsed["note"]


def test_deterministic_citation_check_passes_valid_memo():
    issues = deterministic_citation_check(_sample_memo(), ["https://example.com/filing/"])
    assert issues == []


def test_deterministic_citation_check_catches_hallucinated_url():
    issues = deterministic_citation_check(_sample_memo(url="https://fake.example/123"), ["https://example.com/filing"])
    assert len(issues) == 1 and "unretrieved URL" in issues[0]


def test_deterministic_citation_check_catches_missing_snippet():
    issues = deterministic_citation_check(_sample_memo(snippet="  "), ["https://example.com/filing"])
    assert len(issues) == 1 and "evidence_snippet" in issues[0]


def test_fetch_financial_snapshot_skips_private_entity():
    result = fetch_financial_snapshot("")
    assert result["status"] == "skipped"


def test_graph_stops_at_max_retries(monkeypatch):
    monkeypatch.setattr(agent_mod, "planner_node", lambda s, config: {"plan": {"search_queries": ["q"]}})
    monkeypatch.setattr(
        agent_mod,
        "research_node",
        lambda s: {"research_context": "ctx", "allowed_urls": ["https://example.com/filing"]},
    )
    monkeypatch.setattr(
        agent_mod,
        "drafter_node",
        lambda s, config: {"memo": _sample_memo(), "retry_count": s["retry_count"] + 1},
    )
    monkeypatch.setattr(
        agent_mod,
        "evaluator_node",
        lambda s, config: {
            "evaluation": {"passed": False, "missing_citations": ["bad"], "unsupported_claims": [], "feedback": "fix"}
        },
    )
    app = agent_mod.build_graph()
    final_state = app.invoke(
        {
            "query": "TestCorp",
            "ticker": "TST",
            "plan": None,
            "research_context": "",
            "allowed_urls": [],
            "memo": None,
            "evaluation": None,
            "retry_count": 0,
            "stop_reason": "",
            "harness": AgentHarness(max_retries=2, max_cost_usd=1.0, max_latency_sec=60.0),
        }
    )
    assert final_state["retry_count"] == 2
    assert final_state["evaluation"]["passed"] is False
    assert final_state["stop_reason"] == "Max retries (2) reached."


def test_graph_exits_early_when_eval_passes_on_retry(monkeypatch):
    calls = {"eval": 0}

    def fake_eval(s, config):
        calls["eval"] += 1
        passed = calls["eval"] >= 2
        return {
            "evaluation": {"passed": passed, "missing_citations": [], "unsupported_claims": [], "feedback": "ok"}
        }

    monkeypatch.setattr(agent_mod, "planner_node", lambda s, config: {"plan": {"search_queries": ["q"]}})
    monkeypatch.setattr(
        agent_mod,
        "research_node",
        lambda s: {"research_context": "ctx", "allowed_urls": ["https://example.com/filing"]},
    )
    monkeypatch.setattr(
        agent_mod,
        "drafter_node",
        lambda s, config: {"memo": _sample_memo(), "retry_count": s["retry_count"] + 1},
    )
    monkeypatch.setattr(agent_mod, "evaluator_node", fake_eval)

    app = agent_mod.build_graph()
    final_state = app.invoke(
        {
            "query": "TestCorp",
            "ticker": "TST",
            "plan": None,
            "research_context": "",
            "allowed_urls": [],
            "memo": None,
            "evaluation": None,
            "retry_count": 0,
            "stop_reason": "",
            "harness": AgentHarness(max_retries=3, max_cost_usd=1.0, max_latency_sec=60.0),
        }
    )
    assert final_state["retry_count"] == 2
    assert final_state["evaluation"]["passed"] is True
    assert final_state["stop_reason"] == "Passed evaluator"