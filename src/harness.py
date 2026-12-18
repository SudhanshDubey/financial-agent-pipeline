import json
import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.config import (
    INPUT_COST_PER_1M,
    MAX_COST_USD,
    MAX_LATENCY_SEC,
    MAX_RETRIES,
    OUTPUT_COST_PER_1M,
)


def normalize_url(url: str) -> str:
    return url.strip().rstrip("/").lower()


def extract_claims(memo: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not memo:
        return []
    return (
        list(memo.get("key_financials") or [])
        + list(memo.get("growth_drivers") or [])
        + list(memo.get("key_risks") or [])
    )


def deterministic_citation_check(
    memo: dict[str, Any] | None, allowed_urls: list[str]
) -> list[str]:
    """Hard Python guardrail blocking fabricated URLs and empty evidence snippets."""
    claims = extract_claims(memo)
    if not claims:
        return ["Memo contains zero claims across key_financials, growth_drivers, and key_risks."]

    allowed_normalized = {normalize_url(u) for u in allowed_urls if u}
    issues: list[str] = []
    for idx, item in enumerate(claims, start=1):
        claim_text = (item.get("claim") or "").strip()
        url = (item.get("source_url") or "").strip()
        snippet = (item.get("evidence_snippet") or "").strip()

        if not url.startswith(("http://", "https://")):
            issues.append(f"Claim #{idx} missing valid http(s) URL: {claim_text[:80]}")
        elif normalize_url(url) not in allowed_normalized:
            issues.append(f"Claim #{idx} cites unretrieved URL '{url}': {claim_text[:80]}")
        if not snippet:
            issues.append(f"Claim #{idx} missing evidence_snippet: {claim_text[:80]}")
    return issues


@dataclass
class AgentHarness:
    """Enforces retry, token-cost, and latency budgets and records structured traces."""

    max_retries: int = MAX_RETRIES
    max_cost_usd: float = MAX_COST_USD
    max_latency_sec: float = MAX_LATENCY_SEC
    input_cost_per_1m: float = INPUT_COST_PER_1M
    output_cost_per_1m: float = OUTPUT_COST_PER_1M
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    start_time: float = field(default_factory=time.time)
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    step_logs: list[dict[str, Any]] = field(default_factory=list)
    errors: list[dict[str, str]] = field(default_factory=list)

    def record_usage(self, node_name: str, raw_message: Any) -> None:
        usage = getattr(raw_message, "usage_metadata", None) or {}
        in_tok = int(usage.get("input_tokens", 0) or 0)
        out_tok = int(usage.get("output_tokens", 0) or 0)
        self.total_input_tokens += in_tok
        self.total_output_tokens += out_tok
        self.step_logs.append(
            {
                "node": node_name,
                "in_tokens": in_tok,
                "out_tokens": out_tok,
                "cumulative_cost_usd": round(self.current_cost_usd, 6),
                "elapsed_sec": self.elapsed_sec,
            }
        )

    def record_error(self, node_name: str, message: str) -> None:
        self.errors.append({"node": node_name, "error": message})

    @property
    def current_cost_usd(self) -> float:
        return (
            (self.total_input_tokens / 1_000_000) * self.input_cost_per_1m
            + (self.total_output_tokens / 1_000_000) * self.output_cost_per_1m
        )

    @property
    def elapsed_sec(self) -> float:
        return round(time.time() - self.start_time, 2)

    def check_budget(self, retry_count: int) -> tuple[bool, str]:
        if retry_count >= self.max_retries:
            return False, f"Max retries ({self.max_retries}) reached."
        if self.current_cost_usd >= self.max_cost_usd:
            return (
                False,
                f"Cost budget exceeded (${self.current_cost_usd:.4f} >= ${self.max_cost_usd:.4f}).",
            )
        if self.elapsed_sec >= self.max_latency_sec:
            return (
                False,
                f"Latency budget exceeded ({self.elapsed_sec}s >= {self.max_latency_sec}s).",
            )
        return True, "OK"

    def save_trace(
        self,
        metadata: dict[str, Any],
        output_dir: str | Path = "traces",
    ) -> Path:
        """Appends a UTF-8 JSONL trace record locally (works even without Langfuse)."""
        trace_dir = Path(output_dir)
        trace_dir.mkdir(parents=True, exist_ok=True)
        trace_file = trace_dir / "runs.jsonl"
        record = {
            "run_id": self.run_id,
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "tokens_in": self.total_input_tokens,
            "tokens_out": self.total_output_tokens,
            "cost_usd": round(self.current_cost_usd, 6),
            "latency_sec": self.elapsed_sec,
            "steps": self.step_logs,
            "errors": self.errors,
            **metadata,
        }
        with trace_file.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        return trace_file
    