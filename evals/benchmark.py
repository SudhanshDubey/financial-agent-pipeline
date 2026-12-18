import json
from pathlib import Path

from rich.console import Console
from rich.table import Table

from src.agent import run_agent
from src.baseline import run_baseline
from src.harness import extract_claims, normalize_url

TEST_CASES = [
    ("BlackRock", "BLK"),
    ("Microsoft", "MSFT"),
    ("Apple", "AAPL"),
    ("Stripe", ""),  # Private-market example
]


def score_memo(memo: dict | None, allowed_urls: list[str]) -> tuple[float, float]:
    """Returns (citation_coverage_pct, url_grounded_pct)."""
    claims = extract_claims(memo)
    if not claims:
        return 0.0, 0.0
    allowed = {normalize_url(u) for u in allowed_urls if u}
    cited = sum(
        1
        for c in claims
        if (c.get("source_url") or "").startswith(("http://", "https://"))
        and (c.get("evidence_snippet") or "").strip()
    )
    grounded = sum(
        1 for c in claims if normalize_url(c.get("source_url") or "") in allowed
    )
    total = len(claims)
    return round((cited / total) * 100, 1), round((grounded / total) * 100, 1)


def main() -> None:
    console = Console()
    table = Table(title="Baseline vs Bounded Multi-Agent Financial Research Pipeline")
    table.add_column("Entity")
    table.add_column("Mode")
    table.add_column("Citations %", justify="right")
    table.add_column("URL Grounded %", justify="right")
    table.add_column("Latency (s)", justify="right")
    table.add_column("Tokens", justify="right")
    table.add_column("Cost ($)", justify="right")
    table.add_column("Stop / Retries")

    rows = []
    for name, ticker in TEST_CASES:
        label = f"{name} ({ticker or 'Private'})"
        console.print(f"[cyan]Running baseline:[/cyan] {label}")
        base = run_baseline(name, ticker)
        b_cite, b_ground = score_memo(base["memo"], base["allowed_urls"])
        table.add_row(
            label,
            "Baseline",
            f"{b_cite}",
            f"{b_ground}",
            f"{base['latency_sec']}",
            f"{base['tokens_in'] + base['tokens_out']}",
            f"{base['cost_usd']:.5f}",
            "1-shot",
        )
        rows.append(
            {
                "entity": label,
                "mode": "baseline",
                "citation_pct": b_cite,
                "url_grounded_pct": b_ground,
                "latency_sec": base["latency_sec"],
                "tokens": base["tokens_in"] + base["tokens_out"],
                "cost_usd": base["cost_usd"],
            }
        )

        console.print(f"[green]Running agent:[/green] {label}")
        ag = run_agent(name, ticker)
        a_cite, a_ground = score_memo(ag["memo"], ag["allowed_urls"])
        table.add_row(
            label,
            "Agent",
            f"{a_cite}",
            f"{a_ground}",
            f"{ag['latency_sec']}",
            f"{ag['tokens_in'] + ag['tokens_out']}",
            f"{ag['cost_usd']:.5f}",
            f"retries={ag['retries']} | {ag['stop_reason']}",
        )
        rows.append(
            {
                "entity": label,
                "mode": "agent",
                "citation_pct": a_cite,
                "url_grounded_pct": a_ground,
                "latency_sec": ag["latency_sec"],
                "tokens": ag["tokens_in"] + ag["tokens_out"],
                "cost_usd": ag["cost_usd"],
                "retries": ag["retries"],
                "stop_reason": ag["stop_reason"],
            }
        )

    console.print(table)
    out_path = Path("traces") / "benchmark_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    console.print(f"[OK] Saved benchmark output to {out_path}")


if __name__ == "__main__":
    main()
    