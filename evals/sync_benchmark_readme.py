from __future__ import annotations

import json
from pathlib import Path

START_MARKER = "<!-- BENCHMARK_RESULTS_START -->"
END_MARKER = "<!-- BENCHMARK_RESULTS_END -->"


def main() -> None:
    src = Path("traces/benchmark_results.json")
    readme = Path("README.md")
    data = json.loads(src.read_text(encoding="utf-8"))

    rows = data if isinstance(data, list) else data.get("results", data.get("runs", []))
    has_auth_error = "sk-your-" in src.read_text(encoding="utf-8") or "401" in src.read_text(encoding="utf-8")

    lines = [
        START_MARKER,
        "### Latest Benchmark Run (`traces/benchmark_results.json`)",
        "",
        (
            "- **Status:** Offline/unauthenticated run — live accuracy marked `pending` "
            "due to missing/invalid OpenAI & Tavily API keys."
            if has_auth_error
            else "- **Status:** Recorded from local benchmark output."
        ),
        "",
        "| Entity | Mode | Citations % | URL Grounded % | Latency (s) | Tokens | Cost ($) | Stop / Retries |",
        "| :--- | :--- | :---: | :---: | ---: | ---: | ---: | :--- |",
    ]

    for r in rows:
        entity = r.get("entity") or f"{r.get('query', '')} ({r.get('ticker', '')})".strip()
        mode = r.get("mode", "Agent" if r.get("retries", 0) else "Baseline")
        tokens = int(r.get("tokens_in", 0) or 0) + int(r.get("tokens", 0) or 0) + int(r.get("tokens_out", 0) or 0)
        citations = "pending" if (tokens == 0 and has_auth_error) else f"{float(r.get('citations_pct', 0.0)):.1f}"
        grounded = "pending" if (tokens == 0 and has_auth_error) else f"{float(r.get('url_grounded_pct', 0.0)):.1f}"
        latency = float(r.get("latency_sec", 0.0) or 0.0)
        cost = float(r.get("cost_usd", 0.0) or 0.0)
        stop = r.get("stop_reason") or ("1-shot" if mode == "Baseline" else f"retries={r.get('retries', 0)}")
        lines.append(
            f"| {entity} | {mode} | {citations} | {grounded} | {latency:.2f} | {tokens} | {cost:.5f} | {stop} |"
        )

    lines.append(END_MARKER)
    block = "\n".join(lines)

    current = readme.read_text(encoding="utf-8") if readme.exists() else "# Financial Agent Pipeline\n"
    if START_MARKER in current and END_MARKER in current:
        before = current.split(START_MARKER, 1)[0]
        after = current.split(END_MARKER, 1)[1]
        updated = f"{before}{block}{after}"
    else:
        updated = f"{current.rstrip()}\n\n{block}\n"

    readme.write_text(updated, encoding="utf-8")
    print(f"Synced {len(rows)} rows into {readme}")


if __name__ == "__main__":
    main()
    