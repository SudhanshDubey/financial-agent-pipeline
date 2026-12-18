import json
import re
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from src.schemas import InvestmentMemo


def normalize_url(url: str) -> str:
    parts = urlsplit(url.strip())
    return urlunsplit(
        (parts.scheme.lower(), parts.netloc.lower(), parts.path.rstrip("/"), parts.query, "")
    )


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def extract_numbers(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:\.\d+)?", text.replace(",", "")))


def check_memo(
    memo_raw: dict,
    research_context: str,
    allowed_urls: list[str],
) -> tuple[bool, list[str], str]:
    memo = InvestmentMemo.model_validate(memo_raw)
    allowed = {normalize_url(u) for u in allowed_urls}
    context_norm = normalize_text(research_context)

    failures: set[str] = set()
    claims = memo.key_financials + memo.growth_drivers + memo.key_risks

    for item in claims:
        if normalize_url(item.source_url) not in allowed:
            failures.add("UNGROUNDED_URL")

        snippet = item.evidence_snippet.strip()
        if not snippet:
            failures.add("EMPTY_SNIPPET")
            continue

        if normalize_text(snippet) not in context_norm:
            failures.add("SNIPPET_NOT_IN_CONTEXT")

        claim_nums = extract_numbers(item.claim)
        snippet_nums = extract_numbers(snippet)
        if not claim_nums.issubset(snippet_nums):
            failures.add("UNSUPPORTED_NUMBER")

    sorted_failures = sorted(failures)
    return len(sorted_failures) == 0, sorted_failures, memo.overall_sentiment


def main() -> None:
    dataset_path = Path("evals/golden_dataset.json")
    cases = json.loads(dataset_path.read_text(encoding="utf-8"))

    matched = 0
    for case in cases:
        passed, failure_codes, sentiment = check_memo(
            memo_raw=case["memo"],
            research_context=case["research_context"],
            allowed_urls=case["allowed_urls"],
        )
        expected_codes = sorted(case["expected_failure_codes"])
        ok = (
            passed == case["expected_gate_pass"]
            and failure_codes == expected_codes
            and sentiment == case["expected_sentiment"]
        )
        status = "PASS" if ok else "FAIL"
        print(
            f"[{status}] {case['case_id']:15s} | "
            f"gate_pass={passed} (exp {case['expected_gate_pass']}) | "
            f"codes={failure_codes} (exp {expected_codes}) | "
            f"sentiment={sentiment}"
        )
        if ok:
            matched += 1

    print(f"\nGolden Eval Score: {matched}/{len(cases)} assertions matched.")
    if matched != len(cases):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
