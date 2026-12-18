import os
from typing import Any

import yfinance as yf
from dotenv import load_dotenv
from tavily import TavilyClient

load_dotenv()

_tavily_client: TavilyClient | None = None


def _get_tavily_client() -> TavilyClient:
    """Lazy-init Tavily so importing this module in offline tests never fails."""
    global _tavily_client
    if _tavily_client is None:
        api_key = os.getenv("TAVILY_API_KEY", "").strip()
        if not api_key:
            raise ValueError("TAVILY_API_KEY is not set in .env.")
        _tavily_client = TavilyClient(api_key=api_key)
    return _tavily_client


def fetch_financial_snapshot(ticker: str) -> dict[str, Any]:
    """Fetches core financial metrics from Yahoo Finance for a public equity ticker."""
    cleaned = (ticker or "").strip().upper()
    if not cleaned:
        return {
            "status": "skipped",
            "reason": "No public ticker supplied (private entity or unspecified).",
        }
    try:
        stock = yf.Ticker(cleaned)
        info = stock.info or {}
        if not info.get("longName") and not info.get("shortName"):
            return {
                "status": "not_found",
                "ticker": cleaned,
                "error": f"No Yahoo Finance profile returned for '{cleaned}'.",
            }
        return {
            "status": "ok",
            "source_url": f"https://finance.yahoo.com/quote/{cleaned}",
            "company_name": info.get("longName") or info.get("shortName") or cleaned,
            "sector": info.get("sector"),
            "market_cap": info.get("marketCap"),
            "revenue_ttm": info.get("totalRevenue"),
            "ebitda": info.get("ebitda"),
            "trailing_pe": info.get("trailingPE"),
            "debt_to_equity": info.get("debtToEquity"),
            "profit_margins": info.get("profitMargins"),
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "status": "error",
            "ticker": cleaned,
            "error": f"Failed to fetch yfinance data for {cleaned}: {exc}",
        }


def search_financial_news(query: str, max_results: int = 4) -> list[dict[str, Any]]:
    """Searches recent financial news, reports, and filings via Tavily."""
    try:
        client = _get_tavily_client()
        response = client.search(
            query=query,
            search_depth="basic",
            max_results=max_results,
        )
        results = []
        for item in response.get("results", []):
            url = (item.get("url") or "").strip()
            if not url:
                continue
            results.append(
                {
                    "title": item.get("title", ""),
                    "url": url,
                    "content": (item.get("content") or "")[:1000],
                }
            )
        return results
    except Exception as exc:  # noqa: BLE001
        return [{"error": f"Tavily search failed for '{query}': {exc}"}]


def collect_allowed_urls(snapshot: dict[str, Any], articles: list[dict[str, Any]]) -> list[str]:
    """Returns deduplicated list of verified source URLs retrieved during this run."""
    seen: set[str] = set()
    urls: list[str] = []

    snap_url = (snapshot.get("source_url") or "").strip()
    if snap_url.startswith(("http://", "https://")) and snap_url not in seen:
        seen.add(snap_url)
        urls.append(snap_url)

    for article in articles:
        url = (article.get("url") or "").strip()
        if url.startswith(("http://", "https://")) and url not in seen:
            seen.add(url)
            urls.append(url)
    return urls
