from typing import Literal

from pydantic import BaseModel, Field


class ResearchPlan(BaseModel):
    target_entity: str = Field(description="Company, fund, or asset being researched.")
    ticker_or_empty: str = Field(
        description="Public equity ticker symbol if publicly traded, otherwise empty string."
    )
    search_queries: list[str] = Field(
        description="2 to 3 targeted queries covering financials, filings/reports, and key risks."
    )


class ClaimWithProvenance(BaseModel):
    claim: str = Field(description="A specific factual or financial claim.")
    source_url: str = Field(
        description="Exact URL copied verbatim from the retrieved research context."
    )
    evidence_snippet: str = Field(
        description="Direct quote or exact metric from the retrieved source supporting the claim."
    )


class InvestmentMemo(BaseModel):
    company_or_ticker: str = Field(description="Company name and ticker (or 'Private').")
    executive_summary: str = Field(
        description="Concise 2-4 sentence summary grounded strictly in retrieved sources."
    )
    key_financials: list[ClaimWithProvenance] = Field(
        description="Key financial metrics with exact source URL and evidence snippet."
    )
    growth_drivers: list[ClaimWithProvenance] = Field(
        description="Verified catalysts and growth drivers with exact source provenance."
    )
    key_risks: list[ClaimWithProvenance] = Field(
        description="Verified financial, regulatory, or market risks with exact source provenance."
    )
    overall_sentiment: Literal["Bullish", "Neutral", "Bearish"] = Field(
        description="Overall analytical stance supported by the retrieved evidence."
    )


class EvaluationResult(BaseModel):
    passed: bool = Field(
        description="True only if every claim is supported by context with a valid retrieved URL."
    )
    missing_citations: list[str] = Field(
        description="Claims missing a valid URL or concrete evidence snippet. Empty list if none."
    )
    unsupported_claims: list[str] = Field(
        description="Claims with numbers or facts absent from the context. Empty list if none."
    )
    feedback: str = Field(
        description="Specific instructions for the drafter to fix failures, or 'All checks passed.'"
    )
    