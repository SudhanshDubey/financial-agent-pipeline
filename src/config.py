import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-5-mini")
INPUT_COST_PER_1M = float(os.getenv("INPUT_COST_PER_1M", "0.25"))
OUTPUT_COST_PER_1M = float(os.getenv("OUTPUT_COST_PER_1M", "2.00"))
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "3"))
MAX_COST_USD = float(os.getenv("MAX_COST_USD", "0.10"))
MAX_LATENCY_SEC = float(os.getenv("MAX_LATENCY_SEC", "60.0"))


def is_reasoning_model(model_name: str) -> bool:
    """GPT-5 and o-series reasoning models reject non-default temperature values."""
    lower = model_name.strip().lower()
    return lower.startswith(("gpt-5", "o1", "o3", "o4"))


def build_llm(model_name: str | None = None, timeout_sec: float = 30.0) -> ChatOpenAI:
    """Creates a ChatOpenAI client compatible with both GPT-5 and legacy models."""
    target = model_name or OPENAI_MODEL
    kwargs: dict = {
        "model": target,
        "timeout": timeout_sec,
        "max_retries": 2,
    }
    if is_reasoning_model(target):
        kwargs["reasoning_effort"] = "low"
    else:
        kwargs["temperature"] = 0
    return ChatOpenAI(**kwargs)
