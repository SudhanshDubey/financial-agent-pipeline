import os
from typing import Any


def build_langfuse_callbacks() -> list[Any]:
    """Returns a Langfuse CallbackHandler if credentials are configured, else []."""
    pub = os.getenv("LANGFUSE_PUBLIC_KEY", "").strip()
    sec = os.getenv("LANGFUSE_SECRET_KEY", "").strip()
    if not pub or not sec:
        return []
    try:
        from langfuse.langchain import CallbackHandler

        return [CallbackHandler()]
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] Langfuse unavailable ({exc}); continuing with local JSONL traces only.")
        return []


def flush_langfuse() -> None:
    """Flushes queued spans before short-lived CLI scripts exit."""
    if not os.getenv("LANGFUSE_PUBLIC_KEY") or not os.getenv("LANGFUSE_SECRET_KEY"):
        return
    try:
        from langfuse import get_client

        get_client().flush()
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] Langfuse flush failed: {exc}")