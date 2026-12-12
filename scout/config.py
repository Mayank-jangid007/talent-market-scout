"""Configuration from environment variables (.env file, never committed)."""

import os

from dotenv import load_dotenv

load_dotenv()  # reads .env in the project root, if present


def adzuna_credentials() -> tuple[str, str]:
    """Return (app_id, app_key); empty strings if not configured."""
    return os.getenv("ADZUNA_APP_ID", ""), os.getenv("ADZUNA_APP_KEY", "")


def has_adzuna() -> bool:
    app_id, app_key = adzuna_credentials()
    return bool(app_id and app_key)


def has_llm() -> bool:
    return bool(os.getenv("OPENAI_API_KEY"))


def get_llm():
    """Return a chat model, or None if no API key is configured.

    The agent is designed to still work without an LLM (rule-based
    fallbacks), so a missing key degrades quality, never crashes the run.
    """
    if not has_llm():
        return None
    try:
        from langchain_openai import ChatOpenAI
    except ImportError:
        return None  # optional dependency missing: fallbacks still work

    return ChatOpenAI(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        temperature=0,  # deterministic-ish answers for analysis work
        timeout=60,
        max_retries=2,
    )
