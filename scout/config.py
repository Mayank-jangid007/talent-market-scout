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


def llm_provider() -> str | None:
    """Which LLM provider is configured: "gemini", "openai", or None.

    Gemini wins when both keys are set: its free tier is what this
    project runs on. GOOGLE_API_KEY is accepted as an alias because
    that is the name Google's own tooling uses for the same key.
    """
    if os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
        return "gemini"
    if os.getenv("OPENAI_API_KEY"):
        return "openai"
    return None


def has_llm() -> bool:
    return llm_provider() is not None


def get_llm():
    """Return a chat model, or None if no API key is configured.

    The agent is designed to still work without an LLM (rule-based
    fallbacks), so a missing key degrades quality, never crashes the run.
    Both providers are LangChain chat models, so the graph code that
    binds tools / structured output does not care which one it gets.
    """
    provider = llm_provider()
    if provider == "gemini":
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError:
            return None  # optional dependency missing: fallbacks still work
        return ChatGoogleGenerativeAI(
            # Free-tier flash model; override with GEMINI_MODEL if Google
            # renames models again (gemini-2.5-flash was retired Dec 2026).
            model=os.getenv("GEMINI_MODEL", "gemini-3.8-flash"),
            google_api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"),
            temperature=0,  # deterministic-ish answers for analysis work
            timeout=60,
            max_retries=2,
        )
    if provider == "openai":
        try:
            from langchain_openai import ChatOpenAI
        except ImportError:
            return None  # optional dependency missing: fallbacks still work
        return ChatOpenAI(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            temperature=0,
            timeout=60,
            max_retries=2,
        )
    return None
