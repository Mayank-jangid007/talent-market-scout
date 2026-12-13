"""Command-line interface: run the agent, answer its questions, get a brief.

Examples:
  python -m scout.cli --role "Data Analyst" --location Bangalore
  python -m scout.cli --role Engineer --location Texas      # will pause
  python -m scout.cli --role "Data Analyst" --location Bangalore --mock
"""

import argparse
import json
import uuid
from pathlib import Path

from langchain_core.tools import tool
from langgraph.types import Command

from . import graph as graph_module
from .brief import brief_to_markdown
from .config import has_adzuna, has_llm
from .graph import build_graph
from .mock_data import mock_postings
from .schemas import HiringRequest




def _install_mock_tool() -> None:
    """Swap the real Adzuna tool for fixtures (offline demo / no keys)."""
    @tool
    def search_jobs(what: str, where: str, country: str = "in",
                    max_days_old: int = 30) -> list[dict]:
        """Mock jobs search returning fixture postings."""
        # A too-specific title returns few postings, so the broaden/retry
        # loop is visible in mock runs too.
        count = 30 if len(what.split()) <= 3 else 6
        return [p.model_dump() for p in mock_postings(what, where or "Remote", count)]

    graph_module.search_jobs = search_jobs


def run(request: HiringRequest, mock: bool = False,
        answers: list[str] | None = None) -> dict:
    """Run the graph end to end, handling the clarifying pause.

    `answers` lets tests/non-interactive runs supply replies up front;
    otherwise the user is prompted in the terminal.
    """
    # Swap in fixtures for a mock run, then restore whatever tool was
    # there before — fixtures must never leak into a later live run,
    # and a caller-injected tool (tests) must survive untouched.
    previous_tool = graph_module.search_jobs
    if mock:
        _install_mock_tool()
    try:
        return _run_graph(request, answers)
    finally:
        graph_module.search_jobs = previous_tool


def _run_graph(request: HiringRequest,
               answers: list[str] | None = None) -> dict:
    app = build_graph()
    # thread_id identifies this run in the checkpointer; resume must use it.
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    result = app.invoke({"request": request}, config)

    # Paused? LangGraph returns __interrupt__ with our questions payload.
    while "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        questions = payload["questions"]
        print("\nThe agent needs a little more detail:")
        if answers is not None:
            given = answers
        else:
            given = [input(f"  {q}\n  > ") for q in questions]
        # Resume from the exact pause point with the user's answers.
        result = app.invoke(Command(resume=given), config)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent")
    parser.add_argument("--role", required=True)
    parser.add_argument("--location", required=True)
    parser.add_argument("--seniority")
    parser.add_argument("--work-mode", dest="work_mode")
    parser.add_argument("--currency")
    parser.add_argument("--country", help="Adzuna country code: in/us/gb")
    parser.add_argument("--mock", action="store_true",
                        help="Use fixture postings instead of the Adzuna API")
    parser.add_argument("--out", help="Folder to save brief.json + brief.md")
    args = parser.parse_args()

    if not args.mock and not has_adzuna():
        print("No Adzuna keys in .env — running with --mock fixtures instead.")
        args.mock = True
    if not has_llm():
        print("No LLM key (GEMINI_API_KEY / OPENAI_API_KEY) — "
              "using rule-based fallbacks (still works).")

    request = HiringRequest(role=args.role, location=args.location,
                            seniority=args.seniority, work_mode=args.work_mode,
                            currency=args.currency, country=args.country)
    result = run(request, mock=args.mock)
    if result.get("clarification_failed") or "brief" not in result:
        print("\n" + (result.get("failure_message")
                      or "Could not understand the role — no brief made."))
        return
    brief = result["brief"]
    markdown = brief_to_markdown(brief)
    print("\n" + markdown)

    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "brief.json").write_text(
            json.dumps(brief.model_dump(mode="json"), indent=2))
        (out / "brief.md").write_text(markdown)
        print(f"Saved {out}/brief.json and {out}/brief.md")


if __name__ == "__main__":
    main()
