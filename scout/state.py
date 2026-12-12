"""The graph state: one typed object every node reads and updates.

LangGraph passes this state from node to node. Each node returns only the
fields it changed; LangGraph merges them into the state. Because the state
is saved by the checkpointer, a paused run can resume exactly where it
stopped, even in a later process invocation on the same thread.
"""

from typing import Optional, TypedDict

from .schemas import HiringRequest, MarketBrief, MarketStats, Posting, SearchPlan


class ScoutState(TypedDict, total=False):
    # --- intake ---
    request: HiringRequest            # role, location, optional details
    # --- clarify step ---
    needs_clarification: bool         # routing decision 1: pause or skip?
    clarifying_questions: list[str]   # 1-3 questions shown to the user
    clarifying_answers: list[str]     # what the user replied on resume
    # --- plan + fetch ---
    plan: SearchPlan                  # title variants, location, target count
    postings: list[Posting]           # deduped postings gathered so far
    fetch_attempts: int               # 1 = first fetch, then up to 2 retries
    enough_postings: bool             # routing decision 2: analyse or refetch?
    fetch_errors: list[str]           # API errors, kept for run notes
    # --- analyse + brief ---
    stats: MarketStats                # deterministic numbers from postings
    brief: MarketBrief                # final structured output
    assumptions: list[str]            # everything we had to assume, for honesty
