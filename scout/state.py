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
    clarifying_questions: list[str]   # current pause's 1-3 questions
    questions_asked: list[str]        # every question across all pauses
    clarifying_answers: list[str]     # every reply across all pauses
    clarify_attempts: int             # pauses so far (capped, see graph)
    broad_location_accepted: bool     # user chose whole-region search
    clarification_failed: bool        # gave up: still unclear, no brief
    failure_message: str              # plain-English reason, shown to user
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
