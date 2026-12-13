"""The LangGraph agent: nodes, edges and the two routing decisions.

Flow:
  intake -> assess_clarity --(ambiguous)--> clarify [PAUSE: interrupt()]
             ^    |                              |
             |    +--(still unclear after        +-- answers are validated,
             |        MAX_CLARIFY_ATTEMPTS)--> no_brief -> END (no fetch)
             +-----------(re-check answers)------+
                          --(clear)-------> plan -> fetch -> check_enough
  check_enough --(too few, retries left)--> broaden -> fetch (loop, max 2)
               --(enough / retries used)--> analyse -> brief -> END
"""

import re

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from .analysis import analyse
from .brief import build_brief
from .config import get_llm
from .schemas import (HiringRequest, Posting, RunNotes, SearchPlan,
                      normalise_title)
from .state import ScoutState
from .tools import JobsAPIError, dedupe, filter_relevant, search_jobs

MIN_POSTINGS = 20      # below this we broaden and retry
MAX_RETRIES = 2        # brief requirement: at most 2 broaden attempts
MAX_CLARIFY_ATTEMPTS = 3  # pauses allowed before giving up, no brief

# Roles too vague to search well without asking first.
VAGUE_ROLES = {"engineer", "developer", "manager", "analyst", "consultant",
               "specialist", "executive", "professional", "job", "work",
               "employee", "staff", "person", "candidate", "associate",
               "officer", "helper", "worker", "lead", "head"}
# Real role acronyms with no vowel — never call these gibberish.
KNOWN_ACRONYMS = {"sde", "hr", "qa", "ml", "ai", "pm", "cto", "ceo",
                  "seo", "ui", "ux", "ios", "sql", "etl", "sre", "devops"}


def _looks_like_gibberish(text: str) -> bool:
    """True for 'g', 'xyz', 'asdfgh', 'aaaa' — not a searchable word.

    A word passes if it is a known acronym, or has a vowel without a
    long consonant run (keyboard mashing). Multi-word text passes if
    any word passes, so 'SQL Developer' / 'ML Engineer' are fine.
    """
    words = re.findall(r"[a-z]+", text.lower())
    if not words:
        return True
    if sum(len(w) for w in words) < 3:
        return True
    for word in words:
        if word in KNOWN_ACRONYMS:
            return False
        if len(set(word)) == 1 and len(word) > 2:
            continue  # 'aaaa'
        if not re.search(r"[aeiou]", word):
            continue  # 'xyz', 'bcdfg'
        if re.search(r"[^aeiou]{5,}", word):
            continue  # 'asdfgh' keyboard mash
        return False
    return True


_SENIORITY_ALIASES = {
    "junior": "junior", "entry": "junior", "entry level": "junior",
    "fresher": "junior", "mid": "mid", "middle": "mid",
    "intermediate": "mid", "senior": "senior", "lead": "senior",
    "principal": "senior",
}


def _normalise_seniority(text: str | None) -> str | None:
    """Map a seniority answer to junior/mid/senior, else None.

    Garbage ('g') must never reach the search plan as a title variant.
    """
    if not text:
        return None
    return _SENIORITY_ALIASES.get(text.strip().lower())


def _role_answer_ok(answer: str) -> bool:
    """A role answer must itself be searchable: not gibberish, and not
    a lone vague word ('job', 'engineer') that would just re-pause."""
    return bool(answer) and not _looks_like_gibberish(answer) \
        and answer.strip().lower() not in VAGUE_ROLES


# Locations that are regions/states, not a searchable city.
BROAD_LOCATIONS = {"texas", "california", "india", "usa", "united states",
                   "remote", "anywhere"}
# Country guess from well-known locations (Adzuna needs a country code).
COUNTRY_HINTS = {
    "bangalore": "in", "bengaluru": "in", "mumbai": "in", "delhi": "in",
    "hyderabad": "in", "pune": "in", "chennai": "in", "india": "in",
    "gurugram": "in", "gurgaon": "in", "noida": "in", "kolkata": "in",
    "ahmedabad": "in", "jaipur": "in", "kochi": "in", "indore": "in",
    "texas": "us", "new york": "us", "california": "us", "austin": "us",
    "london": "gb",
}


def guess_country(request: HiringRequest) -> str:
    if request.country:
        return request.country
    return COUNTRY_HINTS.get(request.location.strip().lower(), "in")


# ---------------------------------------------------------------- nodes

def intake(state: ScoutState) -> dict:
    """Step 1: normalise the request and start clean counters."""
    request = state["request"]
    # Tidy casing once at intake ('software engineer' -> 'Software
    # Engineer') so headings/summaries never echo raw typed casing.
    request.role = normalise_title(request.role.strip())
    request.location = normalise_title(request.location.strip())
    request.seniority = _normalise_seniority(request.seniority)
    return {"request": request, "fetch_attempts": 0, "postings": [],
            "fetch_errors": [], "assumptions": [],
            "clarifying_questions": [], "questions_asked": [],
            "clarifying_answers": [], "clarify_attempts": 0,
            "broad_location_accepted": False,
            "clarification_failed": False, "failure_message": ""}


def assess_clarity(state: ScoutState) -> dict:
    """Decide if the request is clear enough, and draft questions if not.

    Runs again after every clarifying pause, so a garbage answer
    ('g' answered with 'g') is caught here instead of reaching fetch.
    After MAX_CLARIFY_ATTEMPTS pauses it gives up: no search, no brief.
    """
    request = state["request"]
    attempts = state.get("clarify_attempts", 0)
    questions = []
    if not request.role:
        questions.append("Which role are you hiring for "
                         "(e.g. Frontend Developer, Data Analyst)?")
    elif _looks_like_gibberish(request.role):
        questions.append(
            f"'{request.role}' doesn't look like a role — which role "
            "are you hiring for (e.g. Frontend Developer, Data Analyst)?")
    elif request.role.lower() in VAGUE_ROLES:
        if request.role.lower() in ("engineer", "developer", "manager",
                                    "analyst", "consultant", "specialist",
                                    "executive", "professional"):
            # Answer refines the title: "Software" + "Engineer".
            questions.append(
                f"'{request.role}' is broad — which kind exactly "
                "(e.g. software, data, civil, mechanical)?")
        else:
            # 'job'/'work'/... carry no title to refine: answer replaces it.
            questions.append(
                f"'{request.role}' is too broad — which role exactly "
                "are you hiring for (e.g. Frontend Developer)?")
    if not request.location and not state.get("broad_location_accepted"):
        questions.append("Which city or region should we search?")
    elif request.location and _looks_like_gibberish(request.location):
        questions.append(
            f"'{request.location}' doesn't look like a place — which city "
            "or region should we search?")
    elif request.location.lower() in BROAD_LOCATIONS \
            and not state.get("broad_location_accepted"):
        questions.append(
            f"'{request.location}' is a large area — which city should "
            "we focus on, or should we search the whole region?")
    if not request.seniority and questions:
        questions.append("What seniority level (junior / mid / senior)?")
    questions = questions[:3]
    if questions and attempts:
        # Re-asking: say so, so the user knows the last answer didn't land.
        questions = [f"Still unclear — {q[0].lower()}{q[1:]}"
                     for q in questions]
    failed = bool(questions) and attempts >= MAX_CLARIFY_ATTEMPTS
    return {"needs_clarification": bool(questions) and not failed,
            "clarifying_questions": questions,
            "questions_asked": list(state.get("questions_asked", []))
            + questions,
            "clarification_failed": failed,
            "failure_message": (
                "Could not understand the role/location after "
                f"{attempts} attempt(s) — no search was run and no "
                "brief was made. Please start again with a clear role "
                "(e.g. Frontend Developer) and city (e.g. Gurugram)."
                if failed else "")}


def clarify(state: ScoutState) -> dict:
    """Step 2 (human-in-the-loop): pause the graph and ask the user.

    interrupt() freezes the run here; the checkpointer saves the state.
    When the caller resumes with Command(resume=answers), execution
    continues from this exact line with `answers` as the return value.
    """
    answers = interrupt({
        "questions": state["clarifying_questions"],
        "message": "Please answer these so I can search precisely.",
    })
    if isinstance(answers, str):
        answers = [answers]
    request = state["request"]
    assumptions = list(state.get("assumptions", []))
    # Fold answers back into the request in a simple, explainable way:
    # answer 1 refines the role, answer 2 the location, answer 3 seniority.
    # Every answer is validated first: a garbage/vague answer is NOT
    # folded in, so assess_clarity (which runs again next) re-asks
    # instead of fetching postings for a nonsense role.
    questions = state["clarifying_questions"]
    broad_accepted = state.get("broad_location_accepted", False)
    for question, answer in zip(questions, answers):
        answer = (answer or "").strip()
        q = question.lower()
        if not answer:
            assumptions.append(f"No answer to '{question}'.")
            continue
        if "which role" in q:
            if _role_answer_ok(answer):
                request.role = normalise_title(answer)
            else:
                assumptions.append(
                    f"Role answer '{answer}' still unclear; asking again.")
        elif "which kind" in q:
            if not _role_answer_ok(answer):
                assumptions.append(
                    f"Role answer '{answer}' still unclear; asking again.")
            elif len(answer.split()) > 1 \
                    or answer.lower() in request.role.lower():
                request.role = normalise_title(answer)  # full title given
            else:
                request.role = normalise_title(f"{answer} {request.role}")
        elif "which city" in q:
            if answer.lower() in ("whole region", "all", "anywhere"):
                assumptions.append("User chose whole-region search.")
                broad_accepted = True  # don't re-ask about the region
            elif _looks_like_gibberish(answer):
                assumptions.append(
                    f"Location answer '{answer}' still unclear; "
                    "asking again.")
            else:
                request.location = normalise_title(answer)
        elif "seniority" in q:
            seniority = _normalise_seniority(answer)
            if seniority:
                request.seniority = seniority
            elif answer.lower() in ("any", "all", "none", "any level"):
                assumptions.append("Seniority: any level.")
                request.seniority = "any"  # accepted; plan skips it
            else:
                assumptions.append(
                    f"Seniority answer '{answer}' not recognised; "
                    "searching any level.")
                request.seniority = "any"
    return {"request": request,
            "clarifying_answers": list(state.get("clarifying_answers", []))
            + list(answers),
            "clarify_attempts": state.get("clarify_attempts", 0) + 1,
            "broad_location_accepted": broad_accepted,
            "assumptions": assumptions}


def plan(state: ScoutState) -> dict:
    """Step 3a: draft the search plan (title variants + target count)."""
    request = state["request"]
    variants = [request.role]
    if request.seniority and request.seniority != "any":
        variants.append(f"{request.seniority} {request.role}")
    return {"plan": SearchPlan(
        title_variants=variants,
        location=request.location,
        country=guess_country(request),
        max_days_old=30,
        target_postings=50,
        work_mode=request.work_mode,
        currency=request.currency,
    )}


def fetch(state: ScoutState) -> dict:
    """Step 3b: gather postings via the jobs tool, then dedupe.

    With an LLM, the tool is bound to the model and the model chooses the
    search arguments (tool calling). Without one — or if the model does
    not call the tool — we invoke the same tool directly with plan values.
    API failures are recorded, never raised: the brief must still happen.
    """
    plan_ = state["plan"]
    errors = list(state.get("fetch_errors", []))
    gathered: list[Posting] = list(state.get("postings", []))
    llm = get_llm()

    # One tool call per fetch attempt: the free API tier is rate-limited,
    # so retries rotate through title variants instead of spending a call
    # on every variant every time. Max 3 calls per run (1 + 2 retries).
    attempt = state.get("fetch_attempts", 0)
    variant = plan_.title_variants[min(attempt, len(plan_.title_variants) - 1)]
    if plan_.work_mode == "remote" and "remote" not in variant.lower():
        variant = f"{variant} remote"
    try:
        if llm:
            bound = llm.bind_tools([search_jobs])
            reply = bound.invoke(
                f"Search jobs for title '{variant}' in "
                f"'{plan_.location}' (country {plan_.country}, "
                f"last {plan_.max_days_old} days). Use the tool once.")
            calls = getattr(reply, "tool_calls", []) or []
            if calls:
                raw = search_jobs.invoke(calls[0]["args"])
            else:  # model declined to call: fall back to plan values
                raw = search_jobs.invoke({
                    "what": variant, "where": plan_.location,
                    "country": plan_.country,
                    "max_days_old": plan_.max_days_old})
        else:
            raw = search_jobs.invoke({
                "what": variant, "where": plan_.location,
                "country": plan_.country,
                "max_days_old": plan_.max_days_old})
        gathered.extend(Posting(**r) for r in raw)
    except JobsAPIError as exc:
        errors.append(str(exc))
    except Exception as exc:  # LLM/tool hiccup: note it, keep going
        errors.append(f"Fetch failed for '{variant}': {exc}")

    unique = dedupe(gathered)
    # Relevance gate: the API keyword-matches loosely (a search for a
    # nonsense/short term returns unrelated postings), so keep only
    # postings that actually mention the requested role. Filtered-out
    # postings are noted, never silently counted in the brief.
    relevant = filter_relevant(unique, state["request"].role)
    assumptions = list(state.get("assumptions", []))
    dropped = len(unique) - len(relevant)
    if dropped and not any("unrelated" in a for a in assumptions):
        assumptions.append(
            f"Dropped {dropped} posting(s) that did not mention the "
            f"requested role '{state['request'].role}'.")
    unique = relevant
    return {"postings": unique, "assumptions": assumptions,
            "fetch_attempts": state.get("fetch_attempts", 0) + 1,
            "fetch_errors": errors,
            "enough_postings": len(unique) >= MIN_POSTINGS}


def broaden(state: ScoutState) -> dict:
    """Widen the search before a retry: older postings, shorter title,
    then drop the city filter. Each retry broadens one more notch."""
    plan_ = state["plan"]
    attempt = state.get("fetch_attempts", 1)
    assumptions = list(state.get("assumptions", []))
    if attempt == 1:
        plan_.max_days_old = 60
        # Shorter title variant catches more postings ("Data Analyst" -> "Analyst")
        words = plan_.title_variants[0].split()
        if len(words) > 1:
            plan_.title_variants.append(words[-1])
        assumptions.append("Few postings: widened to 60 days and a shorter title.")
    else:
        plan_.location = ""  # whole-country search
        plan_.max_days_old = 90
        assumptions.append("Still few postings: searched the whole country, 90 days.")
    return {"plan": plan_, "assumptions": assumptions}


def analyse_node(state: ScoutState) -> dict:
    """Step 4: compute demand / compensation / skills (batched)."""
    return {"stats": analyse(state.get("postings", []), llm=get_llm())}


def brief_node(state: ScoutState) -> dict:
    """Step 5: build the structured brief with honest run notes."""
    assumptions = list(state.get("assumptions", []))
    if not state.get("enough_postings"):
        assumptions.append(
            f"Only {len(state.get('postings', []))} postings found after "
            f"{state.get('fetch_attempts', 0)} attempt(s); brief is directional.")
    assumptions.extend(state.get("fetch_errors", []))
    if state["request"].work_mode in ("hybrid", "on-site", "onsite"):
        # Adzuna has no hybrid/on-site filter; say so instead of
        # pretending the results were filtered by work mode.
        assumptions.append(
            f"Work mode '{state['request'].work_mode}' noted but not "
            "filtered: the jobs API has no hybrid/on-site filter.")
    request = state["request"]
    if not request.country and state.get("plan"):
        request.country = state["plan"].country  # for currency labelling
    notes = RunNotes(
        questions_asked=state.get("questions_asked")
        or state.get("clarifying_questions", []),
        answers_given=state.get("clarifying_answers", []),
        postings_analysed=len(state.get("postings", [])),
        assumptions=assumptions,
    )
    return {"brief": build_brief(request, state["stats"], notes,
                                 llm=get_llm(),
                                 postings=state.get("postings", []))}


def no_brief(state: ScoutState) -> dict:
    """Terminal: request stayed unclear after every pause.

    No fetch ever ran, so there is nothing honest to brief on. The
    caller shows failure_message instead of a fabricated brief.
    """
    return {"postings": [], "enough_postings": False}


# ------------------------------------------------------------- routing

def route_after_clarity(state: ScoutState) -> str:
    """Conditional edge 1: pause to clarify, give up, or plan."""
    if state.get("clarification_failed"):
        return "no_brief"
    return "clarify" if state.get("needs_clarification") else "plan"


def route_after_fetch(state: ScoutState) -> str:
    """Conditional edge 2: analyse now, or broaden and fetch again (max 2)."""
    attempts = state.get("fetch_attempts", 0)
    if state.get("enough_postings") or attempts > MAX_RETRIES:
        return "analyse"
    return "broaden"


def _checkpointer():
    """MemorySaver that knows our Pydantic models (for pause/resume)."""
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

    allowed = [("scout.schemas", name) for name in (
        "HiringRequest", "SearchPlan", "Posting", "MarketStats",
        "MarketBrief", "Insight", "Recommendations", "RunNotes",
        "SamplePosting",
        "SkillCount", "Confidence", "Outlook")]
    return MemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=allowed))


def build_graph(checkpointer=None):
    """Assemble and compile the graph. MemorySaver keeps paused state."""
    graph = StateGraph(ScoutState)
    graph.add_node("intake", intake)
    graph.add_node("assess_clarity", assess_clarity)
    graph.add_node("clarify", clarify)
    graph.add_node("plan", plan)
    graph.add_node("fetch", fetch)
    graph.add_node("broaden", broaden)
    graph.add_node("analyse", analyse_node)
    graph.add_node("brief", brief_node)
    graph.add_node("no_brief", no_brief)

    graph.add_edge(START, "intake")
    graph.add_edge("intake", "assess_clarity")
    graph.add_conditional_edges(
        "assess_clarity", route_after_clarity,
        {"clarify": "clarify", "plan": "plan", "no_brief": "no_brief"})
    # Answers go back through the clarity check, never straight to
    # planning: 'g' answered with 'g' pauses again (capped), it does
    # not fetch unrelated postings and brief on them.
    graph.add_edge("clarify", "assess_clarity")
    graph.add_edge("no_brief", END)
    graph.add_edge("plan", "fetch")
    graph.add_conditional_edges("fetch", route_after_fetch,
                                {"broaden": "broaden", "analyse": "analyse"})
    graph.add_edge("broaden", "fetch")   # the retry loop
    graph.add_edge("analyse", "brief")
    graph.add_edge("brief", END)
    return graph.compile(checkpointer=checkpointer or _checkpointer())
