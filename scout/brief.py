"""Step 5: turn stats into the structured market brief.

Confidence thresholds (our choice, stated in the brief): an insight backed
by >=50 postings is High, >=20 Medium, otherwise Low. Salary insights use
the number of postings that actually disclosed pay.

The LLM, when available, writes the summary/insight wording from the stats
via structured output; it never invents numbers because the stats are
passed in and the deterministic fallback produces the same shape.
"""

from .schemas import (Confidence, HiringRequest, Insight, MarketBrief,
                      MarketStats, Outlook, Recommendations, RunNotes)


def confidence_for(postings: int) -> Confidence:
    if postings >= 50:
        return Confidence.high
    if postings >= 20:
        return Confidence.medium
    return Confidence.low


def decide_outlook(stats: MarketStats) -> tuple[Outlook, str]:
    """Rule-based outlook so the decision is explainable, not vibes.

    Many open postings + many employers chasing = Competitive.
    Very few postings for a niche role = Hard to fill (thin market).
    A healthy mid-size market = Favourable.
    """
    employers = len(stats.top_employers)
    if stats.total_postings < 10:
        return Outlook.hard_to_fill, (
            f"Only {stats.total_postings} relevant postings found; "
            "thin market, expect a long search or premium pay.")
    if stats.total_postings >= 40 and employers >= 5:
        return Outlook.competitive, (
            f"{stats.total_postings} open postings across many employers; "
            "candidates have options, pay and ad quality matter.")
    return Outlook.favourable, (
        f"{stats.total_postings} postings in an active but not saturated "
        "market; standard pay should be competitive.")


def _money(value, currency: str) -> str:
    return f"{currency} {value:,.0f}" if value else "not disclosed"


def build_brief(request: HiringRequest, stats: MarketStats,
                run_notes: RunNotes, llm=None) -> MarketBrief:
    """Assemble the brief; LLM polishes wording, Python owns the numbers."""
    currency = request.currency or ("INR" if (request.country or "in") == "in" else "USD")
    outlook, reason = decide_outlook(stats)
    top_skill_names = [s.skill for s in stats.top_skills[:5]]
    employers = ", ".join(name for name, _ in stats.top_employers[:3]) or "n/a"

    insights = [
        Insight(
            text=(f"{stats.total_postings} relevant postings found, "
                  f"{stats.recent_postings_7d} posted in the last 7 days; "
                  f"top hiring employers: {employers}."),
            confidence=confidence_for(stats.total_postings),
            postings_behind_it=stats.total_postings),
    ]
    if stats.salary_median:
        insights.append(Insight(
            text=(f"Median advertised pay is {_money(stats.salary_median, currency)} "
                  f"per year (middle 50%: {_money(stats.salary_p25, currency)}"
                  f"–{_money(stats.salary_p75, currency)}); "
                  f"{stats.salary_disclosure_percent}% of postings disclose pay."),
            confidence=confidence_for(stats.salary_disclosed),
            postings_behind_it=stats.salary_disclosed))
    else:
        insights.append(Insight(
            text="No posting disclosed a usable salary; pay guidance is directional only.",
            confidence=Confidence.low, postings_behind_it=0))
    if stats.top_skills:
        top = stats.top_skills[0]
        insights.append(Insight(
            text=(f"Most-requested skill is {top.skill} "
                  f"({top.share_percent}% of postings), followed by "
                  f"{', '.join(top_skill_names[1:4])}."),
            confidence=confidence_for(stats.total_postings),
            postings_behind_it=stats.total_postings))

    salary_band = (
        f"{_money(stats.salary_p25, currency)}–{_money(stats.salary_p75, currency)} per year"
        if stats.salary_median else "Insufficient disclosed pay; benchmark before posting")
    brief = MarketBrief(
        role=request.role,
        location=request.location,
        summary=(
            f"The {request.role} market in {request.location} shows "
            f"{stats.total_postings} relevant open postings. "
            f"Hiring outlook is {outlook.value.lower()}: {reason}"),
        insights=insights,
        recommendations=Recommendations(
            suggested_title=request.role.title(),
            salary_band=salary_band,
            top_skills=top_skill_names),
        hiring_outlook=outlook,
        outlook_reason=reason,
        stats=stats,
        run_notes=run_notes,
    )
    if llm:
        brief = _polish_with_llm(brief, llm) or brief
    return brief


def _polish_with_llm(brief: MarketBrief, llm) -> MarketBrief | None:
    """Let the LLM rewrite summary/insight text; keep every number fixed."""
    from pydantic import BaseModel

    class Wording(BaseModel):
        summary: str
        insight_texts: list[str]

    try:
        wording = llm.with_structured_output(Wording).invoke(
            "Rewrite this market brief summary and insight texts to be crisp "
            "and client-ready. Keep ALL numbers exactly as given; do not add "
            "facts. Return the same number of insight texts, in order.\n\n"
            f"Summary: {brief.summary}\n"
            + "\n".join(f"Insight {i+1}: {ins.text}"
                        for i, ins in enumerate(brief.insights))
        )
        if len(wording.insight_texts) != len(brief.insights):
            return None
        brief.summary = wording.summary
        for insight, text in zip(brief.insights, wording.insight_texts):
            insight.text = text
        return brief
    except Exception:
        return None  # malformed LLM output: keep deterministic brief


def brief_to_markdown(brief: MarketBrief) -> str:
    """Human-readable version of the same structured brief."""
    lines = [
        f"# Talent Market Brief: {brief.role} — {brief.location}",
        "",
        brief.summary,
        "",
        "## Insights",
    ]
    for ins in brief.insights:
        lines.append(f"- {ins.text} "
                     f"_(Confidence: {ins.confidence.value}, "
                     f"based on {ins.postings_behind_it} postings)_")
    rec = brief.recommendations
    lines += [
        "",
        "## Recommendations",
        f"- Suggested title: {rec.suggested_title}",
        f"- Salary band: {rec.salary_band}",
        f"- Lead skills: {', '.join(rec.top_skills) or 'n/a'}",
        "",
        "## Hiring outlook",
        f"**{brief.hiring_outlook.value}** — {brief.outlook_reason}",
        "",
        "## Run notes",
        f"- Postings analysed: {brief.run_notes.postings_analysed}",
    ]
    for q, a in zip(brief.run_notes.questions_asked, brief.run_notes.answers_given):
        lines.append(f"- Asked: {q} → Answer: {a}")
    for assumption in brief.run_notes.assumptions:
        lines.append(f"- Assumption: {assumption}")
    return "\n".join(lines) + "\n"
