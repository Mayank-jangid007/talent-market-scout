"""Pydantic models: the shapes of data that flow through the agent.

Using models (instead of loose dicts) means bad data fails loudly at the
boundary instead of silently producing a wrong brief.
"""

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field

# Words that must keep their canonical casing in titles/locations.
_CANONICAL_WORDS = {
    "sql": "SQL", "hr": "HR", "qa": "QA", "ml": "ML", "ai": "AI",
    "pm": "PM", "cto": "CTO", "ceo": "CEO", "seo": "SEO", "ui": "UI",
    "ux": "UX", "ios": "iOS", "etl": "ETL", "sre": "SRE",
    "devops": "DevOps", "sde": "SDE", "api": "API", "aws": "AWS",
    "gcp": "GCP", "usa": "USA", "uk": "UK",
}


def normalise_title(text: str) -> str:
    """Tidy user-typed casing: 'software Engineer' -> 'Software Engineer'.

    Plain str.title() would break acronyms ('SQL' -> 'Sql', 'iOS' ->
    'Ios'), so known acronyms keep their canonical form and words the
    user already mixed-cased (e.g. 'McKinsey') are left alone.
    """
    words = []
    for word in (text or "").split():
        canonical = _CANONICAL_WORDS.get(word.lower().strip(".,"))
        if canonical:
            words.append(canonical)
        elif word.islower() or word.isupper():
            words.append(word.capitalize())
        else:
            words.append(word)
    return " ".join(words)


class HiringRequest(BaseModel):
    """What the user asked for (Step 1: intake)."""

    role: str
    location: str
    seniority: Optional[str] = None          # e.g. "junior", "senior"
    work_mode: Optional[str] = None          # "remote" / "on-site" / "hybrid"
    currency: Optional[str] = None           # e.g. "INR", "USD"
    country: Optional[str] = None            # Adzuna country code: in/us/gb...


class SearchPlan(BaseModel):
    """How we will search the jobs API (Step 3: plan)."""

    title_variants: list[str]
    location: str
    country: str = "in"
    max_days_old: int = 30
    target_postings: int = 50
    work_mode: Optional[str] = None     # remote adds a search keyword
    currency: Optional[str] = None      # display currency for the brief


class Posting(BaseModel):
    """One job posting, normalised from the Adzuna response."""

    id: str
    title: str
    company: str = "Unknown"
    location: str = ""
    description: str = ""
    salary_min: Optional[float] = None       # annual, in the local currency
    salary_max: Optional[float] = None
    salary_predicted: bool = False           # Adzuna guessed it, not disclosed
    created: Optional[str] = None            # ISO date string
    url: str = ""


class SkillCount(BaseModel):
    skill: str
    postings: int                            # counted once per posting
    share_percent: float


class MarketStats(BaseModel):
    """Deterministic numbers computed from postings (Step 4: analyse).

    These are calculated in plain Python, never by the LLM, so every number
    in the brief traces back to real postings.
    """

    total_postings: int
    recent_postings_7d: int = 0
    top_employers: list[tuple[str, int]] = []
    salary_disclosed: int = 0                # postings with a real salary
    salary_disclosure_percent: float = 0.0
    salary_median: Optional[float] = None
    salary_p25: Optional[float] = None       # middle-50% band: p25..p75
    salary_p75: Optional[float] = None
    top_skills: list[SkillCount] = []
    batches_used: int = 1


class Confidence(str, Enum):
    high = "High"
    medium = "Medium"
    low = "Low"


class Insight(BaseModel):
    text: str
    confidence: Confidence
    postings_behind_it: int


class Recommendations(BaseModel):
    suggested_title: str
    salary_band: str
    top_skills: list[str]


class Outlook(str, Enum):
    favourable = "Favourable"
    competitive = "Competitive"
    hard_to_fill = "Hard to fill"


class SamplePosting(BaseModel):
    """One analysed posting shown as evidence in the brief (max 10).

    Only the fields a reader needs to verify the brief: what the job is,
    who posted it, where, when, advertised pay (if any) and the link.
    """

    title: str
    company: str = "Unknown"
    location: str = ""
    salary_min: Optional[float] = None       # annual, local currency
    salary_max: Optional[float] = None
    salary_predicted: bool = False           # guessed by Adzuna, not disclosed
    created: Optional[str] = None            # ISO date string
    url: str = ""


class RunNotes(BaseModel):
    questions_asked: list[str] = []
    answers_given: list[str] = []
    postings_analysed: int = 0
    assumptions: list[str] = []


class MarketBrief(BaseModel):
    """The final structured output (Step 5). Produced via Pydantic, always."""

    role: str
    location: str
    summary: str = Field(description="2-3 sentences on this market")
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: Outlook
    outlook_reason: str
    stats: MarketStats
    run_notes: RunNotes
    sample_postings: list[SamplePosting] = []   # up to 10, evidence
