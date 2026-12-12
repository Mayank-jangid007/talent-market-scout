"""Step 4: analyse postings into numbers.

All statistics are computed in plain Python (demand, compensation, skill
counts) so every figure in the brief is traceable. The LLM is used only to
extract skill names from free text when available; a keyword dictionary is
the fallback. Postings are processed in batches so >200 postings never
blow up one prompt/context.
"""

import re
import statistics
from collections import Counter
from datetime import datetime, timedelta, timezone

from .schemas import MarketStats, Posting, SkillCount

BATCH_SIZE = 100

# Spelling variants merged into one canonical skill name.
SKILL_VARIANTS = {
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL",
    "js": "JavaScript", "javascript": "JavaScript",
    "ts": "TypeScript", "typescript": "TypeScript",
    "reactjs": "React", "react.js": "React", "react": "React",
    "nodejs": "Node.js", "node.js": "Node.js", "node": "Node.js",
    "nextjs": "Next.js", "next.js": "Next.js",
    "ml": "Machine Learning", "machine learning": "Machine Learning",
    "aws": "AWS", "amazon web services": "AWS",
    "gcp": "GCP", "google cloud": "GCP",
    "k8s": "Kubernetes", "kubernetes": "Kubernetes",
    "powerbi": "Power BI", "power bi": "Power BI",
    "ms excel": "Excel", "excel": "Excel",
    "rest api": "REST APIs", "rest apis": "REST APIs", "restful": "REST APIs",
}

# Fallback dictionary used when no LLM key is configured.
KNOWN_SKILLS = [
    "Python", "SQL", "JavaScript", "TypeScript", "React", "Node.js",
    "Next.js", "Java", "C++", "Go", "AWS", "GCP", "Azure", "Docker",
    "Kubernetes", "PostgreSQL", "MySQL", "MongoDB", "Redis", "Excel",
    "Power BI", "Tableau", "Machine Learning", "Data Analysis",
    "Statistics", "REST APIs", "Git", "HTML", "CSS", "Django", "Flask",
    "FastAPI", "Spring Boot", "Angular", "Vue", "Pandas", "NumPy",
    "Spark", "Kafka", "Terraform", "CI/CD", "Figma", "Communication",
]


def canonical_skill(name: str) -> str:
    """'Postgres' -> 'PostgreSQL', 'reactjs' -> 'React', etc."""
    cleaned = name.strip().strip(".,;:")
    return SKILL_VARIANTS.get(cleaned.lower(), cleaned.title() if cleaned.islower() else cleaned)


def _skills_in_posting(posting: Posting) -> set[str]:
    """Keyword-scan one posting; a set, so each skill counts once per posting."""
    text = f"{posting.title} {posting.description}".lower()
    found = set()
    for skill in KNOWN_SKILLS:
        if re.search(r"(?<![a-z0-9])" + re.escape(skill.lower()) + r"(?![a-z0-9])", text):
            found.add(canonical_skill(skill))
    # Also catch variant spellings the dictionary lists separately.
    for variant, canonical in SKILL_VARIANTS.items():
        if re.search(r"(?<![a-z0-9])" + re.escape(variant) + r"(?![a-z0-9])", text):
            found.add(canonical)
    return found


def _percentile(values: list[float], pct: float) -> float:
    """Simple percentile with linear interpolation (values pre-sorted)."""
    if len(values) == 1:
        return values[0]
    rank = (pct / 100) * (len(values) - 1)
    low = int(rank)
    high = min(low + 1, len(values) - 1)
    return values[low] + (values[high] - values[low]) * (rank - low)


def _llm_skills(batch: list[Posting], llm) -> list[set[str]] | None:
    """Ask the LLM for skills per posting (structured output).

    Returns one set per posting, or None on any failure so the caller can
    fall back to the keyword scan. Numbers are still counted in Python.
    """
    from pydantic import BaseModel

    class SkillsPerPosting(BaseModel):
        skills: list[list[str]]  # skills[i] = skills in posting i

    listing = "\n\n".join(
        f"[{i}] {p.title}\n{p.description[:600]}" for i, p in enumerate(batch)
    )
    try:
        result = llm.with_structured_output(SkillsPerPosting).invoke(
            "Extract the concrete skills/tools each job posting asks for. "
            "Return one list per posting, in order. Use canonical names "
            "(e.g. PostgreSQL not Postgres).\n\n" + listing
        )
        if len(result.skills) != len(batch):
            return None
        return [{canonical_skill(s) for s in skills} for skills in result.skills]
    except Exception:
        return None


def analyse(postings: list[Posting], llm=None) -> MarketStats:
    """Compute demand, compensation and skills, batching large inputs."""
    total = len(postings)
    batches = [postings[i:i + BATCH_SIZE] for i in range(0, total, BATCH_SIZE)] or [[]]

    employers: Counter = Counter()
    skill_counter: Counter = Counter()
    salaries: list[float] = []
    disclosed = 0
    recent = 0
    week_ago = datetime.now(timezone.utc) - timedelta(days=7)

    for batch in batches:
        # LLM extraction per batch; keyword scan if no LLM or it fails.
        llm_skills = _llm_skills(batch, llm) if llm else None
        for i, p in enumerate(batch):
            employers[p.company] += 1
            # Only real disclosed salaries count; predicted ones would
            # quietly invent a market rate, so they are excluded.
            if p.salary_min and not p.salary_predicted:
                disclosed += 1
                salaries.append((p.salary_min + (p.salary_max or p.salary_min)) / 2)
            if p.created:
                try:
                    created = datetime.fromisoformat(p.created.replace("Z", "+00:00"))
                    if created >= week_ago:
                        recent += 1
                except ValueError:
                    pass  # messy date: ignore, do not crash
            skills = llm_skills[i] if llm_skills else _skills_in_posting(p)
            for skill in skills:
                skill_counter[skill] += 1

    salaries.sort()
    top_skills = [
        SkillCount(skill=s, postings=c,
                   share_percent=round(100 * c / total, 1) if total else 0.0)
        for s, c in skill_counter.most_common(10)
    ]
    return MarketStats(
        total_postings=total,
        recent_postings_7d=recent,
        top_employers=employers.most_common(5),
        salary_disclosed=disclosed,
        salary_disclosure_percent=round(100 * disclosed / total, 1) if total else 0.0,
        salary_median=round(statistics.median(salaries)) if salaries else None,
        salary_p25=round(_percentile(salaries, 25)) if salaries else None,
        salary_p75=round(_percentile(salaries, 75)) if salaries else None,
        top_skills=top_skills,
        batches_used=len(batches),
    )
