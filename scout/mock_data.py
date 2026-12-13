"""Offline fixture postings for tests and `--mock` demo runs.

Clearly labelled mock data: it lets anyone run the full graph (pause,
retry loop, brief) without API keys. Real runs use Adzuna via tools.py.
"""

from datetime import datetime, timedelta, timezone

from .schemas import Posting, normalise_title

_COMPANIES = ["Acme Analytics", "DataWorks", "FinEdge", "CloudNine",
              "RetailIQ", "HealthMetrics", "LogiTrack", "EduSpark"]
_SKILL_SETS = [
    "Python, SQL, Excel, Power BI",
    "SQL, Tableau, Statistics, Python",
    "Python, Pandas, SQL, Machine Learning",
    "Excel, SQL, Data Analysis, Communication",
    "Postgres, Python, REST APIs, Git",
]


def mock_postings(role: str, location: str, count: int = 30) -> list[Posting]:
    """Generate `count` realistic-looking postings for the given request."""
    now = datetime.now(timezone.utc)
    postings = []
    for i in range(count):
        salary = 600_000 + (i % 10) * 80_000  # INR/year spread
        postings.append(Posting(
            id=f"mock-{i}",
            title=f"{normalise_title(role)} — Team {i % 6}" + (" (Senior)" if i % 5 == 0 else ""),
            company=_COMPANIES[i % len(_COMPANIES)],
            location=location,
            description=(f"We are hiring a {role} in {location}. "
                         f"Required skills: {_SKILL_SETS[i % len(_SKILL_SETS)]}. "
                         "You will analyse data and present insights."),
            # Every 3rd posting hides salary, like the real market.
            salary_min=None if i % 3 == 0 else salary,
            salary_max=None if i % 3 == 0 else salary + 200_000,
            salary_predicted=False,
            created=(now - timedelta(days=i % 14)).isoformat(),
            url=f"https://example.com/jobs/mock-{i}",
        ))
    return postings
