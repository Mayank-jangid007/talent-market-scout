"""The jobs API exposed as a LangChain tool.

`search_jobs` is decorated with @tool, which turns a normal Python function
into a tool the LLM can decide to call: the model reads the docstring and
argument types, then chooses the arguments itself (tool calling). The same
function can also be invoked directly in code when no LLM is available.
"""

import re

import requests
from langchain_core.tools import tool

from .config import adzuna_credentials
from .schemas import Posting

ADZUNA_BASE = "https://api.adzuna.com/v1/api/jobs"


class JobsAPIError(Exception):
    """Raised when the jobs API fails; the graph catches it and continues."""


def _normalise(raw: dict) -> Posting:
    """Convert one raw Adzuna result into our Posting model."""
    salary_min = raw.get("salary_min")
    salary_max = raw.get("salary_max")
    # Adzuna usually returns annual figures, but some postings carry
    # monthly or hourly pay. Normalise everything to annual so the
    # median mixes one period only: <1000 reads as hourly (x2080 work
    # hours), 1000-9999 as monthly (x12). Non-positive = undisclosed.
    for name in ("salary_min", "salary_max"):
        value = raw.get(name)
        if not value or value <= 0:
            raw[name] = None
        elif value < 1000:
            raw[name] = value * 2080
        elif value < 10000:
            raw[name] = value * 12
    if raw.get("salary_min") and raw.get("salary_max") \
            and raw["salary_min"] > raw["salary_max"]:
        raw["salary_min"], raw["salary_max"] = \
            raw["salary_max"], raw["salary_min"]
    return Posting(
        id=str(raw.get("id", "")),
        title=raw.get("title", "").replace("<strong>", "").replace("</strong>", ""),
        company=(raw.get("company") or {}).get("display_name", "Unknown"),
        location=(raw.get("location") or {}).get("display_name", ""),
        description=raw.get("description", ""),
        salary_min=raw.get("salary_min"),
        salary_max=raw.get("salary_max"),
        salary_predicted=str(raw.get("salary_is_predicted", "0")) == "1",
        created=raw.get("created"),
        url=raw.get("redirect_url", ""),
    )


def fetch_adzuna(what: str, where: str, country: str = "in",
                 max_days_old: int = 30, results: int = 50) -> list[Posting]:
    """Call the Adzuna search API once and return normalised postings."""
    app_id, app_key = adzuna_credentials()
    if not (app_id and app_key):
        raise JobsAPIError("Adzuna keys missing: set ADZUNA_APP_ID/ADZUNA_APP_KEY in .env")
    url = f"{ADZUNA_BASE}/{country}/search/1"
    params = {
        "app_id": app_id,
        "app_key": app_key,
        "what": what,
        "where": where,
        "results_per_page": min(results, 50),  # Adzuna page cap
        "max_days_old": max_days_old,
        "sort_by": "date",
        "content-type": "application/json",
    }
    try:
        response = requests.get(url, params=params, timeout=20)
        response.raise_for_status()
    except requests.Timeout:
        raise JobsAPIError("Adzuna request timed out")
    except requests.HTTPError as exc:
        # 429 = rate limit; surface it, the graph will note it and continue
        raise JobsAPIError(f"Adzuna HTTP {exc.response.status_code}")
    except requests.RequestException as exc:
        raise JobsAPIError(f"Adzuna request failed: {exc}")
    return [_normalise(r) for r in response.json().get("results", [])]


@tool
def search_jobs(what: str, where: str, country: str = "in",
                max_days_old: int = 30) -> list[dict]:
    """Search real job postings. `what` is the job title/keywords,
    `where` is the city or region, `country` is a 2-letter code
    (in, us, gb, ...), `max_days_old` limits posting age."""
    postings = fetch_adzuna(what, where, country, max_days_old)
    return [p.model_dump() for p in postings]


def dedupe(postings: list[Posting]) -> list[Posting]:
    """Remove duplicates: same id, or same title+company+location."""
    seen_ids, seen_keys, unique = set(), set(), []
    for p in postings:
        key = (p.title.strip().lower(), p.company.strip().lower(),
               p.location.strip().lower())
        if p.id in seen_ids or key in seen_keys:
            continue
        seen_ids.add(p.id)
        seen_keys.add(key)
        unique.append(p)
    return unique


# Words that describe level/mode, not the role itself.
_NON_ROLE_WORDS = {"senior", "junior", "mid", "lead", "principal", "staff",
                   "remote", "hybrid", "onsite", "the", "and", "for"}
# Real role acronyms: short / no vowel, but searchable.
_KNOWN_ACRONYMS = {"sde", "hr", "qa", "ml", "ai", "pm", "cto", "ceo",
                   "seo", "ui", "ux", "ios", "sql", "etl", "sre", "devops"}


def _role_keywords(role: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9+#]+", role.lower())
            if w not in _NON_ROLE_WORDS
            and (len(w) >= 3 or w in _KNOWN_ACRONYMS)]


def _has_gibberish_token(role: str) -> bool:
    """True if any role word is nonsense ('g', 'xyz', 'asdfgh').

    Such a role must match nothing: the API keyword-matches loosely,
    so 'g' returns dozens of unrelated postings that must not count.
    """
    if role.strip().lower() in {"job", "work", "employee", "person",
                                 "candidate", "helper", "worker"}:
        return True
    for word in re.findall(r"[a-z]+", role.lower()):
        if word in _KNOWN_ACRONYMS or word in _NON_ROLE_WORDS:
            continue
        if len(word) < 3 or not re.search(r"[aeiou]", word) \
                or re.search(r"[^aeiou]{5,}", word) \
                or (len(set(word)) == 1 and len(word) > 2):
            return True
    return False


def _word_matches(keyword: str, words: list[str]) -> bool:
    """Match a keyword against title/description words, stem-tolerant:
    'developer' matches 'development', 'analyst' matches 'analysts'."""
    stem = keyword[:6] if len(keyword) >= 6 else keyword.rstrip("s")
    return any(w == keyword or w.startswith(stem) for w in words)


_GENERIC_TITLES = {"developer", "engineer", "analyst", "manager",
                   "designer", "consultant", "specialist", "executive",
                   "architect", "administrator", "scientist"}
_SYNONYMS = {"frontend": ["frontend", "front"], "backend": ["backend", "back"],
             "fullstack": ["fullstack", "full"]}


def filter_relevant(postings: list[Posting], role: str) -> list[Posting]:
    """Keep postings that actually mention the requested role.

    A generic title word alone is not enough: for "Frontend Developer"
    a "Backend Development Lead" posting is unrelated, so when the role
    has a specific keyword (frontend, data, software...) the title must
    match that, or the description must mention every role keyword.
    With no usable keywords, or a gibberish token in the role, NOTHING
    is kept — never count unrelated postings for a nonsense search.
    """
    keywords = _role_keywords(role)
    if not keywords or _has_gibberish_token(role):
        return []
    specific = [k for k in keywords if k not in _GENERIC_TITLES] or keywords

    def matches(keyword, words):
        return any(_word_matches(v, words)
                   for v in _SYNONYMS.get(keyword, [keyword]))

    kept = []
    for p in postings:
        title_words = re.findall(r"[a-z0-9+#]+", p.title.lower())
        if any(matches(k, title_words) for k in specific):
            kept.append(p)
            continue
        desc_words = re.findall(r"[a-z0-9+#]+", p.description.lower())
        if all(matches(k, desc_words) for k in keywords):
            kept.append(p)
    return kept
