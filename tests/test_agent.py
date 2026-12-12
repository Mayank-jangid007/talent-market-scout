"""Offline tests: graph flow, pause/resume, retry loop, brief, analysis."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scout import graph as graph_module
from scout.analysis import analyse, canonical_skill
from scout.cli import run
from scout.mock_data import mock_postings
from scout.schemas import HiringRequest, Posting
from scout.tools import dedupe


def test_clear_request_runs_straight_through():
    result = run(HiringRequest(role="Data Analyst", location="Bangalore"),
                 mock=True)
    brief = result["brief"]
    assert brief.stats.total_postings >= 20
    assert brief.hiring_outlook.value in (
        "Favourable", "Competitive", "Hard to fill")
    assert brief.insights and brief.insights[0].postings_behind_it > 0
    assert result["clarifying_questions"] == []


def test_ambiguous_request_pauses_and_resumes():
    result = run(HiringRequest(role="Engineer", location="Texas"),
                 mock=True, answers=["Software", "Austin", "Mid"])
    brief = result["brief"]
    assert brief.role == "Software Engineer"
    assert brief.location == "Austin"
    assert len(brief.run_notes.questions_asked) == 3
    assert brief.run_notes.answers_given == ["Software", "Austin", "Mid"]


def test_retry_loop_broadens_then_stops(monkeypatch):
    """Few postings every time -> exactly 1 fetch + 2 retries, then brief."""
    calls = {"n": 0}
    from langchain_core.tools import tool

    @tool
    def search_jobs(what: str, where: str, country: str = "in",
                    max_days_old: int = 30) -> list[dict]:
        """Stub tool returning only 3 postings."""
        calls["n"] += 1
        return [p.model_dump() for p in mock_postings(what, where, 3)]

    monkeypatch.setattr(graph_module, "search_jobs", search_jobs)
    result = run(HiringRequest(role="Quantum Gardener", location="Bangalore"))
    assert result["fetch_attempts"] == 3          # 1 + 2 retries, no more
    assert result["brief"].stats.total_postings <= 9
    assert any("directional" in a
               for a in result["brief"].run_notes.assumptions)


def test_api_failure_still_produces_brief(monkeypatch):
    from langchain_core.tools import tool
    from scout.tools import JobsAPIError

    @tool
    def search_jobs(what: str, where: str, country: str = "in",
                    max_days_old: int = 30) -> list[dict]:
        """Stub tool that always fails like a rate-limited API."""
        raise JobsAPIError("Adzuna HTTP 429")

    monkeypatch.setattr(graph_module, "search_jobs", search_jobs)
    result = run(HiringRequest(role="Data Analyst", location="Bangalore"))
    assert result["brief"].stats.total_postings == 0
    assert result["brief"].hiring_outlook.value == "Hard to fill"


def test_dedupe_and_skill_variants():
    postings = mock_postings("Data Analyst", "Bangalore", 10)
    assert len(dedupe(postings + postings)) == len(dedupe(postings))
    assert canonical_skill("Postgres") == "PostgreSQL"
    assert canonical_skill("reactjs") == "React"


def test_analysis_batches_and_salary_stats():
    postings = mock_postings("Data Analyst", "Bangalore", 250)
    # Make ids/titles unique so dedupe is not what limits us here.
    for i, p in enumerate(postings):
        p.id = f"p-{i}"
    stats = analyse(postings)
    assert stats.batches_used == 3               # 250 -> 100+100+50
    assert stats.salary_median is not None
    assert stats.salary_p25 <= stats.salary_median <= stats.salary_p75
    assert 0 < stats.salary_disclosure_percent < 100
    sql = next(s for s in stats.top_skills if s.skill == "SQL")
    assert sql.postings <= stats.total_postings  # counted once per posting


def test_web_ui_pause_and_resume():
    """Web UI: ambiguous request pauses, answers resume to a brief."""
    from fastapi.testclient import TestClient

    from scout.web import app

    client = TestClient(app)
    paused = client.post("/api/run", json={
        "role": "Engineer", "location": "Texas", "mock": True}).json()
    assert paused["status"] == "paused"
    assert len(paused["questions"]) == 3
    done = client.post("/api/resume", json={
        "thread_id": paused["thread_id"],
        "answers": ["Software", "Austin", "Mid"]}).json()
    assert done["status"] == "done"
    assert done["brief"]["role"] == "Software Engineer"
    assert done["brief"]["location"] == "Austin"
    # Sample postings: up to 10, with evidence fields, in API + brief.
    samples = done["sample_postings"]
    assert 0 < len(samples) <= 10
    assert samples == done["brief"]["sample_postings"]
    for p in samples:
        assert p["title"] and p["company"] and p["location"]
        assert "salary_min" in p and "created" in p and "url" in p
    assert "Sample postings analysed" in done["markdown"]


def test_sample_postings_capped_and_recent_first():
    from scout.brief import sample_postings

    postings = mock_postings("Data Analyst", "Bangalore", 30)
    samples = sample_postings(postings)
    assert len(samples) == 10
    dates = [p.created for p in samples]
    assert dates == sorted(dates, reverse=True)
