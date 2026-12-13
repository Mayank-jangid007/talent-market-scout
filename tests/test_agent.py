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


def test_empty_role_and_location_pause_not_garbage():
    from fastapi.testclient import TestClient
    from scout.web import app
    client = TestClient(app)
    paused = client.post("/api/run", json={
        "role": "", "location": "", "mock": True}).json()
    assert paused["status"] == "paused"
    assert 1 <= len(paused["questions"]) <= 3
    done = client.post("/api/resume", json={
        "thread_id": paused["thread_id"],
        "answers": ["Frontend Developer", "Gurugram", "mid"]}).json()
    assert done["status"] == "done" and done["mock"] is True
    assert done["brief"]["role"] == "Frontend Developer"
    assert done["brief"]["location"] == "Gurugram"


def test_resume_unknown_thread_is_410_not_500():
    from fastapi.testclient import TestClient
    from scout.web import app
    client = TestClient(app, raise_server_exceptions=False)
    r = client.post("/api/resume", json={"thread_id": "nope", "answers": []})
    assert r.status_code == 410
    assert "expired" in r.json()["detail"]


def test_salary_period_normalisation():
    from scout.tools import _normalise
    hourly = _normalise({"id": "1", "title": "T", "salary_min": 50,
                         "salary_max": 60})
    assert hourly.salary_min == 50 * 2080
    monthly = _normalise({"id": "2", "title": "T", "salary_min": 50000 // 10,
                          "salary_max": 8000})
    assert monthly.salary_min == 5000 * 12
    swapped = _normalise({"id": "3", "title": "T", "salary_min": 900000,
                          "salary_max": 700000})
    assert swapped.salary_min == 700000 and swapped.salary_max == 900000


def test_currency_follows_country():
    from scout.brief import build_brief
    from scout.schemas import MarketStats, RunNotes
    stats = MarketStats(total_postings=30, salary_disclosed=10,
                        salary_median=60000, salary_p25=50000,
                        salary_p75=70000)
    brief = build_brief(HiringRequest(role="Analyst", location="London",
                                      country="gb"),
                        stats, RunNotes(postings_analysed=30))
    assert "GBP" in brief.recommendations.salary_band


def test_setbusy_toggles_spinner_without_crashing():
    """Regression: setBusy(true) swaps .arr for .spin; setBusy(false)
    must find the spinner, not crash on the missing arrow (which left
    the button spinning and clarifying questions unrendered)."""
    import shutil
    import subprocess

    from scout.web import PAGE

    assert "querySelector('.arr, .spin')" in PAGE
    node = shutil.which("node")
    if not node:
        return
    script = r"""
const src = require('fs').readFileSync(process.argv[1], 'utf8');
class El { constructor(cls){this.cls=cls;this.disabled=false;this.textContent='';}
  set outerHTML(html){ const n = new El(html.match(/class="(\w+)"/)[1]);
    n.parent = this.parent;
    this.parent.children[this.parent.children.indexOf(this)] = n; } }
const btn = new El('btn'); btn.children = [new El('arr')];
btn.children[0].parent = btn;
btn.querySelector = s => btn.children.find(c =>
  s.split(',').some(x => x.trim() === '.' + c.cls)) || null;
const els = {'#run-btn': btn, '#run-btn-text': new El('t')};
const $ = s => els[s];
eval(src.match(/function setBusy[\s\S]*?\n\}/)[0]);
setBusy(true);  if (btn.children[0].cls !== 'spin') process.exit(2);
setBusy(false); if (btn.children[0].cls !== 'arr') process.exit(3);
setBusy(true); setBusy(false);  // repeatable across runs
console.log('ok');
"""
    import pathlib
    web_py = pathlib.Path(__file__).parent.parent / "scout" / "web.py"
    out = subprocess.run([node, "-e", script, str(web_py)],
                         capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    assert "ok" in out.stdout


def test_garbage_role_pauses_not_brief():
    """Regression: role 'g' live produced a 49-posting brief. Short /
    gibberish roles must pause with clarifying questions instead."""
    from fastapi.testclient import TestClient
    from scout.web import app
    client = TestClient(app)
    for role in ("g", "ab", "xyz", "asdfgh", "aaaa", "job"):
        paused = client.post("/api/run", json={
            "role": role, "location": "gurgaon", "mock": True}).json()
        assert paused["status"] == "paused", role
        assert any("which role" in q.lower() for q in paused["questions"]), role
    # Answering with a real role resumes to a brief for that role.
    paused = client.post("/api/run", json={
        "role": "g", "location": "gurgaon", "mock": True}).json()
    done = client.post("/api/resume", json={
        "thread_id": paused["thread_id"],
        "answers": ["Frontend Developer", "mid"]}).json()
    assert done["status"] == "done"
    assert done["brief"]["role"] == "Frontend Developer"


def test_garbage_answer_pauses_again_then_recovers():
    """Regression: role 'g', answered 'g' again, produced a live
    48-posting brief. The answer must be validated and re-asked."""
    from fastapi.testclient import TestClient
    from scout.web import app
    client = TestClient(app)
    paused = client.post("/api/run", json={
        "role": "g", "location": "gurgaon", "mock": True}).json()
    assert paused["status"] == "paused"
    again = client.post("/api/resume", json={
        "thread_id": paused["thread_id"],
        "answers": ["g", "mid"]}).json()
    assert again["status"] == "paused", again
    assert any("still unclear" in q.lower() and "which role" in q.lower()
               for q in again["questions"])
    done = client.post("/api/resume", json={
        "thread_id": again["thread_id"],
        "answers": ["Frontend Developer"]}).json()
    assert done["status"] == "done"
    assert done["brief"]["role"] == "Frontend Developer"


def test_repeated_garbage_answers_end_unclear_no_brief_no_fetch():
    """Garbage every time: capped pauses, then a clear no-brief state.
    No fetch may run for a nonsense role (mock or live)."""
    from fastapi.testclient import TestClient
    from scout.web import app
    client = TestClient(app)
    paused = client.post("/api/run", json={
        "role": "g", "location": "gurgaon", "mock": True}).json()
    result = paused
    for _ in range(5):  # more than the cap: must terminate, not loop
        if result["status"] != "paused":
            break
        result = client.post("/api/resume", json={
            "thread_id": result["thread_id"],
            "answers": ["g"] * len(result["questions"])}).json()
    assert result["status"] == "unclear", result
    assert "brief" not in result
    assert "no search was run" in result["message"]
    # Same via the graph directly: no brief, zero fetch attempts.
    graph_result = run(HiringRequest(role="g", location="gurgaon"),
                       mock=True, answers=["g", "g"])
    assert graph_result["clarification_failed"] is True
    assert "brief" not in graph_result
    assert graph_result["fetch_attempts"] == 0
    assert graph_result["postings"] == []


def test_garbage_kind_and_location_answers_repause():
    from fastapi.testclient import TestClient
    from scout.web import app
    client = TestClient(app)
    # 'Engineer' + kind answer 'g' must not become role 'g Engineer'.
    paused = client.post("/api/run", json={
        "role": "Engineer", "location": "Texas", "mock": True}).json()
    again = client.post("/api/resume", json={
        "thread_id": paused["thread_id"],
        "answers": ["g", "Austin", "Mid"]}).json()
    assert again["status"] == "paused"
    done = client.post("/api/resume", json={
        "thread_id": again["thread_id"],
        "answers": ["Software"]}).json()
    assert done["status"] == "done"
    assert done["brief"]["role"] == "Software Engineer"
    # Garbage city answer re-asks; garbage seniority never reaches plan.
    paused = client.post("/api/run", json={
        "role": "g", "location": "x", "mock": True}).json()
    again = client.post("/api/resume", json={
        "thread_id": paused["thread_id"],
        "answers": ["Data Analyst", "zz", "g"]}).json()
    assert again["status"] == "paused"
    assert any("which city" in q.lower() for q in again["questions"])
    done = client.post("/api/resume", json={
        "thread_id": again["thread_id"],
        "answers": ["Gurugram"]}).json()
    assert done["status"] == "done"
    assert done["brief"]["location"] == "Gurugram"


def test_acronym_roles_do_not_pause():
    for role in ("SDE", "ML Engineer", "SQL Developer", "Data Analyst"):
        result = run(HiringRequest(role=role, location="Bangalore"),
                     mock=True)
        assert result["clarifying_questions"] == [], role


def test_relevance_filter_drops_unrelated():
    from scout.tools import filter_relevant
    postings = [
        Posting(id="1", title="Frontend Developer", company="A",
                location="Gurgaon", description="React apps"),
        Posting(id="2", title="Sales Executive", company="B",
                location="Gurgaon", description="Sell things"),
        Posting(id="3", title="UI Engineer", company="C",
                location="Gurgaon",
                description="Frontend developer wanted for web UI"),
        Posting(id="4", title="Backend Development Lead", company="D",
                location="Gurgaon", description="APIs"),
    ]
    kept = filter_relevant(postings, "Frontend Developer")
    assert [p.id for p in kept] == ["1", "3"]
    # Garbage keyword: drop everything, never count unrelated postings.
    for role in ("g", "xyz", "asdfgh", "g Engineer", "job", ""):
        assert filter_relevant(postings, role) == [], role


def test_money_grouping_matches_currency():
    """USD uses Western grouping, INR Indian grouping (13 Dec bug)."""
    from scout.brief import _money
    assert _money(1020000, "USD") == "USD 1,020,000"
    assert _money(1020000, "INR") == "INR 10,20,000"
    assert _money(1450000, "INR") == "INR 14,50,000"
    assert _money(None, "USD") == "not disclosed"


def test_title_casing_normalised():
    """Typed casing never reaches the heading (13 Dec bug)."""
    from scout.schemas import normalise_title
    assert normalise_title("software Engineer") == "Software Engineer"
    assert normalise_title("austin") == "Austin"
    assert normalise_title("sql developer") == "SQL Developer"
    assert normalise_title("iOS developer") == "iOS Developer"


def test_web_page_has_json_brief_actions():
    """Assessment wants JSON + Markdown; page must offer both."""
    from scout.web import PAGE
    assert "Full brief as JSON" in PAGE
    assert "download-json" in PAGE and "copy-json" in PAGE
    assert "fmtMoney" in PAGE  # currency-aware grouping, not always en-IN


# --- LLM provider selection (env-based; dummy keys, no API calls) ---

def _clear_llm_env(monkeypatch):
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GEMINI_MODEL",
                 "OPENAI_API_KEY", "OPENAI_MODEL"):
        monkeypatch.delenv(name, raising=False)


def test_no_llm_key_means_fallback(monkeypatch):
    from scout import config
    _clear_llm_env(monkeypatch)
    assert config.llm_provider() is None
    assert config.has_llm() is False
    assert config.get_llm() is None


def test_gemini_key_selects_gemini(monkeypatch):
    from scout import config
    _clear_llm_env(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "dummy")
    assert config.llm_provider() == "gemini"
    llm = config.get_llm()
    assert type(llm).__name__ == "ChatGoogleGenerativeAI"
    assert llm.model == "gemini-3.8-flash"


def test_google_api_key_alias_and_model_override(monkeypatch):
    from scout import config
    _clear_llm_env(monkeypatch)
    monkeypatch.setenv("GOOGLE_API_KEY", "dummy")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    assert config.llm_provider() == "gemini"
    assert config.get_llm().model == "gemini-3.5-flash-lite"


def test_gemini_wins_over_openai(monkeypatch):
    from scout import config
    _clear_llm_env(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "dummy")
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    assert config.llm_provider() == "gemini"


def test_openai_only_still_works(monkeypatch):
    from scout import config
    _clear_llm_env(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    assert config.llm_provider() == "openai"
    llm = config.get_llm()
    assert type(llm).__name__ == "ChatOpenAI"
    assert llm.model_name == "gpt-4o-mini"
