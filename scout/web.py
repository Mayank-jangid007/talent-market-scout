"""Minimal web UI for the Talent Market Scout Agent (FastAPI).

One page, three endpoints:
  GET  /            the page (form + pause questions + brief)
  POST /api/run     start a run; may return {"status": "paused", ...}
  POST /api/resume  answer the clarifying questions, get the brief

The pause is the real LangGraph interrupt(): the graph freezes, the
checkpointer holds the state under a thread_id, and /api/resume sends
Command(resume=answers) on that same thread.

Note for serverless hosting (Vercel): the checkpointer is in memory, so
a paused run lives in one warm instance. That is fine for a demo; a
production version would use a persistent checkpointer (e.g. Postgres).
"""

import uuid

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from langchain_core.tools import tool
from langgraph.types import Command
from pydantic import BaseModel

from . import graph as graph_module
from .brief import brief_to_markdown
from .config import has_adzuna
from .graph import build_graph
from .mock_data import mock_postings
from .schemas import HiringRequest

app = FastAPI(title="Talent Market Scout Agent")

# One compiled graph for the process; each run gets its own thread_id.
_graph = build_graph()
_real_search_jobs = graph_module.search_jobs


@tool
def _mock_search_jobs(what: str, where: str, country: str = "in",
                      max_days_old: int = 30) -> list[dict]:
    """Offline fixture search (demo without burning API calls)."""
    count = 30 if len(what.split()) <= 2 else 6
    return [p.model_dump()
            for p in mock_postings(what, where or "Remote", count)]


class RunRequest(BaseModel):
    role: str
    location: str
    seniority: str | None = None
    work_mode: str | None = None
    country: str | None = None
    mock: bool = False


class ResumeRequest(BaseModel):
    thread_id: str
    answers: list[str]


def _result_payload(result: dict, thread_id: str, mock: bool) -> dict:
    """Turn a graph result into the JSON the page expects."""
    if "__interrupt__" in result:  # graph paused: ask the user
        payload = result["__interrupt__"][0].value
        return {"status": "paused", "thread_id": thread_id,
                "questions": payload["questions"], "mock": mock}
    brief = result["brief"]
    return {"status": "done", "thread_id": thread_id, "mock": mock,
            "brief": brief.model_dump(mode="json"),
            "markdown": brief_to_markdown(brief)}


@app.post("/api/run")
def run_agent(body: RunRequest):
    # Honest labelling: no Adzuna keys -> fixtures, and we say so.
    mock = body.mock or not has_adzuna()
    graph_module.search_jobs = _mock_search_jobs if mock else _real_search_jobs
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    request = HiringRequest(role=body.role, location=body.location,
                            seniority=body.seniority or None,
                            work_mode=body.work_mode or None,
                            country=body.country or None)
    result = _graph.invoke({"request": request}, config)
    return JSONResponse(_result_payload(result, thread_id, mock))


@app.post("/api/resume")
def resume_agent(body: ResumeRequest):
    config = {"configurable": {"thread_id": body.thread_id}}
    result = _graph.invoke(Command(resume=body.answers), config)
    # mock flag is unknown after resume; brief run notes carry the truth.
    return JSONResponse(_result_payload(result, body.thread_id, mock=False))


@app.get("/api/health")
def health():
    return {"ok": True, "adzuna_configured": has_adzuna()}


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Talent Market Scout Agent</title>
<style>
 body{font-family:system-ui,sans-serif;max-width:760px;margin:2rem auto;
      padding:0 1rem;line-height:1.5;color:#1a1a1a}
 label{display:block;margin:.6rem 0 .2rem;font-weight:600}
 input,select{width:100%;padding:.5rem;border:1px solid #bbb;border-radius:6px}
 button{margin-top:1rem;padding:.6rem 1.2rem;border:0;border-radius:6px;
        background:#14532d;color:#fff;font-size:1rem;cursor:pointer}
 button:disabled{opacity:.5}
 .card{border:1px solid #ddd;border-radius:8px;padding:1rem;margin-top:1rem}
 .note{color:#555;font-size:.9rem}
 pre{white-space:pre-wrap;background:#f6f6f6;padding:1rem;border-radius:8px}
</style></head><body>
<h1>Talent Market Scout Agent</h1>
<p>Give a hiring request. If it is vague, the agent pauses and asks
clarifying questions, then searches real job postings (Adzuna) and
writes an evidence-backed market brief.</p>
<form id="run-form">
 <label>Role <input name="role" required placeholder="Data Analyst"></label>
 <label>Location <input name="location" required placeholder="Bangalore"></label>
 <label>Seniority (optional)
  <select name="seniority"><option value="">—</option>
  <option>junior</option><option>mid</option><option>senior</option></select></label>
 <label style="font-weight:400"><input type="checkbox" name="mock"
   style="width:auto"> Offline demo data (no API call)</label>
 <button type="submit">Scout the market</button>
</form>
<div id="out"></div>
<script>
const out = document.getElementById('out');
let threadId = null;
async function post(url, data) {
  const r = await fetch(url, {method:'POST',
    headers:{'Content-Type':'application/json'}, body:JSON.stringify(data)});
  return r.json();
}
function show(data) {
  if (data.status === 'paused') {
    threadId = data.thread_id;
    out.innerHTML = '<div class="card"><h2>The agent needs a little ' +
      'more detail</h2>' + data.questions.map((q,i) =>
      `<label>${q}<input id="a${i}"></label>`).join('') +
      '<button id="resume">Answer & continue</button></div>';
    document.getElementById('resume').onclick = async () => {
      const answers = data.questions.map((_,i) =>
        document.getElementById('a'+i).value);
      out.innerHTML = '<p class="note">Searching postings…</p>';
      show(await post('/api/resume', {thread_id: threadId, answers}));
    };
  } else {
    out.innerHTML = '<div class="card">' +
      (data.mock ? '<p class="note">Offline demo data (fixtures), ' +
                   'not live postings.</p>' : '') +
      '<pre></pre></div>';
    out.querySelector('pre').textContent = data.markdown;
  }
}
document.getElementById('run-form').onsubmit = async (e) => {
  e.preventDefault();
  const f = new FormData(e.target);
  out.innerHTML = '<p class="note">Working…</p>';
  show(await post('/api/run', {role:f.get('role'), location:f.get('location'),
    seniority:f.get('seniority'), mock:f.get('mock') === 'on'}));
};
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
@app.get("/api/index.py", response_class=HTMLResponse,
         include_in_schema=False)
def index():
    return PAGE
