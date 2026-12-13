"""Minimal dark Bento web UI for the Talent Market Scout Agent (FastAPI).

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
    count = 30 if len(what.split()) <= 3 else 6
    return [p.model_dump()
            for p in mock_postings(what, where or "Remote", count)]


class RunRequest(BaseModel):
    role: str = ""
    location: str = ""
    seniority: str | None = None
    work_mode: str | None = None
    currency: str | None = None
    country: str | None = None
    mock: bool = False


# Paused threads this process knows about: thread_id -> was_mock.
# On serverless a resume can land on a fresh instance that never saw the
# pause; then we say so (410) instead of crashing or hanging.
_paused_threads: dict[str, bool] = {}


class ResumeRequest(BaseModel):
    thread_id: str
    answers: list[str]


def _result_payload(result: dict, thread_id: str, mock: bool) -> dict:
    """Turn a graph result into the JSON the page expects."""
    if "__interrupt__" in result:  # graph paused: ask the user
        payload = result["__interrupt__"][0].value
        return {"status": "paused", "thread_id": thread_id,
                "questions": payload["questions"], "mock": mock}
    if result.get("clarification_failed") or "brief" not in result:
        # Still unclear after every pause: no search ran, no brief.
        return {"status": "unclear", "thread_id": thread_id,
                "mock": mock,
                "message": result.get("failure_message")
                or "Could not understand the role — no brief was made."}
    brief = result["brief"]
    return {"status": "done", "thread_id": thread_id, "mock": mock,
            "brief": brief.model_dump(mode="json"),
            # Up to 10 analysed postings as evidence (also in brief).
            "sample_postings": [p.model_dump(mode="json")
                                for p in brief.sample_postings],
            "markdown": brief_to_markdown(brief)}


@app.post("/api/run")
def run_agent(body: RunRequest):
    # Honest labelling: no Adzuna keys -> fixtures, and we say so.
    mock = body.mock or not has_adzuna()
    graph_module.search_jobs = _mock_search_jobs if mock else _real_search_jobs
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    request = HiringRequest(role=body.role.strip(),
                            location=body.location.strip(),
                            seniority=body.seniority or None,
                            work_mode=body.work_mode or None,
                            currency=body.currency or None,
                            country=body.country or None)
    try:
        result = _graph.invoke({"request": request}, config)
    except Exception as exc:  # never return an HTML 500 to the page
        return JSONResponse(status_code=502, content={
            "detail": f"The agent run failed ({exc}). Please try again."})
    payload = _result_payload(result, thread_id, mock)
    if payload["status"] == "paused":
        _paused_threads[thread_id] = mock
    return JSONResponse(payload)


@app.post("/api/resume")
def resume_agent(body: ResumeRequest):
    if body.thread_id not in _paused_threads:
        return JSONResponse(status_code=410, content={
            "detail": "This paused run has expired (the server restarted "
                      "or switched instance). Please start the scout again."})
    mock = _paused_threads.pop(body.thread_id)
    graph_module.search_jobs = _mock_search_jobs if mock else _real_search_jobs
    config = {"configurable": {"thread_id": body.thread_id}}
    try:
        result = _graph.invoke(Command(resume=body.answers), config)
    except Exception as exc:
        return JSONResponse(status_code=502, content={
            "detail": f"Resuming failed ({exc}). Please start again."})
    payload = _result_payload(result, body.thread_id, mock)
    if payload["status"] == "paused":  # paused again: keep it resumable
        _paused_threads[body.thread_id] = mock
    return JSONResponse(payload)


@app.get("/api/health")
def health():
    return {"ok": True, "adzuna_configured": has_adzuna()}


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Talent Market Scout Agent</title>
<meta name="description" content="An AI agent that scouts real job postings and writes an evidence-backed hiring market brief.">
<style>
:root{
  --bg:#0a0a0b; --ink:#f2f2f3; --muted:#a1a1aa; --faint:#71717a;
  --card:#141416; --card2:#17171a;
  --line:#26262a; --line2:#333338;
  --mint:#34d399; --cyan:#38bdf8; --violet:#a78bfa; --amber:#fbbf24;
  --rose:#fb7185; --grad:#34d399;
  --r:26px; --ease:cubic-bezier(.22,1,.36,1);
}
*{box-sizing:border-box;margin:0;padding:0}
html{scroll-behavior:smooth}
body{background:var(--bg);color:var(--ink);min-height:100vh;overflow-x:hidden;
  font-family:"Inter",system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
  -webkit-font-smoothing:antialiased;line-height:1.55}
::selection{background:rgba(61,220,151,.35)}
/* ---------- ambient background ---------- */
.aurora{display:none}




.grid-overlay{display:none}
.wrap{max-width:1180px;margin:0 auto;padding:26px 22px 72px}
/* ---------- nav ---------- */
nav{display:flex;align-items:center;justify-content:space-between;gap:14px;
  padding:12px 18px;border:1px solid var(--line);border-radius:999px;
  background:#101012;
  animation:rise .7s var(--ease) both}
.brand{display:flex;align-items:center;gap:11px;font-weight:700;letter-spacing:-.01em}
.orb{width:30px;height:30px;border-radius:9px;flex:none;background:var(--mint)}
.brand small{display:block;font-weight:500;color:var(--muted);font-size:.72rem;
  letter-spacing:.14em;text-transform:uppercase}
.badge{display:inline-flex;align-items:center;gap:8px;padding:8px 14px;
  border-radius:999px;border:1px solid var(--line2);font-size:.82rem;
  font-weight:600;background:var(--card);white-space:nowrap;
  transition:all .4s var(--ease)}
.badge .dot{width:8px;height:8px;border-radius:50%;background:var(--faint)}
.badge.live{border-color:rgba(61,220,151,.45);color:#a7f3d0;
  background:rgba(61,220,151,.09)}
.badge.live .dot{background:var(--mint)}
.badge.demo{border-color:rgba(251,191,36,.45);color:#fde68a;
  background:rgba(251,191,36,.08)}
.badge.demo .dot{background:var(--amber)}
  70%{box-shadow:0 0 0 9px rgba(61,220,151,0)}100%{box-shadow:0 0 0 0 rgba(61,220,151,0)}}
/* ---------- hero ---------- */
.hero{text-align:center;padding:64px 10px 40px;animation:rise .8s .08s var(--ease) both}
.hero .kicker{display:inline-block;padding:6px 14px;border-radius:999px;
  border:1px solid var(--line2);background:var(--card);color:var(--muted);
  font-size:.78rem;font-weight:600;letter-spacing:.16em;text-transform:uppercase}
.hero h1{font-size:clamp(2.5rem,6.4vw,4.4rem);line-height:1.04;letter-spacing:-.035em;
  font-weight:800;margin:22px auto 16px;max-width:820px}
.hero h1 .grad{color:var(--mint)}
.hero p{color:var(--muted);max-width:640px;margin:0 auto;font-size:1.06rem}
@keyframes rise{from{opacity:0}to{opacity:1}}
/* ---------- bento ---------- */
.bento{display:grid;grid-template-columns:repeat(12,1fr);gap:18px}
.card{position:relative;border:1px solid var(--line);border-radius:var(--r);
  background:var(--card);padding:26px;overflow:hidden;
  transition:border-color .25s}

.card:hover{border-color:var(--line2)}
.reveal{opacity:0;transition:opacity .5s ease}
.reveal.in{opacity:1}
.eyebrow{display:flex;align-items:center;gap:9px;font-size:.74rem;font-weight:700;
  letter-spacing:.17em;text-transform:uppercase;color:var(--muted);margin-bottom:14px}
.eyebrow .ic{width:28px;height:28px;border-radius:9px;display:grid;place-items:center;
  font-size:.95rem;background:#1a1a1e;border:1px solid var(--line)}
h2{font-size:1.32rem;letter-spacing:-.02em;line-height:1.25}
.sub{color:var(--muted);font-size:.94rem;margin-top:6px}
/* form card */
.form-card{grid-column:span 7}
.how-card{grid-column:span 5}
.field{margin-top:18px}
.field label{display:block;font-size:.82rem;font-weight:650;color:#cbd5e1;
  margin-bottom:8px;letter-spacing:.02em}
.field input[type=text]{width:100%;padding:15px 17px;border-radius:16px;
  border:1px solid var(--line2);background:#0e0e10;color:var(--ink);
  font-size:1.02rem;outline:none;transition:all .3s var(--ease)}
.field input::placeholder{color:var(--faint)}
.field input:focus{border-color:rgba(61,220,151,.65);
  box-shadow:0 0 0 3px rgba(52,211,153,.18);
  background:#0e0e10}
.two{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.chips{display:flex;gap:9px;flex-wrap:wrap}
.chip{padding:9px 17px;border-radius:999px;border:1px solid var(--line2);
  background:#1a1a1e;color:var(--muted);cursor:pointer;
  font-size:.9rem;font-weight:600;transition:all .3s var(--ease);user-select:none}
.chip:hover{color:var(--ink);border-color:var(--line2)}
.chip.on{color:#06251a;background:var(--mint);border-color:transparent}
.mode-row{display:flex;align-items:center;justify-content:space-between;gap:16px;
  margin-top:22px;padding:16px 18px;border-radius:18px;border:1px dashed var(--line2);
  background:#101012;transition:all .35s var(--ease)}
.mode-row.demo-on{border-color:rgba(251,191,36,.5);background:rgba(251,191,36,.06)}
.mode-row b{font-size:.95rem}
.mode-row p{color:var(--muted);font-size:.84rem;margin-top:2px}
.switch{position:relative;width:58px;height:32px;flex:none;cursor:pointer}
.switch input{opacity:0;width:0;height:0;position:absolute}
.track{position:absolute;inset:0;border-radius:999px;background:#2a2a2f;
  border:1px solid var(--line2);transition:all .35s var(--ease)}
.track::after{content:"";position:absolute;top:3px;left:3px;width:24px;height:24px;
  border-radius:50%;background:#e2e8f0;transition:all .35s var(--ease);
  }
.switch input:checked + .track{background:var(--amber);border-color:transparent}
.switch input:checked + .track::after{transform:translateX(26px);background:#fff7e0}
.btn{position:relative;display:inline-flex;align-items:center;gap:10px;
  margin-top:24px;padding:15px 28px;border:0;border-radius:999px;cursor:pointer;
  font-size:1.02rem;font-weight:750;color:#04150e;background:var(--mint);
  transition:background .25s,opacity .25s}
.btn:hover:not(:disabled){background:#2bc48d}
.btn:active:not(:disabled){opacity:.85}
.btn:disabled{opacity:.55;cursor:wait}
.btn .arr{transition:transform .35s var(--ease)}

.btn.ghost{background:#1a1a1e;color:var(--ink);
  border:1px solid var(--line2);box-shadow:none;padding:11px 20px;
  font-size:.9rem;margin-top:0}
.btn.ghost:hover{border-color:var(--line2);background:#1f1f23}
.spin{width:17px;height:17px;border-radius:50%;flex:none;
  border:2.5px solid rgba(4,21,14,.3);border-top-color:#04150e;
  animation:rot .7s linear infinite}
@keyframes rot{to{transform:rotate(360deg)}}
/* how it works */
.steps{display:flex;flex-direction:column;gap:6px;margin-top:8px}
.step{display:flex;gap:15px;padding:13px 12px;border-radius:18px;
  transition:background .3s,transform .3s var(--ease)}
.step:hover{background:#1a1a1e}
.step .n{width:36px;height:36px;flex:none;border-radius:12px;display:grid;
  place-items:center;font-weight:800;font-size:.92rem;color:#04150e;
  background:var(--mint)}
.step:nth-child(2) .n{background:#38bdf8}
.step:nth-child(3) .n{background:#a78bfa}
.step:nth-child(4) .n{background:#fbbf24}
.step b{display:block;font-size:.98rem}
.step p{color:var(--muted);font-size:.88rem;margin-top:1px}
/* status / loading */
#status{grid-column:span 12;display:none}
#status.show{display:block;animation:rise .6s var(--ease) both}
.loadbar{height:8px;border-radius:99px;background:#232327;
  overflow:hidden;margin-top:18px}
.loadbar i{display:block;height:100%;width:38%;border-radius:99px;
  background:var(--mint);animation:slide 1.5s var(--ease) infinite}
@keyframes slide{0%{transform:translateX(-110%)}100%{transform:translateX(280%)}}
.pulsing{animation:soft 1.8s ease-in-out infinite}
@keyframes soft{0%,100%{opacity:1}50%{opacity:.45}}
/* clarify */
#clarify{grid-column:span 12;display:none;border-color:#3b3355}
#clarify.show{display:block;animation:rise .65s var(--ease) both}
.q{margin-top:18px}
.q label{display:flex;gap:11px;align-items:flex-start;font-weight:620;
  font-size:1rem;margin-bottom:9px}
.q .qn{width:26px;height:26px;flex:none;border-radius:50%;display:grid;
  place-items:center;font-size:.8rem;font-weight:800;color:#1e1040;
  background:#a78bfa}
.q input{width:100%;padding:14px 16px;border-radius:15px;color:var(--ink);
  border:1px solid var(--line2);background:#101012;font-size:1rem;
  outline:none;transition:all .3s var(--ease)}
.q input:focus{border-color:rgba(167,139,250,.7);
  box-shadow:0 0 0 4px rgba(167,139,250,.16)}
/* results */
#results{display:none}
#results.show{display:grid}
.res-head{grid-column:span 12;padding:34px}
.res-head h2{font-size:clamp(1.6rem,3.4vw,2.3rem);letter-spacing:-.03em}
.res-head .summary{color:#c7cede;max-width:820px;margin-top:12px;font-size:1.03rem}
.pills{display:flex;gap:9px;flex-wrap:wrap;margin-top:20px}
.pill{padding:8px 15px;border-radius:999px;font-size:.85rem;font-weight:700;
  border:1px solid var(--line2);background:#101012}
.pill.good{color:#a7f3d0;border-color:rgba(61,220,151,.5);background:rgba(61,220,151,.1)}
.pill.warn{color:#fde68a;border-color:rgba(251,191,36,.5);background:rgba(251,191,36,.09)}
.pill.hot{color:#fecdd3;border-color:rgba(251,113,133,.5);background:rgba(251,113,133,.1)}
.pill.demo{color:#fde68a;border-color:rgba(251,191,36,.55);background:rgba(251,191,36,.12)}
.pill.live{color:#a7f3d0;border-color:rgba(61,220,151,.55);background:rgba(61,220,151,.12)}
.big{font-size:clamp(2.6rem,5vw,3.7rem);font-weight:850;letter-spacing:-.04em;
  line-height:1.02;color:var(--ink)}
.big-label{color:var(--muted);font-size:.92rem;margin-top:7px}
.demand{grid-column:span 4}.salary{grid-column:span 8}
.skills{grid-column:span 7}.employers{grid-column:span 5}
.insights{grid-column:span 7}.reco{grid-column:span 5}
.notes{grid-column:span 12}
.mini-row{display:flex;gap:12px;margin-top:20px}
.mini{flex:1;padding:15px;border-radius:18px;background:#101012;
  border:1px solid var(--line);transition:all .35s var(--ease)}
.mini:hover{border-color:var(--line2)}
.mini b{font-size:1.45rem;letter-spacing:-.02em;display:block}
.mini span{color:var(--muted);font-size:.8rem}
.salary .big{font-size:clamp(2rem,4.4vw,3.1rem)}
.band{margin-top:24px}
.band-track{position:relative;height:14px;border-radius:99px;
  background:#232327;overflow:visible}
.band-fill{position:absolute;top:0;height:100%;border-radius:99px;width:0;
  background:var(--mint);transition:width .9s var(--ease)}
.band-dot{position:absolute;top:50%;width:22px;height:22px;border-radius:50%;
  background:#fff;border:5px solid #0b3d2a;transform:translate(-50%,-50%) scale(0);
  transition:transform .5s .4s var(--ease);z-index:2}
.in .band-dot{transform:translate(-50%,-50%) scale(1)}
.band-labels{display:flex;justify-content:space-between;color:var(--muted);
  font-size:.83rem;margin-top:11px}
.band-labels b{color:var(--ink)}
.disc{margin-top:20px;display:flex;align-items:center;gap:14px}
.disc .bar{flex:1;height:9px;border-radius:99px;background:#232327;
  overflow:hidden}
.disc .bar i{display:block;height:100%;width:0;border-radius:99px;
  background:var(--amber);transition:width .9s .15s var(--ease)}
.disc span{color:var(--muted);font-size:.86rem;white-space:nowrap}
/* skill bars */
.skill{display:grid;grid-template-columns:128px 1fr 76px;align-items:center;
  gap:14px;padding:9px 0}
.skill b{font-size:.95rem;font-weight:650;white-space:nowrap;overflow:hidden;
  text-overflow:ellipsis}
.skill .track2{height:11px;border-radius:99px;background:#232327;
  overflow:hidden}
.skill .fill{height:100%;width:0;border-radius:99px;
  background:var(--mint);transition:width .9s var(--ease)}
.skill:nth-child(odd) .fill{background:#38bdf8}
.skill .pct{color:var(--muted);font-size:.86rem;text-align:right;
  font-variant-numeric:tabular-nums}

/* employers */
.emp{display:flex;align-items:center;gap:14px;padding:12px 10px;border-radius:16px;
  transition:all .3s var(--ease)}
.emp:hover{background:#1a1a1e}
.avatar{width:42px;height:42px;flex:none;border-radius:14px;display:grid;
  place-items:center;font-weight:800;font-size:.95rem;color:#08131f}
.emp .who{flex:1;min-width:0}
.emp .who b{display:block;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.emp .who .ebar{height:6px;border-radius:99px;background:#232327;
  margin-top:6px;overflow:hidden}
.emp .who .ebar i{display:block;height:100%;width:0;border-radius:99px;
  background:var(--mint);transition:width .9s var(--ease)}
.emp .cnt{font-weight:800;font-size:1.1rem}
.emp .cnt small{display:block;color:var(--faint);font-size:.68rem;font-weight:600;
  letter-spacing:.08em;text-transform:uppercase;text-align:right}
/* insights */
.insight{padding:17px 18px;border-radius:19px;background:#101012;
  border:1px solid var(--line);margin-top:13px;transition:all .35s var(--ease)}
.insight:first-of-type{margin-top:2px}
.insight:hover{border-color:var(--line2)}
.insight p{color:#dbe2ef;font-size:.97rem}
.conf{display:inline-flex;align-items:center;gap:6px;margin-top:11px;
  padding:4px 11px;border-radius:999px;font-size:.74rem;font-weight:750;
  letter-spacing:.05em;text-transform:uppercase}
.conf.High{color:#a7f3d0;background:rgba(61,220,151,.13);
  border:1px solid rgba(61,220,151,.4)}
.conf.Medium{color:#bae6fd;background:rgba(56,189,248,.12);
  border:1px solid rgba(56,189,248,.4)}
.conf.Low{color:#fde68a;background:rgba(251,191,36,.11);
  border:1px solid rgba(251,191,36,.42)}
.conf .behind{opacity:.75;text-transform:none;letter-spacing:0;font-weight:600}
/* recommendations */
.reco .row{padding:15px 0;border-bottom:1px solid var(--line)}
.reco .row:last-child{border-bottom:0;padding-bottom:2px}
.reco .k{color:var(--faint);font-size:.74rem;font-weight:750;
  letter-spacing:.15em;text-transform:uppercase}
.reco .v{font-size:1.18rem;font-weight:750;letter-spacing:-.015em;margin-top:4px}
.tagcloud{display:flex;flex-wrap:wrap;gap:8px;margin-top:9px}
.tag{padding:7px 14px;border-radius:999px;font-size:.87rem;font-weight:650;
  border:1px solid rgba(61,220,151,.35);background:rgba(61,220,151,.08);
  color:#bbf7d0;transition:all .3s var(--ease);cursor:default}
.tag:hover{background:rgba(52,211,153,.16)}
/* sample postings */
.samples{grid-column:span 12}
.sample-list{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:4px}
.sample{display:flex;gap:14px;align-items:flex-start;padding:16px 17px;
  border-radius:19px;background:#101012;border:1px solid var(--line);
  transition:all .35s var(--ease)}
.sample:hover{border-color:var(--line2)}
.sample .rank{width:30px;height:30px;flex:none;border-radius:10px;display:grid;
  place-items:center;font-weight:800;font-size:.85rem;color:#04150e;
  background:var(--mint)}
.sample .body{flex:1;min-width:0}
.sample .t{font-weight:700;font-size:.99rem;line-height:1.35}
.sample .t a{color:var(--ink);text-decoration:none;
  border-bottom:1px dashed rgba(61,220,151,.55);transition:color .25s}
.sample .t a:hover{color:#6ee7b7}
.sample .meta{color:var(--muted);font-size:.87rem;margin-top:4px}
.sample .pay{margin-top:8px;display:inline-block;padding:3px 11px;
  border-radius:999px;font-size:.79rem;font-weight:700;color:#a7f3d0;
  background:rgba(61,220,151,.1);border:1px solid rgba(61,220,151,.35)}
.sample .pay.none{color:var(--faint);background:#1a1a1e;
  border-color:var(--line)}
.sample .pay.pred{color:#fde68a;background:rgba(251,191,36,.09);
  border-color:rgba(251,191,36,.4)}
@media(max-width:900px){.sample-list{grid-template-columns:1fr}}
/* run notes + markdown */
.notes-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));
  gap:14px;margin-top:6px}
.note-box{padding:16px;border-radius:18px;background:#101012;
  border:1px solid var(--line)}
.note-box .k{color:var(--faint);font-size:.72rem;font-weight:750;
  letter-spacing:.14em;text-transform:uppercase;margin-bottom:6px}
.note-box p,.note-box li{color:#c7cede;font-size:.9rem}
.note-box ul{list-style:none}
.note-box li{padding:2px 0}
details.md{margin-top:20px;border:1px solid var(--line);border-radius:18px;
  background:#101012;overflow:hidden}
details.md summary{cursor:pointer;padding:15px 18px;font-weight:700;
  list-style:none;display:flex;justify-content:space-between;align-items:center}
details.md summary::-webkit-details-marker{display:none}
details.md summary .chev{transition:transform .35s var(--ease);color:var(--muted)}
details.md[open] summary .chev{transform:rotate(180deg)}
details.md pre{white-space:pre-wrap;padding:4px 18px 18px;color:#c7cede;
  font:0.88rem/1.65 ui-monospace,SFMono-Regular,Menlo,monospace}
.actions{display:flex;gap:11px;flex-wrap:wrap;margin-top:18px}
.error{grid-column:span 12;border-color:#5b2a33}
footer{text-align:center;color:var(--faint);font-size:.86rem;margin-top:46px;
  animation:rise .8s .2s var(--ease) both}
footer b{color:var(--muted)}
@media(max-width:900px){
  .form-card,.how-card,.demand,.salary,.skills,.employers,.insights,.reco{
    grid-column:span 12}
  .two{grid-template-columns:1fr}
  .skill{grid-template-columns:104px 1fr 64px}
  .hero{padding-top:44px}
  .brand small{display:none}
}
@media(prefers-reduced-motion:reduce){
  *,*::before,*::after{animation-duration:.01ms!important;
    animation-iteration-count:1!important;transition-duration:.01ms!important}
}
</style></head><body>
<div class="wrap">

<nav>
  <div class="brand"><span class="orb"></span>
    <span>Talent Market Scout<small>AI hiring agent</small></span></div>
  <span class="badge" id="mode-badge"><span class="dot"></span>
    <span id="mode-text">Checking data source…</span></span>
</nav>

<header class="hero">
  <span class="kicker">LangGraph agent · Real postings · Honest numbers</span>
  <h1>Know the hiring market <span class="grad">before you hire.</span></h1>
  <p>Give the agent a role and a city. If your request is vague it pauses
     and asks — then it scouts real job postings and writes an
     evidence-backed market brief.</p>
</header>

<main class="bento" id="top-grid">

  <section class="card form-card reveal">
    <div class="eyebrow"><span class="ic">◎</span> New scout run</div>
    <h2>Who are you hiring?</h2>
    <p class="sub">Try a clear request — or a vague one like “Engineer,
       Texas” and watch the agent ask questions first.</p>
    <form id="run-form">
      <div class="two">
        <div class="field"><label for="role">Role</label>
          <input type="text" id="role" name="role" required
                 placeholder="e.g. Frontend Developer" autocomplete="off"></div>
        <div class="field"><label for="location">Location</label>
          <input type="text" id="location" name="location" required
                 placeholder="e.g. Gurugram" autocomplete="off"></div>
      </div>
      <div class="field"><label>Seniority <span style="color:var(--faint);
        font-weight:500">(optional)</span></label>
        <div class="chips" id="seniority-chips">
          <span class="chip on" data-v="">Any level</span>
          <span class="chip" data-v="junior">Junior</span>
          <span class="chip" data-v="mid">Mid</span>
          <span class="chip" data-v="senior">Senior</span>
        </div></div>
      <div class="two">
        <div class="field"><label>Work mode <span style="color:var(--faint);
          font-weight:500">(optional)</span></label>
          <div class="chips" id="workmode-chips">
            <span class="chip on" data-v="">Any</span>
            <span class="chip" data-v="remote">Remote</span>
            <span class="chip" data-v="hybrid">Hybrid</span>
            <span class="chip" data-v="on-site">On-site</span>
          </div></div>
        <div class="field"><label for="currency">Currency <span
          style="color:var(--faint);font-weight:500">(optional)</span></label>
          <select id="currency" style="width:100%;padding:13px 15px;
            border-radius:16px;border:1px solid var(--line2);
            background:#0e0e10;color:var(--ink);font-size:1rem">
            <option value="">Auto (by location)</option>
            <option value="INR">INR ₹</option><option value="USD">USD $</option>
            <option value="GBP">GBP £</option><option value="EUR">EUR €</option>
          </select></div>
      </div>
      <div class="mode-row" id="mode-row">
        <div><b id="mode-title">Live postings</b>
          <p id="mode-desc">Searches real jobs on Adzuna. Uses one API call.</p></div>
        <label class="switch" title="Offline demo data">
          <input type="checkbox" id="mock-toggle"><span class="track"></span>
        </label>
      </div>
      <button class="btn" type="submit" id="run-btn">
        <span id="run-btn-text">Scout the market</span>
        <span class="arr">→</span></button>
    </form>
  </section>

  <section class="card how-card reveal">
    <div class="eyebrow"><span class="ic">✦</span> How the agent works</div>
    <div class="steps">
      <div class="step"><span class="n">1</span><div>
        <b>Understands the request</b>
        <p>Checks clarity. Vague? It pauses and asks you 1–3 questions.</p></div></div>
      <div class="step"><span class="n">2</span><div>
        <b>Scouts real postings</b>
        <p>Searches the Adzuna jobs API, removes duplicates, widens the
           search if results are thin.</p></div></div>
      <div class="step"><span class="n">3</span><div>
        <b>Crunching, not guessing</b>
        <p>Demand, pay and skills are computed in plain Python from the
           postings — never invented by the model.</p></div></div>
      <div class="step"><span class="n">4</span><div>
        <b>Writes the brief</b>
        <p>Insights with confidence tags, a salary band and a hiring
           outlook you can act on.</p></div></div>
    </div>
  </section>

  <section class="card" id="status" aria-live="polite">
    <div class="eyebrow"><span class="ic">◌</span> Agent at work</div>
    <h2 class="pulsing" id="status-title">Scouting the market…</h2>
    <p class="sub" id="status-sub">Planning the search, fetching postings,
       analysing demand, pay and skills.</p>
    <div class="loadbar"><i></i></div>
  </section>

  <section class="card" id="clarify" aria-live="polite"></section>
</main>

<main class="bento" id="results" style="margin-top:18px"></main>

<footer>Built with <b>LangGraph + LangChain</b> · Postings via
  <b>Adzuna</b> · Every number computed from real postings, with
  confidence shown honestly.</footer>
</div>

<script>
const $ = s => document.querySelector(s);
const esc = s => String(s ?? '').replace(/[&<>"']/g,
  c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
let threadId = null, wasMock = false, seniority = '', workMode = '', lastMarkdown = '', lastJson = '';
let adzunaReady = null;

/* reveal-on-scroll */
const io = new IntersectionObserver(es => es.forEach(e => {
  if (e.isIntersecting) { e.target.classList.add('in'); io.unobserve(e.target); }
}), {threshold: .12});
function watchReveals(root=document){
  root.querySelectorAll('.reveal:not(.in)').forEach(el => io.observe(el));
}
watchReveals();

/* seniority chips */
$('#seniority-chips').addEventListener('click', e => {
  const chip = e.target.closest('.chip'); if (!chip) return;
  document.querySelectorAll('#seniority-chips .chip')
    .forEach(c => c.classList.toggle('on', c === chip));
  seniority = chip.dataset.v;
});

$('#workmode-chips').addEventListener('click', e => {
  const chip = e.target.closest('.chip'); if (!chip) return;
  document.querySelectorAll('#workmode-chips .chip')
    .forEach(c => c.classList.toggle('on', c === chip));
  workMode = chip.dataset.v;
});

/* demo / live mode */
function paintMode(){
  const demo = $('#mock-toggle').checked || adzunaReady === false;
  const badge = $('#mode-badge');
  badge.className = 'badge ' + (demo ? 'demo' : 'live');
  $('#mode-text').textContent = adzunaReady === false && !$('#mock-toggle').checked
    ? 'Demo data — no live key on server'
    : demo ? 'Demo data — sample postings' : 'Live — real Adzuna postings';
  $('#mode-row').classList.toggle('demo-on', $('#mock-toggle').checked);
  $('#mode-title').textContent = $('#mock-toggle').checked
    ? 'Offline demo data' : 'Live postings';
  $('#mode-desc').textContent = $('#mock-toggle').checked
    ? 'Sample fixture postings. No API call is used — safe for practice.'
    : adzunaReady === false
      ? 'No Adzuna key on this server, so runs use labelled demo data.'
      : 'Searches real jobs on Adzuna. Uses one API call.';
}
$('#mock-toggle').addEventListener('change', paintMode);
fetch('/api/health').then(r => r.json())
  .then(h => { adzunaReady = !!h.adzuna_configured; paintMode(); })
  .catch(() => { adzunaReady = false; paintMode(); });
paintMode();

async function post(url, data){
  // A cold serverless start can take a while: tell the user it is waking
  // up instead of leaving a silent spinner, and give up cleanly at 90s.
  const ctrl = new AbortController();
  const timers = [
    setTimeout(() => { $('#status-sub').textContent =
      'Server is waking up (cold start) — still working, hang on…'; }, 7000),
    setTimeout(() => { $('#status-sub').textContent =
      'Taking longer than usual — the agent is still on it…'; }, 25000),
    setTimeout(() => ctrl.abort(), 90000)];
  try {
    const r = await fetch(url, {method:'POST', signal: ctrl.signal,
      headers:{'Content-Type':'application/json'},
      body: JSON.stringify(data)});
    const body = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(body.detail || ('Server returned ' + r.status));
    return body;
  } catch (err) {
    if (err.name === 'AbortError')
      throw new Error('The server took too long to respond. ' +
                      'Please press Scout again — it should be warm now.');
    throw err;
  } finally { timers.forEach(clearTimeout); }
}
function setBusy(busy, label){
  const btn = $('#run-btn'); btn.disabled = busy;
  $('#run-btn-text').textContent = busy ? (label || 'Scouting…')
                                        : 'Scout the market';
  // The busy state replaces the arrow with a spinner, so look for
  // either one — querying only '.arr' returns null once spinning and
  // crashed setBusy(false), leaving the spinner stuck and the paused
  // clarifying questions never rendered.
  const icon = btn.querySelector('.arr, .spin');
  if (icon) icon.outerHTML = busy
    ? '<span class="spin"></span>' : '<span class="arr">→</span>';
}
function showStatus(title, sub){
  $('#status-title').textContent = title;
  if (sub) $('#status-sub').textContent = sub;
  $('#status').classList.add('show');
  $('#status').scrollIntoView({behavior:'smooth', block:'center'});
}
function hideStatus(){ $('#status').classList.remove('show'); }

function showError(msg){
  hideStatus(); setBusy(false);
  const box = $('#results');
  box.innerHTML = `<section class="card error reveal in">
    <div class="eyebrow"><span class="ic">!</span> Something went wrong</div>
    <h2>That run didn't finish</h2><p class="sub">${esc(msg)}
    Please try again — demo mode always works offline.</p></section>`;
  box.classList.add('show');
}

function showClarify(data){
  hideStatus(); setBusy(false);
  threadId = data.thread_id; wasMock = !!data.mock;
  const box = $('#clarify');
  box.innerHTML = `
    <div class="eyebrow"><span class="ic">?</span> Agent paused — your turn</div>
    <h2>A little more detail, please</h2>
    <p class="sub">Your request was a bit vague, so the agent stopped
      before searching. Answer these and it picks up exactly where it
      left off.</p>
    ${data.questions.map((q,i) => `
      <div class="q"><label><span class="qn">${i+1}</span>${esc(q)}</label>
      <input type="text" id="a${i}" autocomplete="off"
             placeholder="Type your answer…"></div>`).join('')}
    <button class="btn" id="resume-btn">Answer &amp; continue
      <span class="arr">→</span></button>`;
  box.classList.add('show');
  box.scrollIntoView({behavior:'smooth', block:'center'});
  const first = box.querySelector('input'); if (first) first.focus();
  box.querySelectorAll('input').forEach(inp =>
    inp.addEventListener('keydown', e => {
      if (e.key === 'Enter') { e.preventDefault(); $('#resume-btn').click(); }
    }));
  $('#resume-btn').onclick = async () => {
    $('#resume-btn').disabled = true;
    const answers = data.questions.map((_,i) =>
      document.getElementById('a'+i).value.trim());
    box.classList.remove('show');
    showStatus('Thanks — resuming the scout…',
      'Searching postings with your answers and building the brief.');
    try {
      const res = await post('/api/resume',
        {thread_id: threadId, answers});
      handle(res);
    } catch (err) { showError(err.message); }
  };
}

const fmtNum = n => n == null ? '—'
  : Math.round(n).toLocaleString('en-US');
/* Money uses the grouping its currency uses: INR gets Indian
   grouping (10,20,000), USD/GBP/EUR get Western (1,020,000). */
const fmtMoney = (n, code) => n == null ? '—'
  : Math.round(n).toLocaleString(code === 'INR' ? 'en-IN' : 'en-US');
const CUR_ICON = {INR:'₹', USD:'$', GBP:'£', EUR:'€',
                  AUD:'$', CAD:'$', SGD:'$', AED:'د.إ'};
function currencyCodeOf(brief){
  const m = (brief.recommendations?.salary_band || '')
    .match(/\b(INR|USD|GBP|EUR|AUD|CAD|SGD|AED)\b/);
  return m ? m[1] : '';
}
const AVATAR_BG = ['#34d399','#fbbf24','#a78bfa','#38bdf8','#fb7185'];
const initials = name => name.split(/\s+/).filter(Boolean)
  .slice(0,2).map(w => w[0].toUpperCase()).join('') || '?';
const fmtDate = iso => {
  if (!iso) return 'date unknown';
  const d = new Date(iso);
  return isNaN(d) ? String(iso).slice(0,10)
    : d.toLocaleDateString('en-IN',
        {day:'numeric', month:'short', year:'numeric'});
};
function payPill(p, code){
  if (!p.salary_min && !p.salary_max)
    return '<span class="pay none">Salary not disclosed</span>';
  const cur = code ? code + ' ' : '';
  const lo = fmtMoney(p.salary_min || p.salary_max, code);
  const hi = fmtMoney(p.salary_max || p.salary_min, code);
  const range = lo === hi ? `${cur}${lo}` : `${cur}${lo}–${cur}${hi}`;
  return p.salary_predicted
    ? `<span class="pay pred">${range} / yr · predicted, not disclosed</span>`
    : `<span class="pay">${range} / year</span>`;
}

function countUp(el, target){
  const t0 = performance.now(), dur = 1100;
  const tick = t => {
    const p = Math.min(1, (t - t0) / dur);
    el.textContent = fmtNum(target * (1 - Math.pow(1 - p, 3)));
    if (p < 1) requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

function showBrief(data){
  hideStatus(); setBusy(false);
  const b = data.brief, s = b.stats || {}, code = currencyCodeOf(b);
  const cur = code ? code + ' ' : '';
  const demo = wasMock || !!data.mock;
  lastMarkdown = data.markdown || '';
  lastJson = JSON.stringify(data.brief, null, 2);
  const outlookCls = b.hiring_outlook === 'Favourable' ? 'good'
    : b.hiring_outlook === 'Hard to fill' ? 'hot' : 'warn';
  const skills = (s.top_skills || []).slice(0, 8);
  const maxSkill = Math.max(...skills.map(k => k.share_percent), 1);
  const employers = (s.top_employers || []).slice(0, 5);
  const maxEmp = Math.max(...employers.map(e => e[1]), 1);
  const hasSalary = s.salary_median != null;
  const bandLo = s.salary_p25, bandHi = s.salary_p75;
  const medianPos = hasSalary && bandHi > bandLo
    ? Math.min(96, Math.max(4,
        (s.salary_median - bandLo) / (bandHi - bandLo) * 100)) : 50;
  const notes = b.run_notes || {};

  $('#results').innerHTML = `
  <section class="card res-head reveal">
    <div class="eyebrow"><span class="ic">✦</span> Market brief</div>
    <h2>${esc(b.role)} — ${esc(b.location)}</h2>
    <p class="summary">${esc(b.summary)}</p>
    <div class="pills">
      <span class="pill ${outlookCls}">Hiring outlook: ${esc(b.hiring_outlook)}</span>
      <span class="pill ${demo ? 'demo' : 'live'}">${demo
        ? '◐ Demo data — sample postings, not live'
        : '● Live data — real Adzuna postings'}</span>
      <span class="pill">${fmtNum(s.total_postings)} postings analysed</span>
    </div>
    <p class="sub" style="margin-top:14px">${esc(b.outlook_reason)}</p>
  </section>

  <section class="card demand reveal">
    <div class="eyebrow"><span class="ic">↗</span> Demand</div>
    <div class="big" data-count="${s.total_postings || 0}">0</div>
    <p class="big-label">relevant open postings found</p>
    <div class="mini-row">
      <div class="mini"><b>${fmtNum(s.recent_postings_7d)}</b>
        <span>posted in last 7 days</span></div>
      <div class="mini"><b>${employers.length ? fmtNum(employers.length) + '+' : '—'}</b>
        <span>employers hiring</span></div>
    </div>
  </section>

  <section class="card salary reveal">
    <div class="eyebrow"><span class="ic">${CUR_ICON[code] || '¤'}</span> Pay — advertised salaries only</div>
    ${hasSalary ? `
    <div class="big">${cur}${fmtMoney(s.salary_median, code)}<span
      style="font-size:.42em;color:var(--muted)"> / year median</span></div>
    <div class="band">
      <div class="band-track">
        <div class="band-fill" data-w="100"></div>
        <div class="band-dot" style="left:${medianPos}%"
             title="Median"></div>
      </div>
      <div class="band-labels">
        <span>25th percentile<br><b>${cur}${fmtMoney(bandLo, code)}</b></span>
        <span style="text-align:center">middle 50% of disclosed pay</span>
        <span style="text-align:right">75th percentile<br>
          <b>${cur}${fmtMoney(bandHi, code)}</b></span>
      </div>
    </div>` : `<h2>No disclosed salaries</h2>
      <p class="sub">None of these postings advertised pay, so the agent
      refuses to guess a number.</p>`}
    <div class="disc">
      <div class="bar"><i data-w="${Math.min(100, s.salary_disclosure_percent || 0)}"></i></div>
      <span><b style="color:var(--ink)">${s.salary_disclosure_percent ?? 0}%</b>
        disclose pay (${fmtNum(s.salary_disclosed)} of
        ${fmtNum(s.total_postings)})</span>
    </div>
    <p class="sub" style="margin-top:12px">Predicted salaries are excluded —
      only pay employers actually advertised counts.</p>
  </section>

  <section class="card skills reveal">
    <div class="eyebrow"><span class="ic">⚡</span> Most-wanted skills</div>
    ${skills.length ? skills.map(k => `
      <div class="skill"><b title="${esc(k.skill)}">${esc(k.skill)}</b>
        <div class="track2"><div class="fill"
          data-w="${(k.share_percent / maxSkill * 100).toFixed(1)}"></div></div>
        <span class="pct">${k.share_percent}% · ${k.postings}</span></div>`).join('')
      : '<p class="sub">No skills could be extracted from these postings.</p>'}
    <p class="sub" style="margin-top:12px">Share of postings asking for each
      skill, counted once per posting.</p>
  </section>

  <section class="card employers reveal">
    <div class="eyebrow"><span class="ic">⬢</span> Top hiring employers</div>
    ${employers.length ? employers.map((e,i) => `
      <div class="emp">
        <span class="avatar" style="background:${AVATAR_BG[i % AVATAR_BG.length]}">
          ${esc(initials(e[0]))}</span>
        <div class="who"><b title="${esc(e[0])}">${esc(e[0])}</b>
          <div class="ebar"><i data-w="${(e[1] / maxEmp * 100).toFixed(1)}"></i></div></div>
        <span class="cnt">${e[1]}<small>postings</small></span>
      </div>`).join('')
      : '<p class="sub">No employer names in these postings.</p>'}
  </section>

  <section class="card insights reveal">
    <div class="eyebrow"><span class="ic">◉</span> Insights — with confidence</div>
    ${(b.insights || []).map(ins => `
      <div class="insight"><p>${esc(ins.text)}</p>
        <span class="conf ${esc(ins.confidence)}">${esc(ins.confidence)}
          confidence <span class="behind">· based on
          ${fmtNum(ins.postings_behind_it)} postings</span></span></div>`).join('')}
  </section>

  <section class="card reco reveal">
    <div class="eyebrow"><span class="ic">➤</span> Recommendations</div>
    <div class="row"><div class="k">Suggested job title</div>
      <div class="v">${esc(b.recommendations?.suggested_title)}</div></div>
    <div class="row"><div class="k">Salary band to advertise</div>
      <div class="v">${esc(b.recommendations?.salary_band)}</div></div>
    <div class="row"><div class="k">Lead with these skills</div>
      <div class="tagcloud">${(b.recommendations?.top_skills || [])
        .map(t => `<span class="tag">${esc(t)}</span>`).join('')}</div></div>
  </section>

  <section class="card samples reveal">
    <div class="eyebrow"><span class="ic">☰</span> Sample postings analysed</div>
    <p class="sub" style="margin:-4px 0 14px">Showing
      ${(data.sample_postings || b.sample_postings || []).length} of
      ${fmtNum(s.total_postings)} postings the numbers above came from,
      most recent first.${demo ? ' These are demo fixtures.' :
      ' Click a title to open the real posting.'}</p>
    ${(data.sample_postings || b.sample_postings || []).length ? `
    <div class="sample-list">
      ${(data.sample_postings || b.sample_postings).map((p,i) => `
      <div class="sample"><span class="rank">${i+1}</span>
        <div class="body">
          <div class="t">${p.url && /^https?:\/\//.test(p.url)
            ? `<a href="${esc(p.url)}" target="_blank"
                 rel="noopener noreferrer">${esc(p.title)} ↗</a>`
            : esc(p.title)}</div>
          <div class="meta">${esc(p.company)}${p.location
            ? ' · ' + esc(p.location) : ''} · ${fmtDate(p.created)}</div>
          ${payPill(p, code)}
        </div></div>`).join('')}
    </div>` : '<p class="sub">No postings were found for this run.</p>'}
  </section>

  <section class="card notes reveal">
    <div class="eyebrow"><span class="ic">☰</span> Run notes — full transparency</div>
    <div class="notes-grid">
      <div class="note-box"><div class="k">Postings analysed</div>
        <p>${fmtNum(notes.postings_analysed ?? s.total_postings)}</p></div>
      <div class="note-box"><div class="k">Questions the agent asked</div>
        ${notes.questions_asked?.length
          ? `<ul>${notes.questions_asked.map((q,i) =>
              `<li>${esc(q)}<br><b style="color:var(--ink)">→
               ${esc(notes.answers_given?.[i] || '—')}</b></li>`).join('')}</ul>`
          : '<p>None — the request was clear enough.</p>'}</div>
      <div class="note-box"><div class="k">Assumptions made</div>
        ${notes.assumptions?.length
          ? `<ul>${notes.assumptions.map(a =>
              `<li>${esc(a)}</li>`).join('')}</ul>`
          : '<p>None.</p>'}</div>
      <div class="note-box"><div class="k">Data source</div>
        <p>${demo ? 'Offline demo fixtures (labelled sample data).'
                  : 'Live Adzuna job postings.'}</p></div>
    </div>
    <details class="md">
      <summary>Full brief as Markdown <span class="chev">▾</span></summary>
      <pre id="md-pre"></pre>
    </details>
    <details class="md">
      <summary>Full brief as JSON <span class="chev">▾</span></summary>
      <pre id="json-pre"></pre>
    </details>
    <div class="actions">
      <button class="btn ghost" id="copy-md">Copy Markdown brief</button>
      <button class="btn ghost" id="download-md">Download .md</button>
      <button class="btn ghost" id="copy-json">Copy JSON brief</button>
      <button class="btn ghost" id="download-json">Download .json</button>
      <button class="btn ghost" id="again">Scout another market ↑</button>
    </div>
  </section>`;

  const box = $('#results');
  box.classList.add('show');
  $('#md-pre').textContent = lastMarkdown;
  $('#json-pre').textContent = lastJson;
  watchReveals(box);
  /* animate bars + counters once visible */
  requestAnimationFrame(() => setTimeout(() => {
    box.querySelectorAll('[data-w]').forEach(el =>
      el.style.width = el.dataset.w + '%');
    box.querySelectorAll('[data-count]').forEach(el =>
      countUp(el, Number(el.dataset.count) || 0));
  }, 120));
  box.scrollIntoView({behavior:'smooth', block:'start'});

  $('#copy-md').onclick = async e => {
    try { await navigator.clipboard.writeText(lastMarkdown);
      e.target.textContent = 'Copied ✓';
    } catch { e.target.textContent = 'Copy failed — open Markdown above'; }
    setTimeout(() => e.target.textContent = 'Copy Markdown brief', 2200);
  };
  $('#download-md').onclick = () => {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([lastMarkdown],
      {type:'text/markdown'}));
    a.download = 'talent-market-brief.md'; a.click();
    URL.revokeObjectURL(a.href);
  };
  $('#copy-json').onclick = async e => {
    try { await navigator.clipboard.writeText(lastJson);
      e.target.textContent = 'Copied ✓';
    } catch { e.target.textContent = 'Copy failed — open JSON above'; }
    setTimeout(() => e.target.textContent = 'Copy JSON brief', 2200);
  };
  $('#download-json').onclick = () => {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([lastJson],
      {type:'application/json'}));
    a.download = 'talent-market-brief.json'; a.click();
    URL.revokeObjectURL(a.href);
  };
  $('#again').onclick = () =>
    window.scrollTo({top:0, behavior:'smooth'});
}

function showUnclear(data){
  hideStatus(); setBusy(false);
  const box = $('#results');
  box.innerHTML = `<section class="card error reveal in">
    <div class="eyebrow"><span class="ic">?</span> Still unclear</div>
    <h2>Couldn't understand the role</h2><p class="sub">${esc(data.message || '')}
    Try again with a clear role, like Frontend Developer, and a city.</p></section>`;
  box.classList.add('show');
  box.scrollIntoView({behavior:'smooth', block:'center'});
}

function handle(data){
  if (data.status === 'paused') showClarify(data);
  else if (data.status === 'unclear') showUnclear(data);
  else showBrief(data);
}

$('#run-form').onsubmit = async e => {
  e.preventDefault();
  wasMock = $('#mock-toggle').checked || adzunaReady === false;
  $('#clarify').classList.remove('show');
  $('#results').classList.remove('show');
  setBusy(true);
  showStatus(wasMock ? 'Scouting demo postings…'
                     : 'Scouting live postings…',
    'Planning the search, fetching postings, analysing demand, pay and skills.');
  try {
    const res = await post('/api/run', {
      role: $('#role').value.trim(),
      location: $('#location').value.trim(),
      seniority: seniority || null,
      work_mode: workMode || null,
      currency: $('#currency').value || null,
      mock: $('#mock-toggle').checked});
    handle(res);
  } catch (err) { showError(err.message); }
};
</script></body></html>
"""


@app.get("/", response_class=HTMLResponse)
@app.get("/api/index.py", response_class=HTMLResponse,
         include_in_schema=False)
def index():
    return PAGE
