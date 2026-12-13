# Talent Market Scout Agent

A human-in-the-loop AI agent (LangGraph + LangChain, Python) that turns a
hiring request — *"Data Analyst, Bangalore"* — into an evidence-backed
talent market brief: how many jobs are open, what they pay, which skills
employers want, and how hard the role will be to hire.

## How it works

```
intake -> assess_clarity --(ambiguous)--> clarify [PAUSE: interrupt()]
                        --(clear)-------> plan -> fetch -> check_enough
check_enough --(too few, retries left)--> broaden -> fetch (loop, max 2)
             --(enough / retries used)--> analyse -> brief
```

1. **Intake** — role, location, optional seniority / work mode / currency,
   stored in a typed graph state.
2. **Clarify (human-in-the-loop)** — if the request is ambiguous
   ("Engineer, Texas"), the graph pauses with `interrupt()`, asks 1–3
   targeted questions, and resumes from the same point with
   `Command(resume=answers)`. A `MemorySaver` checkpointer holds the
   paused state. Clear requests skip the pause via a conditional edge.
3. **Plan + fetch** — the Adzuna jobs API is exposed as a LangChain
   `@tool` bound to the model, so the model chooses the search arguments.
   Postings are deduped; if too few relevant postings come back, the
   search is broadened (older postings → shorter title → whole country)
   and retried at most twice. One API call per fetch attempt (max 3
   per run), so a niche role cannot burn the free-tier quota.
4. **Analyse** — demand/volume, compensation (median + middle-50% band +
   pay-disclosure share, disclosed salaries only) and skills (counted
   once per posting, spelling variants merged, e.g. Postgres →
   PostgreSQL). Postings are processed in batches of 100. All numbers are
   computed in plain Python so they trace back to real postings; the LLM
   only extracts skill names and polishes wording.
5. **Brief** — structured output via Pydantic models, written as JSON and
   Markdown: summary, insights with confidence tags (High ≥50 postings,
   Medium ≥20, else Low) and posting counts, recommendations, hiring
   outlook (Favourable / Competitive / Hard to fill) with a reason, and
   honest run notes (questions asked, assumptions made).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # add your keys
```

Keys (both optional to *run*, required for live quality):

- `ADZUNA_APP_ID` / `ADZUNA_APP_KEY` — free from
  https://developer.adzuna.com/
- `GEMINI_API_KEY` — primary LLM provider (free key from Google AI
  Studio, https://aistudio.google.com/apikey; `GOOGLE_API_KEY` also
  works). Used for tool-calling decisions, skill extraction and brief
  wording. Model defaults to `gemini-3.8-flash`, override with
  `GEMINI_MODEL`.
- `OPENAI_API_KEY` — alternative provider, used only if no Gemini key
  is set. With no LLM key at all, rule-based fallbacks keep the agent
  working.

## Run

```bash
# Live (Adzuna + LLM if keys are set)
python -m scout.cli --role "Data Analyst" --location Bangalore

# Ambiguous request: the agent will pause and ask questions
python -m scout.cli --role Engineer --location Texas

# Offline demo with fixture postings (no keys needed)
python -m scout.cli --role "Data Analyst" --location Bangalore --mock

# Save brief.json + brief.md
python -m scout.cli --role "Data Analyst" --location Bangalore --out samples/run1
```

## Web UI

```bash
uvicorn scout.web:app --reload   # http://127.0.0.1:8000
```

One page: submit a hiring request, answer the clarifying questions if
the agent pauses, read the brief. An "offline demo data" checkbox runs
the same flow on labelled fixtures without spending API calls.

## Deploy (Vercel)

The repo is Vercel-ready: `api/index.py` exposes the FastAPI app and
`vercel.json` rewrites all routes to it. Import the repo in Vercel and
set these environment variables in the project settings (never commit
them):

- `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` — required for live postings;
  without them the UI falls back to labelled offline demo data.
- `GEMINI_API_KEY` (optional) — enables LLM tool-calling / skill
  extraction / wording polish via Gemini (`GOOGLE_API_KEY` also works;
  `OPENAI_API_KEY` is the fallback provider). Rule-based fallbacks run
  with no LLM key.

Note: the checkpointer is in memory, so a paused run lives in one warm
serverless instance — fine for a demo, a persistent checkpointer would
be the production fix. Adzuna's free tier is rate-limited, so the agent
stops fetching as soon as it has enough postings.

## Tests

```bash
pip install pytest
python -m pytest tests/ -q
```

Offline tests cover: clear request straight through, ambiguous request
pause/resume, the broaden-and-retry loop stopping after 2 retries, API
failure still producing a brief, dedupe/skill-variant merging, and
batched analysis with salary statistics.

## Project layout

```
scout/
  state.py      typed graph state (one object every node reads/updates)
  schemas.py    Pydantic models: request, plan, posting, stats, brief
  graph.py      nodes, conditional edges, interrupt pause, retry loop
  tools.py      Adzuna API as a LangChain @tool + dedupe
  analysis.py   demand / compensation / skills, batched
  brief.py      structured brief assembly + Markdown rendering
  cli.py        terminal UI that handles the pause
  web.py        FastAPI web UI (form -> pause questions -> brief)
api/index.py    Vercel entry point; vercel.json routes traffic to it
  config.py     environment / API keys / LLM factory
  mock_data.py  labelled fixture postings for offline runs
samples/        two sample runs (clear + ambiguous)
tests/          offline pytest suite
```

## Known limitations

- Clarity check is rule-based (vague role / broad location lists), so an
  unusual-but-ambiguous request may slip through without questions.
- Skill extraction quality depends on the LLM; the keyword fallback only
  knows a fixed dictionary.
- Adzuna salary data is sparse for Indian postings and sometimes
  predicted; predicted salaries are excluded, which can leave small
  samples for pay insights (flagged via confidence tags).
- State is kept in memory (`MemorySaver`); a paused run does not survive
  a process restart (the web UI reports it as expired and asks you to
  restart). A persistent checkpointer would fix that.
- Serverless cold starts can make the first request slow; the UI says
  the server is waking up and times out cleanly instead of spinning.
