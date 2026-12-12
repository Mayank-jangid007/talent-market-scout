# Talent Market Scout Agent — Write-up

## Architecture

The agent is an explicit LangGraph `StateGraph` with one typed state
(`ScoutState`) that every node reads and partially updates: the hiring
request, clarifying questions/answers, the search plan, deduped postings,
fetch attempts/errors, computed stats, the final brief, and a list of
assumptions. Nodes are small and single-purpose — `intake`,
`assess_clarity`, `clarify`, `plan`, `fetch`, `broaden`, `analyse`,
`brief` — and the two routing decisions live in conditional edges, not
buried in node code: *clarify or skip* after the clarity check, and
*broaden-and-refetch or analyse* after each fetch (max 2 retries). I kept
all statistics (demand, salary median/middle-50%, skill counts) in plain
Python and use the LLM only where language understanding helps: choosing
tool arguments, extracting skill names, and polishing brief wording. That
split is deliberate — every number in the brief traces back to real
postings, and the agent still runs end-to-end with rule-based fallbacks
if no LLM key is configured.

## Human-in-the-loop

When a request is ambiguous ("Engineer, Texas"), `assess_clarity` drafts
1–3 targeted questions and the conditional edge routes to `clarify`,
which calls `interrupt()`. The graph freezes there; the `MemorySaver`
checkpointer stores the state under the run's thread id. The CLI and the web UI show
the questions, collect answers, and resume with
`Command(resume=answers)` — execution continues from the exact pause
point, answers are folded back into the request (role refined, city set,
seniority stored), and both questions and answers land in the brief's run
notes. Clear requests skip the pause entirely. Answers are validated
and re-checked by `assess_clarity`: a garbage or still-vague answer
(e.g. role "g" answered with "g") pauses again with a "still unclear"
question instead of fetching. After 3 pauses the run ends with a clear
"could not understand — no search was run, no brief was made" state
rather than briefing on unrelated postings.

## Failure modes (honest)

- The clarity check is rule-based, so novel ambiguous phrasings can slip
  through without questions, and a clear-but-unusual role could be
  questioned unnecessarily.
- Adzuna coverage is uneven: niche roles and small cities return few
  postings, and Indian salary disclosure is sparse. Predicted salaries
  are excluded, so pay insights can rest on small samples — confidence
  tags (High ≥50 postings, Medium ≥20, else Low) surface this, but a
  directional brief is still directional.
- Skill extraction without an LLM is a fixed keyword dictionary; with an
  LLM it can still miss or over-extract. Counts are once-per-posting with
  variants merged, which limits the damage.
- The hiring outlook is a transparent rule (volume + employer spread),
  not a learned model; it ignores candidate supply, which Adzuna can't
  tell us.
- In-memory checkpointing means a paused run dies with the process
  (on serverless hosting it lives in one warm instance); the UI now
  detects an expired pause and asks for a restart instead of hanging.
- Fetching spends at most one API call per attempt (3 per run max),
  rotating title variants across retries to protect the free quota.

## What's next

A persistent
checkpointer (SQLite/Postgres) so pauses survive restarts; a second pause
to approve/edit the search plan before fetching; parallel batch analysis
with LangGraph's `Send` API; a long-term `Store` remembering user
preferences like currency; and a second jobs source to cross-check
Adzuna's coverage before quoting numbers to a client.
