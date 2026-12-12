# Sample runs

> **Live runs:** both runs below were generated on 12 Dec 2026 against
> the real Adzuna API (1 API call each; the agent stops fetching once it
> has enough postings, to respect the free-tier rate limit). No LLM key
> was configured, so skill extraction used the keyword fallback and all
> numbers were computed in Python. Briefs are snapshots of that day's
> postings, not live data.

- `clear-data-analyst-bangalore/` — clear request ("Data Analyst,
  Bangalore"), went straight through with no clarifying pause.
  47 postings analysed; median disclosed pay INR 1,450,000/yr based on
  only 3 salary-disclosing postings (Low confidence, flagged in brief).
- `ambiguous-engineer-texas/` — ambiguous request ("Engineer, Texas");
  the agent paused, asked 3 questions (kind of engineer? which city?
  seniority?), and resumed with the answers "Software / Austin / Mid".
  47 postings analysed; questions and answers are in the brief's run
  notes.

Each folder contains `brief.json` (structured output) and `brief.md`
(human-readable version of the same brief).
