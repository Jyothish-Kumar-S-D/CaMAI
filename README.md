# CaMAI - Career Management AI

An agentic, LLM-powered career assistant. A **LangGraph** agent interprets the user's profile
and career preferences, then coordinates multi-step tasks: resume analysis, job retrieval,
skill-gap identification, and personalised career recommendations. Everything is exposed
through a **FastAPI** REST API, with persistent user profiles in **SQL** and per-thread
conversation memory.

**Tech:** Python · LangGraph · LangChain · FastAPI · SQLAlchemy (SQLite by default) · LLM APIs
(Anthropic Claude, Google Gemini, Groq, Ollama)

## Architecture

```
                         FastAPI  (/chat, /users, /jobs, /skill-gap, ...)
                            │
             ┌──────────────┴───────────────┐
             ▼                              ▼
     LangGraph CareerAgent           Direct service endpoints
  START → load_profile → agent ⇄ tools      │
             ▲   (SQL profile)   │          │
             └───────────────────┘          │
                            │               │
        Tools: get_user_profile · update_user_profile · analyze_resume
               search_jobs · identify_skill_gaps · get_career_recommendations
                            │
     ┌──────────────────────┼─────────────────────────┐
     ▼                      ▼                         ▼
 SQL (users, profiles,   LLMRouter (structured     LangGraph checkpointer
 resume analyses, jobs)  outputs + tool calling,   (conversation history
                         provider fallback)        per thread_id, SQLite)
```

- **Agent workflow** (`src/camai/agent/graph.py`): `load_profile` re-reads the user's profile
  from SQL before every model step, so facts saved by a tool are used on the very next step.
  The `agent` node calls the tool-bound LLM; `tools_condition` routes to the `ToolNode` or ends.
  A step budget forces a final answer instead of looping forever.
- **Tool calling** (`agent/tools.py`): the user's id is injected from graph state
  (`InjectedState`), so the model can't read or write another user's data.
- **Structured outputs** (`schemas.py`): `ResumeAnalysis`, `SkillGapInsights`, and
  `CareerRecommendations` are Pydantic models the LLM must fill and that are validated.
- **Skill gaps** combine deterministic market data (skill demand counted across matching job
  postings minus the user's skills) with an LLM-written prioritisation and learning plan.
- **Memory:** long-term facts live in the SQL `career_profiles` table (skills, targets,
  preferences, free-form notes the agent saves with `update_user_profile`); short-term
  conversation context is checkpointed per `thread_id` and survives restarts.

### LLM providers and free fallbacks

`LLMRouter` (`src/camai/llm.py`) chains every provider that has credentials, in
`CAMAI_PROVIDERS` order, using LangChain `with_fallbacks`. If a call fails (no credit, rate
limit, outage), the next provider answers. You only need **one** key, and free ones work:

| Provider  | Default model          | Cost                | Credential |
|-----------|------------------------|---------------------|------------|
| Anthropic | `claude-opus-5-5`      | paid                | `ANTHROPIC_API_KEY` |
| Gemini    | `gemini-3.5-flash`     | free tier           | `GOOGLE_API_KEY` ([get one](https://aistudio.google.com/apikey)) |
| Groq      | `openai/gpt-oss-120b`  | free tier           | `GROQ_API_KEY` ([get one](https://console.groq.com/keys)) |
| Ollama    | `llama3.2`             | free, runs locally  | `CAMAI_OLLAMA_ENABLED=true` |

Failure handling, tuned for free tiers:

- **Fallback:** any provider error moves the call to the next provider. The server log
  records each fallback (`LLM provider gemini failed, trying the next one: ...`) and which
  provider served each call; `/chat` responses include `providers_used`.
- **Retry:** if a provider hits a short rate limit (e.g. per-minute quotas), a network error,
  a 5xx, or a random JSON-generation failure, the call is retried with backoff
  (`CAMAI_RATE_LIMIT_RETRIES`, default 4). Daily quotas that reset in hours fail fast with
  HTTP 429 and a `Retry-After` header instead of hanging.
- **Token budgets:** for Groq and Ollama, tool results from earlier turns are shortened
  before sending (Groq's free tier allows 8K tokens per minute). Claude's history is never
  rewritten, since that invalidates its thinking blocks.
- Free quotas are small: `gemini-3.5-flash` allows 20 requests/day, and one agent turn can
  use 3-6 calls. `CAMAI_GEMINI_MODEL=gemini-3.5-flash-lite` has a separate, larger quota.

When a fallback model takes over mid-conversation, earlier replies from another provider are
converted to plain text plus tool calls, because reasoning blocks (Claude thinking blocks,
Gemini thought signatures) are only valid for the provider that wrote them. For Claude, CaMAI
also turns on Anthropic's server-side refusal fallback (`CAMAI_ANTHROPIC_REFUSAL_FALLBACK`).

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync                      # creates .venv and installs everything
cp .env.example .env         # then add at least one key, e.g. a free GOOGLE_API_KEY
uv run camai                 # http://127.0.0.1:8000  (interactive docs at /docs)
```

The SQLite database and the conversation checkpoints are created under `data/`, and the job
table is seeded with sample postings from `src/camai/data/jobs.json`. Set
`CAMAI_DATABASE_URL` to use another SQL database.

## API

| Method | Path | Purpose |
|--------|------|---------|
| GET    | `/health` | Status and the active LLM provider chain |
| POST   | `/users` | Create a user (with an empty profile) |
| GET/PATCH | `/users/{id}/profile` | Read or update the persistent career profile |
| POST   | `/users/{id}/resume` | Upload a PDF/TXT/MD resume → structured analysis, merged into profile |
| POST   | `/users/{id}/resume/text` | Same, for pasted text |
| GET    | `/users/{id}/resume/analysis` | Latest resume analysis |
| GET    | `/jobs/search` | Search jobs (`q`, `skills`, `location`, `remote`, `seniority`, `user_id`) |
| POST   | `/users/{id}/skill-gap` | Skill-gap report for target roles |
| POST   | `/users/{id}/recommendations` | Personalised career plan |
| POST   | `/chat` | Talk to the agent; pass the returned `thread_id` to continue |
| GET    | `/users/{id}/chat/{thread_id}` | Conversation history |

Example session:

```bash
curl -X POST localhost:8000/users -H "Content-Type: application/json" \
     -d '{"name": "Asha Rao"}'
curl -X POST localhost:8000/users/1/resume -F "file=@resume.pdf"
curl -X POST localhost:8000/chat -H "Content-Type: application/json" \
     -d '{"user_id": 1, "message": "I want to move into LLM engineering, remote only. What should I apply for and what am I missing?"}'
```

The agent will save the preference to the profile, search jobs, run a skill-gap analysis, and
answer, reporting which tools it used. A later conversation (new `thread_id`) still knows
the user through the saved profile.

## Development

```bash
uv run pytest        # offline tests; a scripted fake LLM stands in for real providers
uv run ruff check src tests
```

## Project layout

```
src/camai/
  __init__.py        # `camai` CLI entry point (uvicorn)
  config.py          # settings (env / .env)
  llm.py             # multi-provider router with fallbacks
  db.py, models.py   # SQLAlchemy engine and ORM models
  schemas.py         # structured-output and API schemas
  services/          # profiles, resume, jobs, career (skill gaps, recommendations)
  agent/             # LangGraph graph, tools, prompts
  api/app.py         # FastAPI app factory
  data/jobs.json     # seed job postings
tests/
```
