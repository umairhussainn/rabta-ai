# Rabta AI

*Rabta (رابطہ) is Urdu for "contact" or "connection".*

**An autonomous LLM agent that researches Pakistani companies and drafts personalized cold outreach — end to end, with no human input until you review the drafts.**

Give it a business type and a city, and Rabta AI searches for real companies, visits their websites, finds contact emails (clearly marked verified or not), and writes a personalized outreach email for each one — all reasoning through a tool-using agent loop, not a fixed pipeline.

```
Find 5 EdTech startups in Lahore, get their contact emails,
and draft a cold email offering AI integration services.
```

---

![Results: one card per company with email status and draft](docs/screenshots/results.png)

*Screenshots use invented sample companies.*

<details>
<summary>Live progress view</summary>

![Live progress: each tool call and its result](docs/screenshots/progress.png)

</details>

**Rabta AI never sends email.** It prepares drafts for a person to check and send. Contact people responsibly, and follow the privacy and anti-spam rules that apply to you.

## Why this exists

Most agent demos are toy examples — Wikipedia lookups, calculator tools. Rabta AI solves an actual workflow: manual B2B prospect research, which is slow, repetitive, and exactly the kind of multi-step task that benefits from an agent that can search, read, verify, and write — recovering from failures at each step instead of stopping cold.

## What it does

1. **Searches** for companies matching the request, with search queries automatically weighted toward Pakistani domains, directories, and business listings — or, for job/internship requests, searches job boards directly (Rozee.pk, LinkedIn Jobs, Indeed Pakistan, Mustakbil) and returns listings sorted by how recently they were posted.
2. **Reads** each company's website to understand what they actually do.
3. **Finds** a contact email — via Hunter.io when available, marked verified only if Hunter confirmed it, falling back to common business email pattern matching (including hr@/careers@ for job outreach) otherwise.
4. **Drafts** a personalized email — a business pitch, partnership inquiry, or job/internship request — that references something specific about the company.
5. **Critiques its own draft** before finalizing: checks for a specific company reference, a single clear call-to-action, non-generic phrasing, and no claims the research doesn't support, revising up to twice if it fails. Word count is checked deterministically rather than by the LLM.
6. **Compiles** everything into a clean, structured result per company.

## Architecture

```
User request (natural language)
        │
        ▼
  LangGraph agent (native tool-calling loop)
        │
        ├── search_pakistani_companies   — Pakistan-weighted company search (SerpAPI)
        ├── search_job_postings          — recent job/internship listings (SerpAPI, job boards)
        ├── verify_company_location      — checks a company is really in the requested city (SerpAPI)
        ├── scrape_company_website        — company research (BeautifulSoup)
        ├── find_company_email            — verified + pattern-guessed lookup (Hunter.io)
        ├── draft_cold_email              — personalized generation (Gemini)
        ├── critique_email                — self-critique quality gate (Gemini)
        └── organize_results              — structured output (Pydantic)
        │
        ▼
  Streamlit UI — live reasoning trace + structured results
```

Every tool is designed to fail soft: a dead website, a missing email, or an API timeout produces a clear message the agent can act on, not an unhandled exception. One bad company never derails the rest of a run — this is exercised directly in the test suite, not just claimed.

The Streamlit frontend is a three-tab dashboard: **Search** (run a query, watch the agent's live reasoning trace, see results), **History** (every past run, persisted in SQLite), and **Evaluation** (performance metrics computed from `evaluation/results.jsonl` once you've run the evaluation harness, shown in the app rather than only in this README).

## Tech stack

| Layer | Choice |
|---|---|
| Agent framework | LangChain / LangGraph (`create_agent`, native tool-calling) |
| LLM | Google Gemini (`gemini-flash-lite-latest` by default; set `GEMINI_MODEL` in `.env` to change) |
| Search | SerpAPI |
| Scraping | BeautifulSoup |
| Email discovery | Hunter.io + pattern-based fallback |
| Validation | Pydantic |
| Frontend | Streamlit |
| Testing | Custom fake tool-calling LLM + mocked HTTP for fully offline test runs |

## Setup

```bash
git clone https://github.com/umairhussainn/rabta-ai.git
cd rabta-ai
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env            # then add your API keys
```

Required keys (all have free tiers):
- **Gemini** — [aistudio.google.com](https://aistudio.google.com/apikey)
- **SerpAPI** — [serpapi.com](https://serpapi.com) (250 searches/month free)
- **Hunter.io** *(optional)* — [hunter.io](https://hunter.io) (25 lookups/month free; the email finder falls back to pattern guessing without it)

## Running it

```bash
streamlit run app/streamlit_app.py
```

## Testing

The full test suite runs offline — no API keys or network calls required. All external calls (search, scraping, email lookup, LLM generation) are mocked, including a scripted fake LLM that exercises the real agent graph's tool-calling loop end to end.

```bash
python tests/test_search_tool.py
python tests/test_location_check_tool.py
python tests/test_job_search_tool.py
python tests/test_scraper_tool.py
python tests/test_email_finder_tool.py
python tests/test_email_drafter_tool.py
python tests/test_email_critic_tool.py
python tests/test_results_organizer_tool.py
python tests/test_storage.py
python tests/test_cache.py
python tests/test_retry_utils.py
python tests/test_llm_utils.py
python tests/test_evaluation.py
python tests/test_agent.py
python tests/test_streamlit_app.py
```

## Reliability

Three things exist specifically because they were hit in real testing, not designed in the abstract:

- **Retry with backoff** on every external call (Gemini, SerpAPI, Hunter.io) — a rate-limit response is retried automatically with exponential backoff; any other failure (a bad model name, a missing key) fails immediately rather than wasting retries on something that will never succeed.
- **A short-TTL cache** on every network-calling function — if the agent looks up the same company or runs the same search twice within a run, it's served from cache instead of spending API quota twice. This matters concretely on the free tiers this project runs on (Gemini: 20 requests/day).
- **Prompt version tagging** — every evaluation result is tagged with a hash of the system prompt that produced it. When the prompt changes (and it has, twice, over this project's development), old results are automatically excluded from the metrics rather than silently averaged in with results from a different agent configuration. The Evaluation tab and `evaluation/summarize.py` both surface a clear count of how many stale-version results were excluded.
- **Transient-outage handling** — Gemini sometimes returns a 503 "high demand" overload or a dropped connection that is not a quota problem. The agent's own LLM client retries these with backoff, daily-quota errors are deliberately *not* retried (waiting seconds can't help), and if an outage outlasts the retries the app shows a clear message and keeps any completed work. The evaluation harness pauses on provider outages instead of logging them as agent failures, so the error-rate metric stays honest.
- **Partial-progress recovery** — if a run is interrupted mid-way (a rate limit, a recursion limit), any company that was fully drafted *and* passed self-critique before the interruption is still shown as a result and saved to History, clearly marked as coming from an interrupted run. Website/email are associated to the right company by matching the domain name against the company's name/description — not by "most recently seen," which would misattribute data when the agent batches several companies' tool calls together in one step (a real, observed pattern). When a domain shares no text with the company's name (e.g. "Liquid Technologies" on the domain "liqteq.com"), the field is reported as "Not found" rather than guessed.

## Evaluation

The harness measures task completion rate, latency, and tool efficiency against a fixed 16-query set spanning both search tools (company research and job postings), 6 cities, and a range of industries — not cherry-picked examples. The results are below.

```bash
python evaluation/run_eval.py       # runs remaining un-evaluated queries, resumable across days
python evaluation/summarize.py      # prints the metrics table below and a manual scoring template
```

The runner is designed around a real constraint: free-tier LLM/search quotas don't allow running all 16 queries in one sitting. It logs each result incrementally and skips already-completed queries on the next run, so evaluation can be spread across multiple sessions without losing progress or re-spending API quota.

Personalization quality is scored manually (`evaluation/manual_scores_template.csv`, generated by `summarize.py`) rather than auto-scored — judging whether a draft is genuinely personalized isn't something a cheap heuristic can do honestly, and auto-scoring it with another LLM call would spend the same limited quota this harness is designed to conserve.

<!-- RESULTS_TABLE_START -->
Measured on 30 December 2026, one run per query:

| Metric | Result |
|---|---|
| Queries completed | 15 of 16 (93.8%) |
| Companies delivered for company queries | 21 of 24 requested |
| Average time per completed query | 87 seconds (range 38 to 156) |
| Average tool calls per completed query | 20.1 |
| Drafts rejected by the self-review | 16 of 50 working reviews (32%) |

- **The failure:** the query for healthcare startups in Islamabad hit the 60-step limit and returned no result.
- **Reviews that did not work:** 3 further review calls failed, and those drafts were let through unreviewed, as designed.
- **What this does not measure:** "completed" means the agent finished its workflow. It does not mean every company, address or draft was checked by a person. Personalization has not been scored yet.
<!-- RESULTS_TABLE_END -->

## Project structure

```
rabta-ai/
├── config.py                 # centralized environment/key loading
├── storage.py                 # SQLite session persistence
├── retry_utils.py              # rate-limit detection + retry with backoff
├── cache.py                    # short-TTL cache for repeated API calls
├── llm_utils.py                 # shared Gemini response normalization
├── app/
│   ├── agent.py               # agent graph assembly
│   └── streamlit_app.py       # frontend
├── tools/
│   ├── search_tool.py
│   ├── job_search_tool.py
│   ├── location_check_tool.py
│   ├── scraper_tool.py
│   ├── email_finder_tool.py
│   ├── email_drafter_tool.py
│   ├── email_critic_tool.py
│   └── results_organizer_tool.py
├── evaluation/
│   ├── queries.py              # fixed 16-query evaluation set
│   ├── run_eval.py             # resumable evaluation runner
│   └── summarize.py            # computes metrics + manual scoring template
├── tests/                     # one dedicated test file per tool + agent + storage + evaluation + frontend
├── docs/screenshots/          # README images (sample data)
├── .streamlit/config.toml     # interface theme
├── requirements.txt
├── LICENSE
└── .env.example
```

## Roadmap

- [x] Company search, scraping, email discovery, drafting, and result compilation as independent, tested tools
- [x] Agent assembly with tool-calling, recursion limits, and graceful partial-failure handling
- [x] Streamlit frontend with live reasoning trace
- [x] Persistent session history (SQLite)
- [x] Evaluation harness across a fixed 16-query set (resumable, quota-aware)
- [x] Publish evaluation results
- [ ] Score personalization by hand
- [ ] Containerized deployment

## License

[MIT](LICENSE)
