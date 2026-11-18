# arXiv Research RAG Pipeline

Source repository: [GitLab](https://gitlab.com/muhammadshehzaib/arxiv-research-rag), branch `main`.

The browser renders answers with pinned, self-hosted Markdown and math assets in `static/vendor/`. Raw answer HTML is disabled; citations remain tied to each answer's retrieved passages. Frontend development checks run with `npm ci --ignore-scripts` and `npm run test:ui` (Node.js 22.13+). After updating rendering dependencies, regenerate their browser bundles and font assets with `npm run vendor:sync`. Committed assets are served directly by FastAPI/Docker; Node.js is not required by the running Python web server.

A lightweight toolset for fetching papers from arXiv, downloading their PDFs, extracting text, and generating chunked datasets for Retrieval-Augmented Generation (RAG) applications.

This repository provides twin implementations in **JavaScript (Node.js/Bun)** and **Python** to fit into any stack.

---

## Project Structure

```
├── rag_system/            # Python app, RAG logic, MCP server, and shared modules
│   └── research/          # Multi-agent deep research (LangGraph agents + harness)
├── scripts/               # Python download, indexing, evaluation, and migration commands
├── tests/                 # Python tests
├── arxiv_downloader.js    # Node.js paper downloader
├── pdf_chunker.js         # Node.js PDF chunker
├── package.json           # Node.js dependencies
├── requirements.txt       # Python dependencies
└── data/                  # Generated outputs (papers, metadata, and chunks)
```

---

## Getting Started

### 1. JavaScript / Bun Pipeline
The Node.js implementation uses standard `fetch` (native in Node.js 18+ or Bun) and `pdf-parse` for text extraction.

**Installation:**
```bash
npm install
# or
bun install
```

**Running the scripts:**
1. Fetch and download PDFs (default query: "Retrieval Augmented Generation"):
   ```bash
   node arxiv_downloader.js
   ```
2. Chunk the downloaded PDFs:
   ```bash
   node pdf_chunker.js
   ```

---

### 2. Python Pipeline
The Python implementation uses the `arxiv` client library, `pypdf` for text extraction, **Chroma DB** for the vector store, and the **Gemini API** for embeddings and RAG answers.

**Installation:**
1. Install all required dependencies:
   ```bash
   pip install -r requirements.txt
   pip install arxiv pypdf
   ```
2. Configure environment variables:
   * Create a `.env` file (copied from `.env.example`).
   * Set your `GEMINI_API_KEY` in `.env`.

**Running the scripts:**
Run these commands from the project root.
1. **Download Phase**: Fetch papers and download PDFs:
   ```bash
   python -m scripts.arxiv_downloader
   ```
2. **Chunking Phase**: Parse PDFs and create text chunks:
   ```bash
   python -m scripts.pdf_chunker
   ```
3. **Database Population**: Generate embeddings via Gemini and store them in Chroma DB:
   ```bash
   python -m scripts.populate_db
   ```
4. **RAG Querying**: Search database and answer questions using Gemini LLM:
   * **Single Query Mode**:
     ```bash
     python -m rag_system.query_rag --query "What is Retrieval Augmented Generation?"
     ```
   * **Interactive Chat Mode**:
     ```bash
     python -m rag_system.query_rag
     ```

---

### 3. Model Context Protocol (MCP) Integration
This repository includes a native **Model Context Protocol (MCP)** implementation:
* **Academic MCP Server (`rag_system/academic_mcp_server.py`)**: Run with `python -m rag_system.academic_mcp_server` from the project root. It exposes tools (`search_arxiv`, `search_semantic_scholar`, `fetch_paper_by_id`, `search_local_rag`, `ingest_live_paper_to_rag`) over stdio for external AI IDEs (Antigravity, Claude Desktop, Cursor).
* **Live Paper MCP Fallback (`rag_system/mcp_client.py`)**: Automatically connects to the MCP server for eligible research queries when local retrieval falls below its relevance cutoff or returns no matching candidates, fetching live papers and generating grounded answers. Plain questions are sent to arXiv as their topic words, all required (`all:graph AND all:weather ...`), with a looser keyword search to top up; queries already in arXiv syntax (`ti:`, `au:`, `AND`, quotes) are sent unchanged, and only as many results as needed are downloaded. Each live paper's title and abstract must pass the reranker's relevance cutoff before it is used or auto-ingested, so off-topic search results never reach answers or the library (no active reranker means no live papers are used). Live papers are shown as unscored.

Start the web app from the project root with `python -m rag_system.app`.

**Reviewing off-topic papers.** Before the live relevance check existed, every live result was auto-ingested, so a library may hold unrelated papers. `python -m scripts.find_offtopic_papers` (in Docker: `docker compose exec web python -m scripts.find_offtopic_papers`) scores each paper's title and the start of its abstract against the topics in `scripts/batch_ingestion.py` with the local reranker (never Cohere), and lists papers whose best match is below the relevance cutoff, with their closest topic and arXiv categories. It only reads; nothing is removed. Add topics your library also covers with `--topic "Computer vision"` (repeatable), list every paper with `--all`, and save the report with `--json report.json`. Papers stop being scored once a topic matches, so time grows mainly with the number of doubtful papers; progress is printed per topic.

Source `relevance_score` values are retrieval ranking signals on a 0–1 scale, **not probabilities that an answer is correct**. Cohere and FlashRank bounded scores are preserved; Sentence Transformers is explicitly asked for logits and receives one sigmoid transformation. The API no longer returns synthetic `confidence` or `distance` fields; unscored live sources have null `relevance_score`, `rerank_score`, and `rrf_score`. Existing semantic cache entries from the old scoring scheme are ignored.

`REFUSAL_THRESHOLD` remains the global relevance cutoff (default `0.70`). Optional `REFUSAL_THRESHOLD_COHERE`, `REFUSAL_THRESHOLD_SENTENCE_TRANSFORMERS`, and `REFUSAL_THRESHOLD_FLASHRANK` override it for each provider. These defaults are heuristics: rerun `python -m scripts.calibrate_threshold` on representative questions after changing provider, model, or scoring version. Old calibration results used the previous scoring scheme and should not be reused. See the [Sentence Transformers activation documentation](https://sbert.net/docs/package_reference/cross_encoder/model.html) and [Cohere threshold guidance](https://docs.cohere.com/v1/docs/reranking-best-practices).

---

### 4. Run the web app locally with Docker

From PowerShell in the project folder, run:

```powershell
cd D:\Ragsystem
docker compose up --build -d
docker compose ps
```

Open `http://localhost:8000` in your browser once `docker compose logs -f web` shows `Application startup complete`. The container reads `.env` and uses the existing `data/` folder, including its Chroma database. Set a real `GEMINI_API_KEY` in `.env`; keep `EMBEDDING_PROVIDER` consistent with the existing database. On the first start, Docker downloads the local embedding and reranking models before serving requests; their cache persists in a Docker volume. Local Docker queries allow up to 90 seconds overall, including up to 45 seconds for Gemini. Docker uses hybrid retrieval: Chroma dense search and SQLite full-text search, combined with reciprocal rank fusion and reranking. It loads paper and citation graph data without the large precomputed coauthor map to reduce memory use. Set `RAG_SPARSE_ONLY: "1"` in `compose.yaml` if keyword-only retrieval is needed to reduce dense-search memory use.

To inspect startup or query errors, run `docker compose logs -f web`. Press Ctrl+C to leave the log view. Stop the app with `docker compose down` (the database in `data/` remains on your computer).

Answers stream over the existing `POST /api/query/stream` connection as newline-delimited JSON: `status`, `sources`, `delta` (new answer text), and a final `result` or `error`. Both local-paper and live-paper generation forward Gemini text as it arrives; cached answers and greetings can complete immediately. Citations remain usable during streaming. Only completed answers enter the semantic cache or browser conversation history; interrupted streams display an incomplete notice. Model retry/fallback is allowed before the first answer text, while an interruption after visible text ends the request to avoid joining different model answers. Streaming improves time to visible answer text after retrieval; it does not remove paper-search time.

Deploy the updated backend and `static/` assets together, restart/rebuild your existing RAG service using its current server-specific port, and hard-refresh the browser. No new API key, dependency, database migration, or WebSocket service is required. The response sends `X-Accel-Buffering: no` and `Cache-Control: no-cache`. If a reverse proxy still batches the output, check the existing Nginx location that forwards `/api/query/stream` and configure these directives there (keep its working `proxy_pass` and headers):

```nginx
proxy_http_version 1.1;
proxy_buffering off;
proxy_cache off;
gzip off;
proxy_read_timeout 120s;
```

Use a proxy timeout longer than your `QUERY_TIMEOUT_SECONDS`, then validate with `nginx -t` before reloading Nginx. [Nginx documents buffering and the `X-Accel-Buffering` response header here](https://nginx.org/en/docs/http/ngx_http_proxy_module.html#proxy_buffering). To check delivery after deployment, run this from the server; a fresh, uncached research query should produce `delta` lines before its final `result`:

```bash
curl -N --fail-with-body https://arxiv.shehzaib.com/api/query/stream \
  -H 'Content-Type: application/json' \
  --data '{"query":"Compare retrieval methods for scientific question answering"}'
```

---

For a public website, set `RAG_AUTH_MODE=public` in the running server's environment. Visitors can browse papers, view corpus/graph information, and chat without a token. Set a strong `RAG_API_TOKEN` for administrator access to evaluation results, evaluation runs, and `/api/metrics`; these routes stay blocked if no administrator token is configured. The evaluation dashboard loads only when opened, so it does not trigger a login on the public chat page. Keep this token on the server and enter it only for administration; it is never embedded in frontend code.

For a private website, use `RAG_AUTH_MODE=token` with `RAG_API_TOKEN` to protect all research and administration endpoints. The UI asks for the token in a password field and keeps it only in memory. `RAG_AUTH_MODE=local` (the code default when unset) permits tokenless API access only through a local hostname and private/loopback client. Serve hosted deployments behind HTTPS and configure explicit `RAG_ALLOWED_ORIGINS` only if another browser origin needs access. Compose binds only to `127.0.0.1`. The health endpoint remains public. Request bodies are capped at 64 KiB, questions at 4,000 characters, history at 12 messages, and results at 10. Rate limits apply in public mode too and are per client **per server process**; a multi-worker deployment also needs a shared limit at its gateway. TLS verification is enabled; use trusted CA configuration to resolve certificate errors.

After deploying updated code, change access mode in the **running host's** environment or secret settings and restart the existing RAG service. For this repository's Docker Compose deployment, put the values in the server's `.env` and recreate the existing deployment with `docker compose up -d --build --force-recreate web`; preserve any server-specific host port so it does not conflict with other applications. A plain container restart does not reload Compose environment values. A `503` saying `Hosted API access requires RAG_API_TOKEN.` means local/private mode has not been configured for hosted access. Select `public` for a public website, or configure the token for a private website. `/api/health` can return `200` while protected endpoints are blocked; a displayed zero corpus count during a loading error does not mean stored papers were deleted.

Operational JSON events carry `request_id`; clients may send `X-Request-ID` and receive it back. `/api/metrics` requires administrator authentication in public mode and exposes per-process request/error counts, recent latency, generation token usage, and `active_alerts` when recent errors exceed `RAG_ALERT_FAILURE_THRESHOLD`. Connect a monitoring service to these metrics/log alerts for external notifications. Token usage and USD estimates cover generation calls only. Configure `RAG_MODEL_PRICING_JSON` with your actual per-million input/output rates; estimates remain unavailable for unpriced calls. `LLM_FALLBACK_MODELS` accepts an ordered list of models available to your existing Gemini account. Retries and fallback obey the request deadline; a project-wide quota exhaustion may affect every model in the chain.

Query preparation shares one local embedding model between Chroma and semantic caching, and reuses each question's vector. `RAG_WARM_QUERY_MODELS=1` (default) prepares local embedding/reranking sessions and the graph in the serving process during startup; allow startup to complete before sending research questions. Warm-up does not issue cloud reranking requests. `GRAPH_LOAD_CO_AUTHORS=0` is now the code default for all deployments: generated graphs load the paper/author/citation sections while deriving collaborators on demand, avoiding the large precomputed coauthor map. Compact legacy JSON remains supported but needs a full parse. Set `GRAPH_LOAD_CO_AUTHORS=1` only when full-map loading is needed. Request-correlated start/end events distinguish `cache_init`, `embedding`, `cache_lookup`, `dense_search`, `sparse_search`, `reranker_init`, `reranking`, `parent_context`, and `graph_enrichment`; use their durations to verify performance on the actual server after deployment.

PDF ingestion uses PyMuPDF to retain numbered pages, text-block coordinates, and detected tables as Markdown. Parents never cross page boundaries. Source cards show the page and link to `#page=N` in the original PDF; legacy chunks retain an unknown page rather than an invented reference. Per-paper records in `data/paper_records/` preserve extraction details and override legacy bulk records without rewriting the multi-GB chunk JSON for each live paper. Dense and keyword indexing both consume these records.

Set `PDF_OCR_ENABLED=1` for scanned text (requires Tesseract; included in the Docker image). Set `PDF_VISUAL_MODE=1` to send visual pages to the configured Gemini model for model-assisted transcription of figures, equations, and tables; this makes additional API calls during ingestion. `PDF_VISION_MODEL` can select a vision-capable model available in your account. Text-only mode records warnings where visual evidence may be missing. Even visual transcription can be uncertain; the original page remains the source of truth.

Existing embeddings cannot recover page positions that were discarded. To migrate existing PDFs, explicitly run `python -m scripts.pdf_chunker --reprocess` and then `python -m scripts.populate_db --refresh`. Refresh recomputes embeddings and replaces obsolete chunk IDs; back up your corpus before a large migration. These potentially long indexing commands are not run automatically by the web app or this change.

### 5. Deep research (multi-agent mode)

Turn on **Deep research** under the chat box (or call `POST /api/research/stream`) for questions that need more than one search, such as "Find papers on RAG evaluation, compare their methods, and identify research gaps". Instead of one retrieval and one answer, a team of agents works through the question and writes a cited report:

```
                                          ┌─► analyze   ─┐
plan ─► retrieve × N (same time) ─► collect ─┼─► compare   ─┼─► write ─► verify
                                       │  └─► find_gaps ─┘
                                       └─ no evidence ─► refusal (nothing generated)
```

| Agent | Job |
|---|---|
| Planner | Splits the request into up to `RESEARCH_MAX_SUBQUESTIONS` short, self-contained search queries (at most 20 words each, since long keyword lists score below the relevance cutoff); uses conversation history for follow-ups. |
| Retriever (one per sub-question, run at the same time) | Runs the existing hybrid search + reranker, keeps passages above the relevance cutoff and spreads them across different papers. When nothing qualifies and live research is allowed, it searches arXiv/Semantic Scholar over MCP; live abstracts must also pass the reranker's cutoff, and only those are auto-ingested. |
| Collector | Merges evidence so every sub-question is represented, removes duplicates, and numbers sources 1..N. |
| Analyst, Comparator, Gap finder (all three at the same time) | Each reads the numbered evidence directly: the analyst extracts each paper's problem, method, evaluation, findings and limitations; the comparator compares the papers; the gap finder lists open problems. Every item must cite the sources that show it. Running them together instead of one after another cut time-to-first-text by about 30% in testing. |
| Writer | Streams a Markdown report (Summary, Papers and methods, Comparison, Research gaps, Future directions) citing `[Source n]`. |
| Citation checker | Flags citations to sources that don't exist, reports with no citations, and claims the cited text does not support. |

The **harness** (`rag_system/research/harness.py`) keeps the agents reliable: every agent's JSON output is validated against a Pydantic schema with one repair retry; analysis, comparison and gap items that cite no real source are dropped; a per-run model-call budget always keeps one call for the writer; evidence is trimmed to a context budget so every source still appears; the request deadline applies to every step; and a failing planner, analyst, comparator, gap finder or checker degrades the run instead of failing it (only the writer is required). Each step is logged as a `research_agent` event with its duration, streamed to the browser as an `agent` event, and returned in the final result's `trace`. Gemini retries, fallback models and token/cost metrics come from the existing generation layer.

The stream uses the same newline-delimited JSON as chat, plus `plan` (the sub-questions) and `agent` (step status) events. The final `result` adds `plan`, `verification` (`verified`, `needs_review` or `unchecked`, with the flagged claims), `trace` and `model_calls`. A normal run makes 6 model calls (7 with conversation history); reports are not stored in the semantic cache.

Settings (see `.env.example`): `RESEARCH_TIMEOUT_SECONDS` (default 150), `RESEARCH_AGENT_TIMEOUT_SECONDS` (45 per call), `RESEARCH_MAX_LLM_CALLS` (12), `RESEARCH_MAX_SOURCES` (8), `RESEARCH_MAX_CONTEXT_CHARS` (24000), `RESEARCH_MAX_CONCURRENCY` (3 searches at once), `RESEARCH_MAX_CONCURRENT_RUNS` (2 runs per process) and `RAG_RESEARCH_RATE_LIMIT_PER_HOUR` (20 runs per client per hour, separate from the per-minute API limit). In `public` mode the research endpoint is open like chat; in `token` mode it needs the token.

Deploying: this adds the `langgraph` dependency, so rebuild the image (`docker compose up -d --build --force-recreate web`). If Nginx fronts the app, give `/api/research/stream` the same unbuffered settings as `/api/query/stream`, with `proxy_read_timeout` above `RESEARCH_AGENT_TIMEOUT_SECONDS` (the longest silent gap between events).

---

### 6. Privacy & data

The papers are public arXiv papers; the personal data is what visitors type and, for signed-in users, their saved chats. The web UI shows a short notice under the chat box, and its **Privacy & data** link opens the details below, filled from `GET /api/privacy` so the page matches the server's configuration.

**Where questions go.** To answer, the server sends the question, recent messages from the chat and the matching paper passages to the configured providers: Google Gemini (answers and question embeddings), Groq (answers, first or as backup with `LLM_PROVIDER`), Cohere (reranking, when `COHERE_API_KEY` is set), and arXiv / Semantic Scholar (topic words only, for live search when the library has no good match).

**Masking** (`rag_system/privacy.py`, `RAG_REDACT_PII=1`). Emails, phone numbers, card numbers, national ID numbers and API keys or passwords are replaced with markers such as `[REDACTED_EMAIL]`:

| Where | When |
|---|---|
| Questions and chat history | On arrival, before the model providers, live search, the answer cache and the logs |
| Final answers | Before the `result` event; the browser swaps the streamed text for this filtered answer |
| Saved chats | Before they are written to `data/app.db` |
| Log events | Every field of every `rag.events` line |

Masking is pattern-based and can miss things, so the notice still asks people not to type personal details. Streamed text is shown before the final filtered answer replaces it.

**What is kept, and for how long.**

| Data | Kept | Setting |
|---|---|---|
| Saved chats and their messages | Until the user deletes them, or after this many days with no new message | `RAG_CHAT_RETENTION_DAYS` (180; `0` keeps them) |
| Sign-in sessions | 30 days, then removed | `accounts.SESSION_SECONDS` |
| Answer cache (masked questions and answers, shared by all visitors) | 60 minutes | `SEMANTIC_CACHE_TTL_SECONDS` |
| Accounts (email, scrypt password hash) | Until the user deletes the account | |
| Server logs (client addresses, request times, masked question text) | Until rotated (see below) | PM2 / Docker / Nginx log rotation |

The server applies the chat and session limits at startup and every 6 hours (`accounts.purge_expired`). Deletions overwrite the removed rows (SQLite `secure_delete`). Backups of `data/app.db` should be kept no longer than the chat retention period.

**Users' choices.** Anyone can chat without an account. Signed-in users can delete any saved chat, and the gear button next to **Sign out** opens **Account and data**: **Download my data** (`GET /api/auth/export`, the account and every saved chat as JSON) and **Delete my account** (`POST /api/auth/delete-account`, password required), which erases the account, its sessions and every chat and signs it out on all devices.

**Log rotation.** The app writes logs to standard output; how long they are kept depends on the process manager. Docker Compose keeps at most 5 x 10 MB (`compose.yaml`). Under PM2, install the rotation module once:

```bash
pm2 install pm2-logrotate
pm2 set pm2-logrotate:rotateInterval '0 0 * * *'   # rotate daily
pm2 set pm2-logrotate:retain 30                    # keep 30 rotated files (about 30 days)
pm2 set pm2-logrotate:max_size 50M                 # also rotate early if a file grows past 50 MB
pm2 set pm2-logrotate:compress true
```

Nginx access logs also hold client addresses; most distributions rotate them with `logrotate` (`/etc/logrotate.d/nginx`, often 14 days).

---

## Workflow Details

1. **Download Phase**: The downloaders query the arXiv API, fetch matching papers, save their metadata to `data/papers_metadata.json`, and download the PDFs to `data/papers/`.
2. **Chunking Phase**: The chunkers read the downloaded PDFs, clean hyphenations and newlines, and apply a **sliding window chunking algorithm** (default: 500-word chunks with 50-word overlap). The enriched chunks (including metadata) are outputted to `data/paper_chunks.json`.

---

## Change Log & Execution History

- [2026-11-19] Added a privacy notice. The chat box shows "Questions are sent to outside AI services. Don't include personal details." with a **Privacy & data** link that lists the configured providers and what each receives, what is masked, how long chats, sessions, cached answers and logs are kept, and how to download or delete your data. The details come from the new public `GET /api/privacy`, built from the server's settings. The README has a matching Privacy & data section with PM2 log rotation steps.
- [2026-11-19] Added a data retention policy. Saved chats with no new message for `RAG_CHAT_RETENTION_DAYS` (default 180; `0` keeps them until the user deletes them) are deleted with their messages, and expired sign-in sessions are removed. The server applies the policy at startup and every 6 hours (`accounts.purge_expired`) and logs a `retention_purge` event when it removes anything. Docker Compose now caps container logs at 5 x 10 MB; PM2 deployments need `pm2-logrotate` (see Privacy & data).
- [2026-11-19] Signed-in users can download their data and delete their account. The gear button next to "Sign out" opens an account dialog: "Download my data" saves the account and every saved chat as JSON (`GET /api/auth/export`), and "Delete my account" asks for the password again (`POST /api/auth/delete-account`) before erasing the user with their sessions, chats and messages, signing them out on every device. Deleted rows are overwritten (SQLite `secure_delete`), and password guesses on this route share sign-in's limit of 10 per minute.
- [2026-11-19] Added personal-data redaction (`rag_system/privacy.py`). Emails, phone numbers, card numbers (Luhn-checked), national ID numbers (Pakistan CNIC, US SSN) and API keys or passwords are masked as `[REDACTED_EMAIL]`, `[REDACTED_SECRET]` and so on: in questions and chat history before they reach Gemini, Groq, live arXiv/Semantic Scholar search, the semantic cache and the logs; in final answers (the browser replaces the streamed text with the filtered answer); in saved chats; and in every log event. Patterns are narrow so arXiv IDs, DOIs, years and lists of model sizes are left alone. `RAG_REDACT_PII=0` turns it off.
- [2026-11-19] Added optional accounts with saved chat history. Visitors can still chat without signing in; signing in (email and password) adds a Recents list in the sidebar to reopen, continue, rename and delete chats, and saves the chat in progress. Users, sessions and chats are stored in SQLite at `data/app.db` (`RAG_APP_DB`); passwords are hashed with scrypt, sessions use an HttpOnly cookie, sign-in is rate limited and cross-site changes are refused. New routes live in `rag_system/account_routes.py`.
- [2026-11-19] Redesigned the web UI in a warm, minimal chat style: cream/charcoal palette that follows the system light or dark setting, serif answers, a greeting with the composer centred on an empty chat, suggestion chips, user messages as soft bubbles, a copy button under each answer, and a "New chat" button in the sidebar that clears the conversation and its history. The evaluation view, sources panel, access dialog and toasts use the same colours.
- [2026-11-18] Deep research fits Groq's free tier. The report writer's notes and evidence now share one `RESEARCH_MAX_CONTEXT_CHARS` budget (before, notes could add up to the same amount again), so its prompt stays near 6k tokens; on the live server it reached 8,052 tokens and Groq rejected it outright ("Request too large... Limit 8000"), and the Gemini backup timed out. When every key is rate limited on `GROQ_MODEL`, Groq calls now try `GROQ_FALLBACK_MODELS` (default `openai/gpt-oss-20b`, which has its own per-minute token limit) before Gemini. The live collection now holds all 225,710 chunks (2,538 papers), up from 71,710.
- [2026-11-15] Added `python -m scripts.populate_db --from-keyword-index [--skip-papers report.json]`, which embeds chunks that are in the keyword index but missing from Chroma. It streams chunks from `data/bm25_fts.db` in batches instead of loading `paper_chunks.json`, and writes to a separate `data/chroma_staging` database so it can run while the app serves requests; rerunning resumes. Stop the app and run `--merge-staging` to copy the staged vectors into the live collection without re-embedding. On the live server, 1,708 of 2,528 papers were findable only by keyword search.
- [2026-11-14] `LLM_PROVIDER=groq` now asks Groq first for text prompts and keeps Gemini as the backup. On the live server `gemini-3.6-flash` sometimes sent nothing for 42 s, using up the 90 s chat limit before the Groq fallback could run, while Groq answered in under a second.
- [2026-11-13] Added Groq as a backup model provider. When every Gemini model fails with a rate limit, quota or outage error, text prompts (chat answers, query parsing and every deep research agent, streaming included) go to Groq's `GROQ_MODEL` (default `openai/gpt-oss-120b`), rotating across `GROQ_API_KEY` and `GROQ_API_KEY1`..`GROQ_API_KEY9` and skipping keys that are limited or rejected. Image prompts stay on Gemini. Before this, deep research failed outright whenever the Gemini free-tier per-minute limit was hit.
- [2026-11-09] Live arXiv search now sends a question's topic words (all required, then a looser keyword retry) instead of the whole sentence, and downloads only the results it needs. In live tests relevant papers rose from 0/5 to 5/5 for a weather-forecasting question and searches took 2-3 s instead of 8-9 s, so chat answers questions it previously refused.
- [2026-11-09] Made deep research about 30% faster to first text (122 s to 86 s in a live test) by running the analyst, comparator and gap finder at the same time on the evidence instead of waiting for the analysis, and by capping how much each writes.
- [2026-11-09] Added `scripts.find_offtopic_papers`, a read-only report that scores every library paper against the library's topics with the local reranker and lists papers matching none, so junk saved by the old unfiltered live fallback can be reviewed before removal.
- [2026-11-09] Chat's live MCP fallback now reranks live abstracts and drops off-topic papers before answering or auto-ingesting them, sharing one relevance check with deep research; previously every live result was used and saved, letting unrelated papers accumulate in the library.
- [2026-11-09] Improved deep research retrieval after live testing: planner queries must be short and self-contained, each search spreads its passages across different papers, and live MCP results are reranked so off-topic papers are neither used nor auto-ingested.
- [2026-11-09] Fixed the PDF chunker stopping after the first paper of every batch (it printed a word count from a variable removed in the page-provenance change); added a regression test that chunks several papers.
- [2026-11-09] Added multi-agent deep research: LangGraph planner, parallel retrievers with live fallback, analyst, comparator, gap finder, streamed report writer and citation checker, with a harness for validated outputs, call budgets, context limits, deadlines and per-agent tracing; new `/api/research/stream` endpoint with its own rate limit, a Deep research chat switch, and the retrieval steps of `query_rag` moved into a reusable `retrieve_sources` with unchanged chat behaviour.
- [2026-10-25] Fixed mobile navigation controls overriding desktop visibility and stretching into a white page-height bar, added compact dark button styles with keyboard focus, and refreshed cached UI assets.
- [2026-10-25] Added real Gemini answer streaming for local and live research with incremental Markdown rendering, source events, interruption handling, completed-only cache/history writes, stream regression checks, and reverse-proxy deployment guidance.
- [2026-10-25] Removed standalone decorative dash separators from rendered answers for cleaner reading, preserving dashes in prose and code and refreshing browser asset versions.
- [2026-10-25] Replaced regex answer formatting with safe self-hosted Markdown/math rendering, cleaned answer typography, grouped paper sources while preserving citation IDs, scoped citations to each answer, and restored visible accessible source controls and mobile navigation.
- [2026-10-25] Reduced query preparation work by sharing/reusing local embeddings, warming serving-process models, defaulting to the lean graph, reusing graph traversals, locking lazy initialization, and logging individual preparation stages.
- [2026-10-25] Moved the canonical repository to GitLab on main, preserved the full project history and GitLab initialization commit, and retained the previous GitHub remote as a backup reference.
- [2026-10-25] Added public research/chat access with token-protected administration, deferred evaluation requests until its view opens, styled accessible login dialogs, and retained public API rate/body limits with regression coverage.
- [2026-10-19] Exposed hosted-access configuration errors in the UI, shared token login across chat and evaluation, avoided duplicate prompts from concurrent unauthorized requests, and documented the server-side token/recreation fix for hosted 503 responses.
- [2026-10-18] Sent bounded recent conversation history with browser queries, retained completed turns without request errors, and prevented overlapping submissions so follow-up questions preserve context.
- [2026-10-18] Enforced query deadlines after asynchronous completion and before streaming events so a delayed event loop cannot return results past the timeout; added deterministic regression coverage.
- [2026-10-18] Preserved PDF page/block/table provenance, added optional OCR and visual transcription with explicit coverage warnings, linked citations to source pages, staged paper records without rewriting the large corpus, and added refresh/migration support.
- [2026-10-18] Added request-correlated structured events, protected operational metrics and error alerts, generation token/configured-cost accounting, and bounded retry/fallback models under the request deadline.
- [2026-10-18] Added hosted bearer authentication, local-only defaults, per-client rate/body/input limits, explicit CORS, safe source/evaluation rendering, localhost Docker binding, and restored verified TLS downloads.
- [2026-10-18] Unified live and batch parent/child chunking, persisted real parents and canonical records, made live indexing retryable across both stores, and refreshed parent lookup when the registry changes.
- [2026-10-18] Made evaluations report query/judge failures explicitly, use null for unavailable metrics, score empty-context recall as zero, bypass cache/live retrieval, and support held-out datasets alongside a 15-case smoke suite.
- [2026-10-18] Added cache TTL, bounded LRU retention, corpus/configuration invalidation, process/thread locking, atomic persistence, and concurrent-writer regression tests.
- [2026-10-18] Isolated conversational answers from the shared semantic cache: history-bearing requests always resolve context and never read or write shared cached answers.
- [2026-10-18] Fixed the packaged FTS builder import and made vector/keyword indexing failures propagate to a nonzero ingestion exit status so failed batches can be retried.
- [2026-10-18] Fixed the evaluation button's packaged evaluator import and verified its HTTP success and failure responses without external API calls.
- [2026-10-17] Corrected provider-specific relevance scoring and refusal thresholds, removed fabricated live-source confidence, updated source labels and calibration, invalidated legacy scoring caches, and added regression tests.
- [2026-10-17] Fixed empty local retrieval to attempt permitted MCP live fallback before returning no results, removed the unreachable fallback branch, and added regression coverage.
- [2026-10-12] Enabled Chroma dense retrieval alongside SQLite keyword search in Docker, restoring hybrid retrieval with reciprocal rank fusion and reranking.
- [2026-10-11] Converted NumPy values in streamed chat results to JSON-safe types so completed queries reach the browser instead of ending with a network error.
- [2026-10-11] Added a lower-memory Docker query mode using SQLite full-text retrieval and reranking after Windows reported low virtual memory during dense queries.
- [2026-10-11] Reduced Docker graph memory use by loading papers and citations without the large precomputed coauthor map and calculating collaborators on demand.
- [2026-10-11] Raised local Docker query and Gemini time limits and enabled container restart after Docker engine interruptions.
- [2026-10-11] Added Docker Compose and a lean web image that warms local models before serving and persists their cache alongside the existing `.env` and `data/` directory.
- [2026-10-11] Skipped Gemini metadata parsing for queries without date, paper ID, or page filters, reducing ordinary research query latency and timeout risk.
- [2026-10-11] Moved Python application modules into `rag_system/` and command scripts into `scripts/`, updating imports, subprocess calls, tests, and usage instructions.
- [2026-10-10] Added live, plain-language search progress in the chat UI, with backend status events that distinguish saved-paper search from live website search.

- [2026-10-10] Added fast conversational routing, research-only live fallback, a health endpoint, bounded web queries and external calls, and per-stage RAG timing logs.
- [2026-09-16] Implemented background Auto-Ingestion for live arXiv papers retrieved via MCP fallback, automatically saving full PDFs, embeddings, and FTS5 indices into Chroma DB.
- [2026-09-16] Integrated Model Context Protocol (MCP) Server & Client to dynamically retrieve live papers from arXiv and Semantic Scholar whenever local Chroma DB retrieval falls below the confidence threshold.
- [2026-09-10] Replaced in-memory rank_bm25 linear scan with an on-disk SQLite FTS5 inverted index (data/bm25_fts.db) for sub-5ms BM25 retrieval, instant CLI startup, and ~20MB RAM usage across 224,735 chunks.
- [2026-09-08] Eliminated redundant duplicate embedding API calls per query by computing query_vector once upfront and reusing it across semantic cache lookup, Chroma DB dense retrieval, and semantic cache store.
- [2026-09-07] Refactored duplicate utility functions into centralized utils.py module (date_to_int, clean_text, tokenize_text, setup_windows_encoding) adhering to the DRY principle.
- [2026-09-07] Fixed asymmetric post-filtering bug by adding numeric published_int metadata and enabling true database pre-filtering for published_after in Chroma DB and BM25.
- [2026-09-06] Relocated start_time and semantic cache evaluation to the entry point of query_rag.py, preventing unneeded LLM filter extraction calls on cache hits and ensuring honest latency metrics.
- [2026-09-05] Fixed fail-open vulnerability in query_rag.py by enforcing fail-closed refusal when no reranker is active instead of generating mock scores.
- [2026-09-04] Implemented On-Device Academic Knowledge Graph & Graph RAG with paper-to-paper citations, author collaboration networks, and multi-hop traversal.
- [2026-09-03] Implemented The Refusal Ladder (Multi-Tier Confidence Guardrail) with Sigmoid Cross-Encoder scoring to abort generation on out-of-domain queries and eliminate hallucinations.
- [2026-09-01] Added Multi-Turn Conversational Memory with Query Rephrasing to automatically contextualize pronoun-heavy follow-up questions.
- [2026-09-01] Implemented on-device Semantic Caching with vectorized cosine similarity lookup to achieve sub-30ms response times on repeated/paraphrased queries.
- [2026-08-31] Implemented Metadata Auto-Filtering (Query-to-Filter Translator) in query_rag.py using Gemini in JSON mode.
- [2026-08-29] Integrated local Cross-Encoder reranker (ms-marco-MiniLM-L-6-v2) using sentence-transformers in query_rag.py.
- [2026-08-27] Implemented the RAG Triad Quantitative Evaluation Framework (Faithfulness, Answer Relevance, Context Recall & Precision) with a command-line runner and a web dashboard.
- [2026-08-26] Refactored list parsing in frontend helper.js to bundle entire list blocks, fixing number sequence resets (1, 1, 1 -> 1, 2, 3) and line breaks.
- [2026-08-26] Implemented Hybrid Retrieval (Dense + Sparse) with Reciprocal Rank Fusion (RRF) using rank_bm25.
- [2026-08-25] Updated .gitignore to exclude data/chroma_db_backup/ directory from Git tracking.
- [2026-08-25] Configured standard output stream encoding to UTF-8 on Windows in populate_db.py to prevent console encoding failures.
- [2026-08-25] Increased arXiv search max_results to 300 in batch_ingestion.py to resolve query exhaustion and discover new papers.
- [2026-08-24] Optimized pdf_chunker.py metadata query to skip malformed old-format paper IDs, enforce 3s sleep to avoid HTTP 429, and auto-generate fallback metadata from filenames.
- [2026-08-23] Optimized pdf_chunker.py and populate_db.py to cache and skip re-processing chunk data and re-calculating existing database embeddings.
- [2026-08-23] Scaled target papers count to 3,000 and expanded predefined query list in batch_ingestion.py.
- [2026-08-22] Added individual-fallback mechanism to pdf_chunker.py for fetching metadata to handle invalid/old-format arXiv ID failures.
- [2026-08-22] Fixed UnicodeEncodeError crash in batch_ingestion.py when piping child output containing emoji characters.
- [2026-08-22] Created batch_ingestion.py control script to automate loop downloading and indexing papers in batches of 50 up to 1,500.
- [2026-08-22] Downloaded 43 new research papers on Graph/Agentic RAG and indexed all 4,373 chunks into Chroma DB using local open-source embeddings.
- [2026-08-22] Linked frontend sidebar stats component with backend stats API to dynamically fetch and display actual paper and chunk counts.
- [2026-08-22] Added /api/stats endpoint to app.py to expose the actual dynamic paper and chunk counts from Chroma DB.
- [2026-08-22] Patched clean_text in pdf_chunker.py to strip unpaired surrogate characters that crash Rust-based tokenizers.
- [2026-08-22] Updated query_rag.py to support querying Chroma using local embedding function.
- [2026-08-22] Updated populate_db.py to support local embeddings using Chroma's built-in ONNX embedding function.
- [2026-08-22] Enhanced pdf_chunker.py to dynamically query arXiv API for missing paper metadata and chunk all downloaded files.
- [2026-08-22] Configured local open-source embedding provider (ONNX MiniLM) in the environment configuration.
- [2026-08-21] Wrapped PDF downloader in a try-except block in arxiv_downloader.py to robustly handle transient errors and missing URLs.
- [2026-08-21] Modified paper selection dropdown to display only the paper title without prefixing the paper ID.
- [2026-08-21] Refactored monolithic frontend into modular ES Modules and native reusable Web Components (RagSidebar, RagChat, and RagSources).
- [2026-08-20] Created a premium web user interface (FastAPI + HTML/CSS/JS) for interactive chat and metadata filtering in app.py.
- [2026-08-20] Configured global SSL bypass context in arxiv_downloader.py to prevent local environment certificate verification errors.
- [2026-08-20] Updated PDF downloading method in arxiv_downloader.py to use urllib since result.download_pdf was removed in arxiv python library v4.0.0+.
- [2026-08-20] Increased downloader max results default from 10 to 50 in arxiv_downloader.py.
- [2026-08-20] Added metadata filtering support (paper ID, publication date range, and minimum page count) to query_rag.py.
- [2026-08-19] Updated .gitignore to exclude data/chroma_db/, paper_chunks.json, and papers_metadata.json from Git.
- [2026-08-19] Updated LLM model default to gemini-2.5-flash because gemini-1.5-flash is no longer supported on the current API version/region.
- [2026-08-19] Added retry logic with exponential backoff and reduced default batch size to 10 in populate_db.py to prevent 429 quota exhaustion errors.
- [2026-08-19] Switched default embedding model to gemini-embedding-001 in config and code because text-embedding-004 is deprecated/unsupported.



- [2026-08-19] Fixed a key mismatch bug in pdf_chunker.py to support both camelCase and snake_case metadata keys.

- [2026-08-16] Added requirements.txt, populate_db.py, and query_rag.py to build and run the Python Chroma DB + Gemini RAG system.
- [2026-08-16] Created the initial README.md explaining project structure, installation, usage, and pipelines.

- [2026-09-12] Fixed pdf_chunker.py: all_parents registry was built in memory but never written to disk; added save of paper_parents.json so parent text is stored once and children reference it by parent_id only.
- [2026-09-12] Fixed query_rag.py: removed parent_text from SQLite SELECT and sparse candidate metadata; added get_parent_registry() lazy loader that reads paper_parents.json once and resolves parent text by parent_id at query time, with legacy fallback for old Chroma rows that still have parent_text embedded.
