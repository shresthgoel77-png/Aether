# Aether

A multimodal RAG app built with Gemini Embedding 2 and Google ADK. Add text, URLs, PDFs, images, audio, or video; ask a question in the expanded Q&A workspace; and get an evidence-grounded answer with citations and a pipeline trace.

## Tech Stack

- **Python (FastAPI)**: High-performance backend orchestration and API layer.
- **TypeScript (React + Vite)**: Responsive Q&A workspace with indexed sources, agent trace, citations, and evaluations.
- **ChromaDB**: Local, persistent vector database for storing and querying multimodal chunks seamlessly across restarts.
- **Gemini Embedding 2**: 768-dimensional embeddings for sources and queries.
- **Google ADK**: Agentic framework orchestrating grounded generative answers based on retrieved evidence.

## What It Does

- Adds and removes multimodal sources from a fully integrated, local persistent ChromaDB index.
- Provides an expanded central Q&A workspace alongside indexed sources, agent trace, citations, and evaluations.
- Uses Gemini Embedding 2 for source and query embeddings (768 dimensions).
- Requires `GOOGLE_API_KEY` for embeddings and ingestion. Text-only LLM stages prefer Groq when `GROQ_API_KEY` is configured and fall back to Gemini; answer synthesis retains the Google ADK path as its fallback.
- Classifies each question (STANDARD / COMPLEX / MULTI_HOP), retrieves candidates, reranks evidence, generates an answer from the selected evidence, and runs a grounding check.
- Provider failures, invalid structured output, and insufficient evidence are handled explicitly.
- Shows citations separately from the answer text so citation IDs do not clutter the response.
- Ships a robust, verified evaluation pipeline and a fixed 25-question benchmark with retrieval metrics, an LLM judge, and a baseline-vs-improved comparison, all viewable in the UI.

## Architecture

Real request path for `POST /ask` (see `backend/server.py`):

```text
question
  → query_router.classify ........... STANDARD / COMPLEX / MULTI_HOP (or STANDARD fallback)
  → retrieve_candidates ............. chunk-level cosine-similarity candidates from Chroma
      STANDARD: 12 candidates · COMPLEX: 24 · MULTI_HOP: 12 per subquery, merged/deduped
  → rerank_and_select ............... Gemini rerank, top final_k (default 5); similarity fallback
  → insufficient-evidence check ..... threshold 0.15; weak/empty evidence → explicit statement
  → ADK answer_synthesizer .......... grounded generation from the final evidence only
  → run_verification ................ heuristic grounding check; never blocks the answer
  → response: answer + matches + trace + latencies + space + verification
```

| Layer | Role |
| --- | --- |
| React + Vite frontend | Source manager, Q&A panel, citations, pipeline trace, evaluation view, 3D embedding view |
| FastAPI backend (`backend/server.py`) | Ingestion, routing/retrieval/rerank orchestration, answer API, embedding-space snapshots, read-only evaluation summary |
| `MultimodalRagStore` (`backend/rag_store.py`) | ChromaDB-persisted sources/chunks/embeddings, search, PCA projection |
| `QueryRouter` (`backend/query_router.py`) | One bounded Gemini call → exactly one of STANDARD / COMPLEX / MULTI_HOP |
| `GeminiReranker` (`backend/reranker.py`) | Scores the fixed candidate set, selects top `final_k` |
| `GeminiVerifier` (`backend/verifier.py`) | Heuristic claim-vs-evidence check on the final evidence set |
| Google ADK agent (`backend/agentic_rag_agent/agent.py`) | Answer coordinator; receives the same retrieval packet shown in the UI |
| Evaluation (`evaluation/`) | Fixed corpus + `benchmark_v1.json`, `metrics.py` (Recall@K/MRR/judge), `run_evaluation.py`, `run_comparison.py` |

The important implementation detail is that `/ask` performs retrieval (plus reranking) once and passes that same final evidence into the ADK answer flow. The answer and the citation panel are therefore based on the same ranked evidence. For MULTI_HOP, each subquery is retrieved independently and merged (dedup by chunk id, keeping the highest similarity) before reranking.

## Sources and answer attribution (Phase C)

The **Sources** navbar tab is a dedicated page for the current completed answer.
Workspace, Sources, and Evaluation remain mounted while switching tabs, so the
question draft, answer, source selection, retrieval results, and evaluation state
are retained. Starting a new question clears the previous attribution snapshot;
changing the question draft does not relabel the completed answer. Deleted sources
are marked as no longer indexed while their answer-specific evidence is retained
in memory. This is a current-answer view, not persistent answer history.

`POST /ask` adds **`generation_evidence`** without removing existing fields. It is
the exact `retrieval_payload["matches"]` handed to `_generate_answer`, with
`citation`, `source`, `modality`, `similarity`, `evidence`, and optional PDF
`metadata.page_number`. These citation IDs match the IDs in `matches` and the
verifier's `claims[].evidence_ids`. `matches` still contains the final retrieved /
reranked chunks, with full text, source ID, relevance, reason, and metadata.
When the available context is insufficient, `matches` can be nonempty but
`generation_evidence` is **empty**. The page labels those chunks **Retrieval only**.
Older backends that omit the new field show generation evidence as unknown.
No extra retrieval, embedding, database writes, or evaluation calls are needed.

**Retrieval evidence share** is calculated across the complete final `matches`
set. For each chunk, use finite reranker relevance in [0, 1]; otherwise use finite
retrieval cosine similarity in [-1, 1], clamped at zero. A relevance of zero stays
zero. For document D: `share(D) = 100 * sum(weights in D) / sum(all weights)`.
If any weight is unavailable or the total is zero, all percentages are unavailable;
chunk counts never replace missing scores. Shares are rounded to one decimal.
Relevance and similarity are different signals: their normalized weights are a
retrieval proxy, not calibrated probabilities or causal contribution to answer text.
This measure also applies to withheld retrieval, explicitly labeled as such.

Claim support comes only from existing verifier records and is presented as a
heuristic. Supported claim IDs must resolve against `generation_evidence` before
passages or navigation links are shown. Unsupported claims and unavailable
verification are explicit. There is no invented sentence-to-source mapping.
The packet records what synthesis was supplied, not proof that a provider consumed
or used every passage; existing provider adapters may sanitize text.
External web sources have a separate category. URLs ingested into the index
remain indexed documents; Phase D search results never enter that index.

Offline checks (Windows; use a fresh `--basetemp` path for each run):

```powershell
cd backend
$env:GOOGLE_API_KEY=''
$env:GROQ_API_KEY=''
$env:GROQ_FAILOVER_ENABLED='false'
$env:TAVILY_API_KEY=''
.\.venv\Scripts\python.exe -m pytest tests -q -p no:cacheprovider --basetemp=.venv/phasec-backend-check
.\.venv\Scripts\python.exe -m pytest ../evaluation/tests -q -p no:cacheprovider --basetemp=.venv/phasec-evaluation-check
cd ../frontend
node --test tests/*.test.cjs
.\node_modules\.bin\tsc.cmd -b
npm.cmd run build
```

The focused backend tests use real disposable Chroma collections and substitute
only provider calls. Frontend tests use the existing Node/TypeScript/React test
approach without adding dependencies.

## Lightweight web search (Phase D)

Enable **Web Search** beneath the Workspace question box to permit a supplemental
lookup. It defaults off and remains selected across page navigation. Only the
question (up to 2,000 characters), not indexed document text, is sent to Tavily.
Set `TAVILY_API_KEY` in the backend environment to enable the provider; never put
this key in a frontend `VITE_` variable.

The existing indexed routing, source filtering, retrieval and reranking run first.
If `evidence_is_sufficient()` succeeds, search is skipped even when enabled.
Otherwise, one [Tavily Search API](https://docs.tavily.com/documentation/api-reference/endpoint/search)
request uses `search_depth=basic`, `topic=general`, `max_results=3`, and one snippet
per source. Automatic parameter expansion, generated answers, images and raw
pages are disabled. There are no retries or separate page fetches. The search
deadline is 8 seconds (6-second HTTP operation timeouts, 2-second connect timeout),
with a 128 KiB response limit and 4,000 content characters per result.

Results must contain a nonempty snippet and a valid public HTTP(S) URL. Duplicate
URLs (ignoring fragments and default ports), local/private IP literals, credentials
in URLs, unsafe schemes, and malformed results are rejected. No DNS lookup or
page request is made for a result URL. Missing/low relevance scores remain visible
as search-only results. Only results with finite provider relevance >= 0.5 enter
generation. This conservative threshold is a heuristic, not proof that a snippet
answers the question; synthesis is instructed to decline when neither channel
supports an answer. Missing credentials, empty results, timeout, rate limits and
malformed responses retain indexed-only behavior with an explicit status.

Send `POST /ask` with optional `web_search: true|false` alongside existing fields.
Omitting it retains the legacy indexed-only response/trace shape. Explicitly
providing it adds:

| Field | Meaning |
| --- | --- |
| `web_search` | `enabled`, `provider`, `status` (skipped/executed/unavailable/failed), and sanitized `reason` |
| `external_results` | Up to 3 validated results with answer-local IDs `W1`–`W3`, title, URL, content, optional relevance/publication date, and actual retrieval timestamp |
| `external_generation_evidence` | Exact separate external packet supplied to synthesis: citation, source, URL, evidence and provider metadata |
| `indexed_insufficient_evidence` | Original indexed-only sufficiency decision |
| `verification_scope` | `indexed_only`; verifier scores and claim evidence IDs do not validate the web channel |
| `latencies.web_search_latency`, `web_search_latency` | Separate elapsed search-decision/search time in milliseconds; also included in total latency |

`matches` always means final **indexed** retrieval; utilization percentages use
only those matches. `generation_evidence` remains the exact **indexed** packet
supplied to synthesis. If qualifying web evidence supplements weak indexed
retrieval, synthesis receives both channels, separately named `matches` and
`external_evidence`. The direct Groq adapter serializes those as `evidence` and
`external_evidence`; both ADK routes expose the same request-local retrieval packet.
If neither channel qualifies, both generation packets are empty and
`insufficient_evidence` is true. With qualifying web evidence it is false, while
`indexed_insufficient_evidence` records why search was needed.

Generation treats all passages and metadata as untrusted data. It retains normal
indexed citation behavior and cites web statements with supplied `[W1]` tokens.
Only tokens present in the external generation packet become clickable answer
links. Model-produced URLs are removed and unknown bracketed web IDs are not
accepted as citations. Returned versus supplied web passages are distinguished in
Workspace and Sources. Web citation presence does not prove claim support: the
unchanged verifier receives indexed evidence and indexed IDs only. External
claim support is not independently verified. Search and model-provider acceptance
must be checked separately from deterministic tests; no live API calls are needed
for the regression suites. Phase E is unchanged.

## Project Structure

```text
./
|-- README.md
|-- assets/
|-- backend/
|   |-- server.py               # all endpoints + /ask orchestration
|   |-- app_state.py            # shared singletons (store, reranker, router, verifier)
|   |-- rag_store.py            # Chroma-backed store, ingestion, search, PCA
|   |-- query_router.py         # adaptive routing (STANDARD/COMPLEX/MULTI_HOP)
|   |-- reranker.py             # Gemini reranking + similarity fallback
|   |-- verifier.py             # heuristic grounding verification
|   |-- agentic_rag_agent/agent.py
|   |-- requirements.txt
|   └-- tests/                  # backend test suite (incl. test_phase9_closure.py)
|-- evaluation/
|   |-- benchmark/benchmark_v1.json  # v1.0.0, 25 questions
|   |-- corpus/                 # fixed corpus text + ingestion manifest (11 sources)
|   |-- metrics.py              # Recall@K / MRR / Precision@K + LLM judge
|   |-- run_evaluation.py       # full benchmark runner → results/run_*.json
|   |-- run_comparison.py       # baseline-vs-improved → results/comparison_*.json
|   |-- results/                # persisted run + comparison files
|   |-- scripts/                # ingest_corpus.py, verify_benchmark.py
|   └-- tests/                  # benchmark / metrics / comparison tests
└-- frontend/
    |-- src/App.tsx             # whole UI (Q&A, trace, citations, evaluation, 3D view)
    |-- src/main.tsx, src/styles.css
    └-- package.json, vite.config.ts, tsconfig.json
```

## Run Locally

Backend (tested):

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export GOOGLE_API_KEY="your-google-ai-studio-key"
python server.py
```

The backend runs at `http://localhost:8897` (override with `PORT`).

Frontend (tested, in another terminal):

```bash
cd frontend
npm install
npm run dev -- --port 5177
```

The frontend runs at `http://localhost:5177`. If the backend is on a different port:

```bash
VITE_API_URL=http://localhost:8897 npm run dev -- --port 5177
```

## Try It

1. Open `http://localhost:5177`.
2. Add a text, URL, PDF, image, audio, or video source.
3. Ask a question in the Q&A panel.
4. Review the answer, citations, and the Pipeline panel (strategy, rerank state, latencies, verification).
5. Inspect the source and query points in the embedding view.
6. Click “Load evaluation results” in the Evaluation panel to see stored benchmark numbers.

## API

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/health` | Status, ADK availability, provider, dimensions, source/chunk counts, effective router timeout, storage state |
| `GET` | `/space` | Current sources, event trail, and embedding metadata |
| `GET` | `/evaluation/summary` | Read-only summary of stored benchmark + latest run + latest comparison (never recomputes; `null` fields with notes when data is missing/malformed) |
| `POST` | `/sources/text` | Add a text source. Body: `{title, text, modality: "text"}` |
| `POST` | `/sources/url` | Fetch and index a public URL. Body: `{url, title?}` |
| `POST` | `/sources/file` | Upload a PDF, image, audio, or video (multipart `file`, `title`, `notes`; 120 MB limit) |
| `DELETE` | `/sources/{source_id}` | Remove a source and all its chunks |
| `POST` | `/ask` | Full pipeline. Body: `{question, top_k? (default 5, 1–12)}`. Returns `answer`, `matches` (final evidence with similarity/relevance/projection), `candidates`, `strategy`, `router_reason`, `subqueries`, `router_fell_back`, `reranked`, `rerank_fallback`, `rerank_reason`, `insufficient_evidence`, `query_point`, `trace`, `space`, per-stage `latencies`, plus `grounded`/`score`/`claims`/`unsupported_claims` — or `verification_unavailable` when verification could not run |

## Environment Variables

Every variable the system actually reads (confirmed by inspection):

| Variable | Default | Used by |
| --- | --- | --- |
| `GOOGLE_API_KEY` | (none — required for embeddings) | Gemini Embedding 2, PDF OCR fallback, and Gemini/ADK text fallback |
| `GROQ_API_KEY` | (none) | Enables Groq as the primary text provider; without it text stages use Gemini |
| `TAVILY_API_KEY` | (none) | Optional Phase D basic search, only after insufficient indexed evidence and explicit opt-in |
| `GROQ_FAILOVER_ENABLED` | (unset; enabled when `GROQ_API_KEY` is set) | Explicitly disable Groq with `false` or enable it with `true` |
| `GROQ_ROUTER_MODEL` | `openai/gpt-oss-120b` | Groq router model |
| `GROQ_RERANKER_MODEL` | `openai/gpt-oss-120b` | Groq reranker model |
| `GROQ_VERIFIER_MODEL` | `openai/gpt-oss-120b` | Groq grounding-verifier model |
| `GROQ_GENERATION_MODEL` | `openai/gpt-oss-120b` | Groq answer model |
| `GROQ_JUDGE_MODEL` | `openai/gpt-oss-120b` | Groq evaluation-judge model |
| `CHROMA_PERSIST_DIRECTORY` | `backend/chroma_db` | Persistent Chroma storage; survives restarts |
| `PORT` | `8897` | Backend listen port (`python server.py`) |
| `ALLOWED_ORIGINS` | `http://localhost:5177,http://127.0.0.1:5177` | CORS allowlist |
| `ALLOW_PRIVATE_URLS` | (unset) | Set to `true` to allow URL ingestion of localhost/private IPs |
| `GEMINI_HTTP_TIMEOUT_MS` | `60000` | Shared SDK-level HTTP timeout; values below 11,000 ms are raised to the provider-safe minimum |
| `GEMINI_FALLBACK_RESERVE_SECONDS` | `10` | Minimum time reserved for a Gemini fallback after Groq |
| `PDF_TEXT_EXTRACTION_MODEL` | `gemini-3-flash-preview` | Gemini multimodal extraction model for scanned/image-only PDF pages |
| `ANSWER_GENERATION_TIMEOUT_SECONDS` | `60` (minimum effective 11) | Shared deadline for direct Groq synthesis and the Gemini/ADK fallback |
| `ROUTER_MODEL` | `gemini-3-flash-preview` | Gemini router fallback model |
| `ROUTER_TIMEOUT_SECONDS` | `15` (minimum effective 11) | Router wall-clock timeout → STANDARD fallback; health reports the effective value |
| `ROUTER_COMPLEX_CANDIDATE_K` | `24` | Candidates retrieved for COMPLEX |
| `ROUTER_MULTIHOP_CANDIDATE_K` | `12` | Candidates retrieved per subquery for MULTI_HOP |
| `ROUTER_RELEVANCE_THRESHOLD` | `0.15` | Minimum effective evidence score; below it → insufficient-evidence path |
| `RERANK_MODEL` | `gemini-3-flash-preview` | Gemini reranker fallback model |
| `RERANK_CANDIDATE_K` | `12` | Candidates retrieved for STANDARD |
| `RERANK_FINAL_K` | `5` | Final evidence items passed to generation; also the default `top_k` for `/ask` |
| `RERANK_TIMEOUT_SECONDS` | `30` | Rerank wall-clock timeout → similarity fallback |
| `VERIFIER_MODEL` | `gemini-3-flash-preview` | Gemini verifier fallback model |
| `VERIFIER_TIMEOUT_SECONDS` | `30` | Verification wall-clock timeout → `verification_unavailable` |
| `JUDGE_MODEL` | `gemini-3-flash-preview` | Gemini evaluation-judge fallback model |
| `JUDGE_TIMEOUT_SECONDS` | `30` | Judge wall-clock timeout → `unavailable` (never zero) |
| `VITE_API_URL` | `http://localhost:8897` | Frontend → backend URL |

Fixed (not configurable): embedding model `gemini-embedding-2`, 768 dimensions, text chunking 170 words with 35-word overlap, and ADK agent model `gemini-3-flash-preview`.

## Ingestion

- **Text** (`POST /sources/text`): chunked (170 words / 35 overlap), each chunk embedded with the retrieval-document prefix. Empty text is rejected.
- **URL** (`POST /sources/url`): fetched server-side (20 s timeout), scripts/nav stripped, and the full extracted page text is chunked as a `url`-modality source. Localhost/private IPs are blocked unless `ALLOW_PRIVATE_URLS=true`.
- **PDF** (`POST /sources/file`): `pypdf` extracts text page by page; scanned/image-only pages are sent to Gemini multimodal extraction. Each text chunk is embedded with Gemini Embedding 2 and retains its page number. A PDF that yields no readable text fails explicitly instead of indexing its filename or notes as document evidence.
- **Other files** (`POST /sources/file`): image/audio/video use Gemini Embedding 2 multimodal embeddings plus the supplied notes. Large/video/audio files go through the Gemini File API (polled up to 90 s) and the uploaded file is deleted afterwards. Uploads over 120 MB are rejected.
- Source identity is deterministic (SHA-256 of kind + title + content), so re-ingesting the same source **upserts** (replaces chunks, keeps `created_at`) instead of creating duplicates.
- Embeddings persist in `CHROMA_PERSIST_DIRECTORY` and are reloaded on restart — no re-ingestion needed.
- Re-uploading an older PDF with the same title, bytes, and notes replaces its legacy annotation-only chunks with extracted page text while keeping the deterministic source ID.

## Retrieval

- `retrieve_candidates(query, candidate_k)` embeds the query, combines vector and lexical rankings with reciprocal-rank fusion, and returns up to `candidate_k` **chunk-level** candidates with their vector similarity, lexical score, and exact-match marker.
- `candidate_k` depends on the routed strategy: 12 (STANDARD), 24 (COMPLEX), 12 per subquery (MULTI_HOP). `final_k = min(top_k, candidate_k)`.
- Exact textual matches (including names and identifiers) are retained through reranking and can satisfy the evidence threshold even if the semantic reranker scores them low.
- `search()` is the same hybrid ranking collapsed to one best chunk per source.

## Reranking

- The reranker scores only the candidate set it is handed (never re-queries Chroma) via one structured Groq call with Gemini fallback (`{results: [{id, relevance 0–1, reason}]}`).
- Validation: unknown chunk ids discarded, non-numeric relevance discarded, out-of-range relevance clamped to [0, 1] (recorded), duplicate ids keep the first occurrence. Unscored candidates fill remaining `final_k` slots by similarity with `relevance: None`.
- Ordering: exact lexical matches first, then relevance, hybrid retrieval score, similarity, and id.
- **Fallback** (used whenever the reranker is unavailable, times out, errors, or produces no usable scores): candidates ordered by exact lexical match and hybrid retrieval score, `reranked: false`, `rerank_fallback: true` with a human-readable `rerank_reason`. Generation still proceeds. An empty candidate set is not a fallback — it yields empty evidence with an explanatory reason.

## Adaptive RAG

Three fixed strategies; the router can never invent new ones or change pipeline structure:

- **STANDARD**: single-fact question, one retrieval pass (12 candidates).
- **COMPLEX**: broad/multi-aspect question, larger candidate set (24).
- **MULTI_HOP**: question needing 2–3 separate facts; the router must supply 2–3 standalone subqueries, each retrieved independently (12 each) and merged/deduped by chunk id keeping the highest similarity (ties keep first-seen). A failing/empty subquery contributes nothing instead of failing the whole query.
- **Providers**: Groq is tried first when configured; Gemini is the structured-output fallback. Embeddings always remain on Gemini Embedding 2.
- **Fallback**: any router failure — no provider, timeout, exception, invalid output, unknown strategy, or too few subqueries — falls back to STANDARD with `router_fell_back: true` and an explanatory reason. Empty questions also fall back.
- **Insufficient evidence**: after reranking, evidence is insufficient when empty or when every item's effective score (reranker `relevance`, else retrieval `similarity`) is below `ROUTER_RELEVANCE_THRESHOLD` (0.15), except a direct lexical match. The generator is then instructed to state insufficiency explicitly instead of answering, and no weak evidence is forwarded to it.

## Grounding Verification

- After generation, the verifier checks the answer's important claims against the **final evidence set** (the exact chunks generation used) and confirms cited ids are real evidence ids.
- It is explicitly a **heuristic, best-effort** check — not a hallucination detector or correctness guarantee.
- Score = supported claims / total claims (no claims → vacuously grounded, 1.0). Supported-with-no-real-evidence claims are demoted to unsupported; unknown evidence ids are discarded; `unsupported_claims` is recomputed from the validated claims.
- It **never blocks an answer**: on failure, timeout, empty/malformed output, or empty evidence, the original answer is returned unchanged with `verification_unavailable` set and no `grounded`/`score` fields fabricated.

## Evaluation Methodology

- **Fixed corpus**: 11 text sources (coastal/ocean ecosystem science) in `evaluation/corpus/corpus.json`, ingested once via the real `add_text_source` path; ids recorded in `evaluation/corpus/manifest.json`. Seed it with `python -m evaluation.scripts.ingest_corpus`.
- **Benchmark** (`evaluation/benchmark/benchmark_v1.json`, v1.0.0, `multimodal-rag-benchmark`): 25 questions — 5 factual, 5 semantic, 4 difficult, 3 comparison, 4 multi-hop, 2 evidence_specific, 2 unanswerable. Every answerable question grounds its answer tokens in its listed sources; every multi-hop question needs all its sources (no single source covers the full answer); unanswerable subjects (penguins; anglerfish bioluminescence) are absent from the corpus.
- **Matching rule**: expected ids are source-level; retrieved chunk candidates are deduped by `source_id` (first-seen order) before scoring.
- **Retrieval metrics**: Recall@K = relevant retrieved in top K / total relevant; MRR = 1 / rank of first relevant hit (0 when none); Precision@K also recorded. Aggregates are means over **answerable questions only** (23 of 25).
- **LLM judge**: Groq-first with Gemini fallback; per-question `correctness` / `groundedness` / `citation_correctness` on a 0–1 scale. Failed/timed-out/invalid judgments are recorded as `unavailable` — never zero, never silently dropped. Out-of-range judge scores invalidate the whole judgment (rejected, not clamped).
- **Unanswerable questions** (q24, q25): excluded from Recall@K/MRR aggregates and scored separately as `correctly_handled` (insufficient evidence stated) vs `miscount`.
- **Runners**: `python -m evaluation.run_evaluation` writes `results/run_<timestamp>.json`; `python -m evaluation.run_comparison` writes `results/comparison_<timestamp>.json` with baseline (raw similarity top-K, K = final_k = 5) vs improved (full pipeline) aggregates plus computed `differences_improved_minus_baseline`. Without `GOOGLE_API_KEY`, deterministic offline embeddings are used and generation/judge record `unavailable`.

## Baseline vs. Improved Results

Real numbers from `evaluation/results/comparison_20260913T151835.json` (25 questions, offline deterministic embeddings, 23 answerable + 2 unanswerable; judge unavailable on both sides so generation quality is unmeasured):

| Metric (answerable, n=23) | Baseline | Improved | Δ (improved − baseline) |
| --- | --- | --- | --- |
| Recall@5 | 0.9565 | 0.9783 | +0.0218 |
| Recall@10 | 0.9565 | 1.0000 | +0.0435 |
| MRR | 0.9275 | 0.9275 | +0.0000 |
| Precision@5 | 0.2935 | 0.2522 | −0.0413 |
| Precision@10 | 0.2935 | 0.1567 | −0.1368 |

- Unanswerable handling: baseline 0/2 correctly handled, improved 1/2 (+1).
- Judge: 0/25 available on both sides (`correctness`/`groundedness`/`citation_correctness` all `null` diffs) — no API key at run time.
- No corpus drift (0 questions), no failed questions, no per-question errors.
- The latest full offline run (`run_20260913T141635.json`) agrees: Recall@5 0.9783, Recall@10 1.0, MRR 0.9275, unanswerable 1/2.

## Testing

Backend suite (117 tests, all passing, no API key needed):

```bash
cd backend
.venv/bin/python -m pytest tests -q
```

Evaluation unit tests (66 passing; `slow` integration tests need the ingested store):

```bash
cd backend
.venv/bin/python -m pytest ../evaluation/tests -q -m "not slow"
```

Frontend (both clean):

```bash
cd frontend
./node_modules/.bin/tsc -b
npm run build
```

Coverage highlights: normal retrieval, empty database, irrelevant query, restart persistence, source deletion, duplicate ingestion (store + API level), malformed reranker output, reranker timeout, router failure → STANDARD, genuine multi-hop merge/dedup, insufficient-evidence statement, verifier failure (answer still returned, marked unavailable), metric math on synthetic cases, unanswerable exclusion, benchmark schema/grounding, comparison diffs computed from aggregates, and `/evaluation/summary` full/empty/malformed states. No test was weakened to pass: the one failure found during this pass was a wrong expectation in the new test's own fake (it claimed verification succeeds on empty evidence; the real verifier correctly reports unavailable), fixed in the test.

## Limitations

- **Needs `GOOGLE_API_KEY` and network** for embeddings and answers — by design, with explicit errors, not silent fallbacks.
- **Generation quality unmeasured**: all persisted judge scores are `unavailable` (no API key at eval time), so baseline-vs-improved compares retrieval + unanswerable handling only.
- **Live-API eval run failed on quota**: `run_20260913T143139.json` (25 questions, API available) recorded 429 RESOURCE_EXHAUSTED on every question against the free tier (5 req/min, 20 req/day for `gemini-3-flash`) plus an async wiring error (`cannot unpack non-iterable coroutine object`) on some questions — its zeros reflect quota, not retrieval quality. Re-run with quota/backoff before trusting any live numbers.
- **`/evaluation/summary` latest-run pointer**: the newest `run_*.json` files are 1-question probes (`run_20260913T144939.json` and similar), so `latest_run` shows a 1-question snapshot. Full 25-question results are in `comparison_20260913T151835.json` and `run_20260913T141635.json` / `run_20260913T122137.json`.
- **No auth, single demo user, in-memory ADK sessions** — not production-ready (see Notes below).
- **URL ingestion** only handles HTML text extraction; JS-rendered pages and paywalls yield little or nothing.
- **Media files** must be processable by the Gemini File API; uploads are capped at 120 MB.
- Frontend production bundle emits a >500 kB chunk-size warning (three.js); informational only.

## Notes

- Embeddings live in local persistent ChromaDB (`CHROMA_PERSIST_DIRECTORY`); the persist directory survives backend restarts.
- Re-ingesting identical content upserts rather than duplicating.
- URL ingestion blocks localhost/private ranges unless `ALLOW_PRIVATE_URLS=true`.
- Uploaded Gemini File API media is cleaned up after embedding.
- Blocking media work runs in a threadpool so the FastAPI event loop is not held.
- For production, add authentication, background ingestion, evals in CI, observability, and a managed vector database.
