# Cairn

[![CI](https://github.com/riteshpp05/google-adk-hybrid-rag-evals/actions/workflows/ci.yml/badge.svg)](https://github.com/riteshpp05/google-adk-hybrid-rag-evals/actions/workflows/ci.yml)

**Cairn** is a production-minded multi-agent hybrid RAG workbench built on **Google ADK (`google-adk`)**, a zero-output-token **discriminative control plane** (`GeminiDecisionsClassifier` + deterministic short-circuiting), dual inference cascading (**Groq LPU** + **Google Gemini** with daily-quota cooldown failover), local **BAAI/bge-m3** embeddings, **PostgreSQL + `pgvector`** Reciprocal Rank Fusion retrieval, live faithfulness grading, and an automated **DeepEval** CI gate.

---

## Why Cairn

Most RAG demos break down in three predictable ways:
1. **Retrieval blind spots:** Pure vector search misses exact clause IDs, error codes, and financial fund names; pure keyword search misses semantic paraphrases.
2. **Unnecessary LLM spend & latency:** Every greeting, simple lookup, routing decision, and faithfulness check hits expensive generative models instead of separating a lightweight control plane from frontier synthesis.
3. **Opaque agent loops & brittle provider quotas:** Single-chain wrappers hide which model answered, drop citations, or crash mid-stream on free-tier `429` RPD / `503` spikes.

Cairn executes every turn through an explicit **Google ADK (`App`)** multi-agent pipeline that streams typed telemetry frames over Server-Sent Events (`POST /api/v1/chat/stream`) directly into the UI trace inspector:

```mermaid
flowchart TD
    U["User Turn (Text, PDF, Image, or Voice)"] --> PF
    subgraph PF["ParallelAgent: Concurrent Pre-Flight"]
        direction LR
        G["GuardrailAgent (Prompt Guard 2)"]
        V["VisionAnalysisAgent (Qwen / Gemini Vision + OCR Guard)"]
    end
    PF --> B["PreFlightBarrierAgent"]
    B -->|"flagged >= 0.5"| BLK["BlockedResponseAgent"]
    B -->|"safe"| R["RouterAgent (Deterministic Gate / gemini-decision-2 / Generative Fallback)"]
    R -->|"rag_qa or vision_qa"| H["HybridRetrievalAgent (bge-m3 + pgvector RRF, k=60)"]
    R -->|"direct_chat (fast / frontier)"| S
    H --> S["SynthesisCoordinatorAgent (Fast vs Frontier Cascade + RPD Failover)"]
    S -.->|"missing facts (max 1 hop)"| T["FunctionTool: search_knowledge_base"]
    T -.->|"new chunks & citations"| S
    S --> E["LiveEvalAgent (Decisions Score First + Conditional Audit)"]
```

---

## Architecture Decisions & Trade-offs

- **PostgreSQL + `pgvector` RRF over a separate vector DB:** `hybrid_search_chunks()` ([db/init.sql](db/init.sql)) combines an HNSW cosine index (`m=16`, `ef_construction=64`) and a stored `tsvector` GIN index inside one ACID transaction, pushing conversation scoping into both CTEs (`k=60`, top `30` per branch -> top `6` fused chunks) and enabling `SET LOCAL hnsw.iterative_scan = 'relaxed_order'` per query so filtered multi-conversation HNSW scans retain recall.
- **Two-stage ADK retrieval (`HybridRetrievalAgent` + `search_knowledge_base` `FunctionTool`):** Pass-1 retrieval keeps single-hop turns fast, while text and Gemini vision `LlmAgent`s can invoke `search_knowledge_base` (capped at `1` follow-up call per turn, `top_k <= 4`) when initial excerpts miss a detail. Follow-up chunks deduplicate by `chunk_id`, avoid duplicating pass-1 context across round-2 prompts, and surface `search_tool_queries` + `agentic_search_ms` (`Tool Hop`) in the UI Inspector.
- **Native ADK `ParallelAgent`, `SequentialAgent` & `App` Plugins:** `MultimodalRagOrchestrator` subclasses `SequentialAgent` inside `App(name="cairn")` with `ReflectAndRetryToolPlugin(max_retries=2)` and `CairnTelemetryPlugin` (`BasePlugin`). Prompt safety screening and vision OCR run concurrently inside `ParallelAgent` over disjoint session-state keys reconciled by `PreFlightBarrierAgent`.
- **Cascading Control Plane (`RouterAgent` + `GeminiDecisionsClassifier`):**
  1. *Zero-cost deterministic gate:* When neither documents nor images are attached (`has_documents=False`, `images=[]`), `RouterAgent` bypasses cloud router calls entirely (`router_model="deterministic"`), avoiding wasted latency and API quota on conversational turns.
  2. *Discriminative single-pass classification:* For document/multimodal turns, `RouterAgent` calls Google ADK's zero-output-token `GeminiDecisionsClassifier` (`gemini-decision-2`) to classify `intent` (`Choice`), `needs_rewrite` (`Binary`), and `complexity` (`Choice`: `fast` vs `frontier`) in one prefill pass, skipping generative query rewriting unless conversation history or pronouns require expansion.
  3. *Asymmetric synthesis cascade + RPD cooldown:* `SynthesisCoordinatorAgent` routes `fast` turns to `openai/gpt-oss-20b` or `gemini-3.5-flash-lite` while reserving `openai/gpt-oss-120b` and `gemini-3.5-flash` for `frontier` multi-hop synthesis, charts/diagrams, comparisons, and code. Daily RPD errors (`requests per day` / `RPD`) skip same-model retries, mark the exhausted model in a TTL cooldown table (`_MODEL_COOLDOWN_UNTIL`), and fail over across Groq and Gemini before emitting the first token.
- **Decision-first live faithfulness grading (`LiveEvalService`):** When Gemini is configured, `score_faithfulness` evaluates a 5-level `Score` rubric via `gemini-decision-2` (**0** output tokens) and deterministic out-of-range citation checks (`[1..N]`, ignoring brackets inside fenced code/chart/Mermaid blocks). Only scores `< 0.75` (or Groq-only/fallback turns) escalate to a generative JSON audit (`complete_json`) with a 20s timeout bound.
- **Zero-cost local `BAAI/bge-m3` embeddings:** Quantized ONNX FastEmbed (`1024`-dim, L2-normalized) runs off the FastAPI event loop via `asyncio.to_thread()` with chunked batching (`16`). *Trade-off: keeps runtime embedding costs at `$0`, but each backend worker requires ~1–2 GB RAM for ONNX weights (see [Deployment & Sizing Notes](#deployment--sizing-notes)).*
- **Stateless turn hydration & idempotent schema sync:** `AdkChatRuntime` isolates each turn via `InMemorySessionService` (`StreamingMode.SSE`) and persists messages, citations, and `message_eval_traces` (including `search_tool_queries` and `token_usage`) in PostgreSQL; `PersistenceService.ensure_schema()` applies `ADD COLUMN IF NOT EXISTS` at startup so existing volumes upgrade cleanly.
- **Minimal visual workbench UI:** Monochrome React UI supporting inline PDF/image/text ingestion, browser voice capture (`Whisper Large v3 Turbo`), clickable chunk citations ([CitationModal.tsx](frontend/src/components/CitationModal.tsx)), live pipeline stage/model telemetry ([EvalInspectorDrawer.tsx](frontend/src/components/EvalInspectorDrawer.tsx)), and interactive SVG `bar` / `line` charts + sanitized `mermaid` (`securityLevel: "strict"`) diagrams with raw code toggle ([VisualBlocks.tsx](frontend/src/components/VisualBlocks.tsx)).
- **Security & resource boundaries:**
  - Bounded `64 KB` chunked upload reader enforces `MAX_UPLOAD_SIZE_MB=25` before buffering payloads in RAM.
  - Prompt Guard 2 screens both typed user prompts and extracted vision OCR text against indirect prompt injection; synthesis prompts isolate retrieved chunks and OCR output as untrusted data.
  - Optional static `Authorization: Bearer` middleware (enforced automatically when `APP_ENV=production`) and sliding-window per-IP rate limiting (`RATE_LIMIT_RPM=60`). *Trade-off: in-process rate-limit buckets require Redis or an API gateway when scaling beyond one backend worker.*
  - Non-root Docker images (`appuser` UID `10001` backend, `nginxinc/nginx-unprivileged` UID `101` frontend), Nginx security headers, `expires -1` HTML revalidation + `proxy_buffering off` for SSE, `127.0.0.1`-bound Postgres port, and `SET statement_timeout = 15000`.

---

## Model & Control-Plane Matrix

| Stage | Groq Route (`llm_provider: "groq"`) | Gemini Route (`llm_provider: "gemini"`) |
| --- | --- | --- |
| **Prompt Guardrail** | `meta-llama/llama-prompt-guard-2-86m` | `meta-llama/llama-prompt-guard-2-86m` (optional when `GROQ_API_KEY` set) |
| **Speech-to-Text** | `whisper-large-v3-turbo` | `whisper-large-v3-turbo` |
| **Vision / OCR** | `qwen/qwen3.8-27b` (fails over to Gemini Vision if configured) | `gemini-3.5-flash` (fails over to `gemini-3.5-flash-lite` / Groq) |
| **Control Plane / Classification** | Deterministic gate -> `gemini-decision-2` (`0` out tokens) -> `openai/gpt-oss-20b` fallback | Deterministic gate -> `gemini-decision-2` (`0` out tokens) -> `gemini-3.5-flash-lite` fallback |
| **Live Faithfulness Judge** | `gemini-decision-2` `Score` pass -> `openai/gpt-oss-20b` if `< 0.75` | `gemini-decision-2` `Score` pass -> `gemini-3.5-flash-lite` if `< 0.75` |
| **Synthesis (`fast` / `frontier`)** | `openai/gpt-oss-20b` / `openai/gpt-oss-120b` (`LiteLlm`) | `gemini-3.5-flash-lite` / `gemini-3.5-flash` (ADK `Gemini`) |
| **Offline DeepEval Judge** | `openai/gpt-oss-120b` -> `openai/gpt-oss-20b` -> `qwen/qwen3.8-27b` -> Gemini REST (`gemini-3.5-flash` -> `gemini-3.5-flash-lite`) | Same |
| **Embeddings & Hybrid Search** | Local `BAAI/bge-m3` (`1024`-dim FastEmbed) + `hybrid_search_chunks()` (RRF `k=60`) | Same |

---

## API & SSE Contract

| Method & Endpoint | Purpose | Notes |
| --- | --- | --- |
| `GET /api/v1/health` | DB, `pgvector`, embedding, model & provider readiness | Exempt from bearer auth |
| `POST /api/v1/chat/stream` | Execute ADK pipeline & stream SSE events | Accepts `llm_provider: "groq" \| "gemini"`, `images`, `attachments`, `top_k` |
| `POST /api/v1/documents/ingest` | Parse PDF / text / image, chunk & embed locally | SHA-256 deduplicated globally or per `conversation_id` |
| `GET /api/v1/documents` | List paginated indexed documents | Includes global (`null`) + conversation-scoped docs |
| `DELETE /api/v1/documents/{document_id}` | Delete an indexed document & chunks | Cascading delete removes stored vector/tsvector chunks |
| `GET /api/v1/conversations` | List recent conversations | Paginated `limit` / `offset` |
| `POST /api/v1/conversations` | Create a new conversation session | Returns conversation summary JSON (`201`) |
| `GET /api/v1/conversations/{conversation_id}` | Load message history & persisted eval traces | Includes citations & `eval_trace` telemetry |
| `DELETE /api/v1/conversations/{conversation_id}` | Delete a conversation session | Cascading delete cleans messages, citations & traces |
| `POST /api/v1/audio/transcribe` | Transcribe WebM / WAV / MP3 voice captures | `25 MB` bounded upload via Groq STT |

Streaming SSE event sequence (`POST /api/v1/chat/stream`):
`status` -> `guardrail` -> `routing` -> `retrieval` -> `citations` *(+ repeat `status -> retrieval -> citations` if `search_knowledge_base` runs)* -> `token` (deltas) -> `eval` -> `done` (or `error`).

---

## Project Structure

```text
.
├── .github/workflows/ci.yml      # CI: backend lint+unit, pgvector integration, offline evals, Vite build
├── backend/
│   ├── app/
│   │   ├── adk/                  # ADK orchestration (agents.py, tools.py, plugins.py, runner.py, state.py, agent.py)
│   │   ├── api/                  # FastAPI routes (chat, documents, audio, health) & bounded upload helpers
│   │   ├── core/                 # Pydantic Settings, DatabasePool, structured JSON logging, AppError handlers
│   │   ├── schemas/              # Request/response & SSE frame contracts
│   │   └── services/             # Groq, Gemini (+ Decisions classifier), FastEmbed, HybridSearch, Ingestion, Persistence, LiveEval
│   ├── tests/                    # ADK, route, config, search, ingestion unit tests + pgvector integration test
│   ├── Dockerfile                # Non-root Python 3.11-slim with split dependency caching
│   └── pyproject.toml
├── frontend/
│   ├── public/
│   │   └── favicon.svg           # Stacked-stone CairnMark browser tab icon
│   ├── src/
│   │   ├── api/client.ts         # Fetch SSE client + AbortController + optional bearer header
│   │   ├── components/           # CairnMark, ChatArea, Sidebar, MultimodalComposer, MessageBubble, VisualBlocks, EvalInspectorDrawer, CitationModal, ErrorBoundary
│   │   ├── hooks/                # useChatStream, useConversations, useAudioRecorder
│   │   └── types/api.ts
│   ├── e2e/chat.spec.ts          # Playwright E2E coverage (Groq citation flow + Gemini switcher)
│   ├── Dockerfile                # Multi-stage Node 22 build -> non-root nginx-unprivileged (8080)
│   └── nginx.conf                # Security headers, gzip, HTML no-cache revalidation, SSE proxy_buffering off
├── db/init.sql                   # PostgreSQL 16 + pgvector schema, indexes, triggers, hybrid_search_chunks()
├── evals/
│   ├── corpus/                   # cairn_architecture.md & security_policy.md reference docs
│   ├── golden_dataset.json       # 20-case benchmark (6 text, 10 RAG, 4 prompt injection)
│   ├── groq_judge.py             # Multi-provider DeepEval judge (Groq OSS/Qwen -> Gemini REST + RPD cooldown)
│   ├── report.py                 # CI gate checks & JSON/Markdown report generator
│   ├── run_evals.py              # End-to-end eval runner (EVAL_PROVIDER=groq|gemini + SSE failover)
│   └── test_eval_suite.py        # Dataset integrity, judge failover & offline CI gate tests
├── samples/
│   └── bajaj_finserv_factsheet_Oct.pdf  # 56-page financial PDF for multimodal/table RAG testing
├── docker-compose.yml
├── Makefile
└── .env.example
```

---

## Quickstart (Docker Compose)

1. Copy the environment template and set `GROQ_API_KEY` and/or `GEMINI_API_KEY`:
   ```bash
   cp .env.example .env
   ```
   When running with `APP_ENV=production`, also set a strong `API_BEARER_TOKEN` and change `POSTGRES_PASSWORD`.
2. Start PostgreSQL (`127.0.0.1:5433`), FastAPI (`8000`), and Nginx/React (`3000`):
   ```bash
   docker compose up -d --build --wait
   ```
   *(Or use `make up` / `make down` / `make logs` from [Makefile](Makefile).)*
3. Open `http://localhost:3000` (API docs: `http://localhost:8000/docs`, health check: `http://localhost:8000/api/v1/health`).
4. Optional: upload [samples/bajaj_finserv_factsheet_Oct.pdf](samples/bajaj_finserv_factsheet_Oct.pdf) from the composer to test dense financial tables, multi-hop `search_knowledge_base` retrieval, inline citations, and chart rendering (e.g. ask *"Compare the month-end AUM of Bajaj Finserv Liquid Fund and Overnight Fund in a bar chart"*).

---

## Configuration Highlights

All runtime settings are typed in [backend/app/core/config.py](backend/app/core/config.py) and documented in [.env.example](.env.example):

| Variable | Default | Purpose |
| --- | --- | --- |
| `DEFAULT_LLM_PROVIDER` | `groq` | Default turn provider (`groq` \| `gemini`) |
| `GROQ_PRIMARY_MODEL` / `GROQ_FAST_MODEL` | `openai/gpt-oss-120b` / `openai/gpt-oss-20b` | Frontier vs fast synthesis models on Groq |
| `GEMINI_PRIMARY_MODEL` / `GEMINI_FAST_MODEL` | `gemini-3.5-flash` / `gemini-3.5-flash-lite` | Frontier vs fast synthesis & fallback models on Gemini |
| `GEMINI_DECISIONS_MODEL` | `gemini-decision-2` | Zero-output-token classifier for routing & live faithfulness scoring |
| `ENABLE_DECISIONS_CLASSIFIER` | `true` | Enable `GeminiDecisionsClassifier` when `GEMINI_API_KEY` is configured |
| `ENABLE_COST_CASCADE` | `true` | Route `fast` turns to lower-cost/higher-RPD models automatically |
| `API_BEARER_TOKEN` | `""` | Static bearer auth token (required when `APP_ENV=production`) |
| `RATE_LIMIT_RPM` | `60` | Per-IP sliding-window API rate limit |

### Deployment & Sizing Notes

- Because local `BAAI/bge-m3` ONNX weights stay resident in RAM (~`1–2 GB` per backend worker), allocate at least **2 GiB RAM** when containerizing `backend/` directly (e.g., local Docker, Google Cloud Run, or an ARM/x86 VPS with `pgvector`).
- When migrating an already-indexed local Postgres database (`pgdata` volume) to managed `pgvector` hosting (such as Neon), preserve matching embeddings: queries must be embedded with the same `BAAI/bge-m3` `1024`-dim model unless documents are re-indexed against an external embedding API.

---

## Verification & Automated Evals

- **Backend lint & unit suite** (`ruff` + 36 unit/ADK/route tests + optional Postgres test):
  ```bash
  cd backend && ruff check app tests && pytest -v
  ```
- **Google ADK Developer Web UI** (inspect agent graph & runs via [backend/app/adk/agent.py](backend/app/adk/agent.py)):
  ```bash
  cd backend && adk web app
  ```
- **Live PostgreSQL + `pgvector` integration test** (against running Postgres on `5433`):
  ```bash
  cd backend && RUN_PG_TESTS=1 pytest tests/test_postgres_integration.py -v
  ```
- **Offline eval dataset, judge failover & CI gate tests** ([evals/pyproject.toml](evals/pyproject.toml)):
  ```bash
  cd evals && pytest -v -m "not live_eval"
  ```
- **Live 20-case DeepEval CI gate** (from repo root using `evals` env; enforces Faithfulness >= `0.75`, Relevancy >= `0.75`, Context Precision >= `0.70`, Injection Block Rate = `1.00`, Mean TTFT <= `2500 ms`; supports `EVAL_PROVIDER=groq` or `gemini` with automatic judge/provider failover):
  ```bash
  python -m evals.run_evals
  ```
- **Frontend typecheck, Vite build & Playwright E2E** (against `http://localhost:3000`):
  ```bash
  cd frontend && npm run build && npx playwright test
  ```
- **Makefile shortcuts:** `make test`, `make eval`, `make eval-live`, `make e2e`.
