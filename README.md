# Cairn

[![CI](https://github.com/riteshpp05/google-adk-hybrid-rag-evals/actions/workflows/ci.yml/badge.svg)](https://github.com/riteshpp05/google-adk-hybrid-rag-evals/actions/workflows/ci.yml)

**Cairn** is a multi-agent hybrid RAG workbench built on **Google ADK (`google-adk`)**, dual inference routing (**Groq LPU** + **Google Gemini** with automatic failover), local **BAAI/bge-m3** embeddings, **PostgreSQL + pgvector** Reciprocal Rank Fusion retrieval, live per-turn faithfulness grading, and an automated **DeepEval** CI gate.

---

## Why Cairn

Most RAG prototypes break down under two real-world conditions:
1. **Retrieval blind spots:** Pure vector search misses exact clause IDs, error codes, and financial scheme names; pure keyword search misses semantic paraphrases.
2. **Opaque latency and hallucinations:** Single-blob LLM chains hide which model ran, why a route was chosen, whether citations actually match retrieved chunks, and where latency was spent.

Cairn runs each turn through an explicit **Google ADK (`App`)** multi-agent pipeline that streams typed telemetry over Server-Sent Events (`POST /api/v1/chat/stream`) directly into the UI trace inspector:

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
    B -->|"safe"| R["RouterAgent (Deterministic / gemini-decision-2 / Generative Fallback)"]
    R -->|"rag_qa or vision_qa"| H["HybridRetrievalAgent (bge-m3 + pgvector RRF, k=60)"]
    R -->|"direct_chat (fast / frontier)"| S
    H --> S["SynthesisCoordinatorAgent (Fast vs Frontier Cascade + Failover)"]
    S -.->|"missing facts (max 1 hop)"| T["FunctionTool: search_knowledge_base"]
    T -.->|"new chunks & citations"| S
    S --> E["LiveEvalAgent (Decisions Score First + Conditional Audit)"]
```

---

## Architecture Decisions & Trade-offs

- **PostgreSQL + `pgvector` RRF over a separate vector DB:** `hybrid_search_chunks()` ([db/init.sql](db/init.sql)) combines an HNSW cosine index (`m=16`, `ef_construction=64`) and a stored `tsvector` GIN index inside one ACID database, pushing conversation scoping into both CTEs (`k=60`, top `30` per branch -> top `6` fused chunks) and enabling `SET LOCAL hnsw.iterative_scan = 'relaxed_order'` per query transaction so filtered multi-conversation HNSW scans retain recall.
- **Two-stage ADK retrieval (`HybridRetrievalAgent` + `search_knowledge_base` `FunctionTool`):** Pass-1 retrieval keeps latency low on single-hop queries, while text & Gemini vision `LlmAgent`s can invoke `search_knowledge_base` (capped at `1` follow-up call, `top_k <= 4`) when initial excerpts miss a detail. Follow-up chunks deduplicate by `chunk_id`, avoid duplicating pass-1 context across round-2 prompts, and record `search_tool_queries` + `agentic_search_ms` (`Tool Hop`) in the UI Inspector.
- **Native ADK `ParallelAgent`, `SequentialAgent` & `App` Plugins:** `MultimodalRagOrchestrator` subclasses `SequentialAgent` inside ADK `App(name="cairn")` with `ReflectAndRetryToolPlugin(max_retries=2)` and `CairnTelemetryPlugin` (`BasePlugin`). Guardrail text screening and vision OCR analysis execute concurrently in `ParallelAgent` using disjoint session-state keys reconciled by `PreFlightBarrierAgent`.
- **Zero-cost local `BAAI/bge-m3` embeddings:** Quantized ONNX FastEmbed (`1024`-dim, L2-normalized) runs off the FastAPI event loop via `asyncio.to_thread()` with chunked batching (`16`), avoiding external embedding API cost and network jitter. *Trade-off: multi-replica backend scaling would duplicate ~1–2 GB ONNX model RAM per process unless moved to a shared embedding sidecar.*
- **Stateless turn hydration & idempotent schema sync:** `AdkChatRuntime` isolates each turn via `InMemorySessionService` (`StreamingMode.SSE`) and persists messages, citations, and `message_eval_traces` (including `search_tool_queries`) in PostgreSQL; `PersistenceService.ensure_schema()` applies `ADD COLUMN IF NOT EXISTS` at startup so existing Docker volumes upgrade without recreation.
- **Cascading Control Plane & `GeminiDecisionsClassifier`:** `RouterAgent` avoids burning generative tokens whenever possible: (1) turns with no documents or images short-circuit deterministically (`router_model="deterministic"`), (2) document/multimodal turns use Google ADK's zero-output-token `GeminiDecisionsClassifier` (`gemini-decision-2`, single prefill pass classifying `intent`, `needs_rewrite`, and `complexity`), skipping query rewriting unless history/pronouns need expansion, and (3) `SynthesisCoordinatorAgent` cascades `fast` queries to `openai/gpt-oss-20b` / `gemini-3.5-flash-lite` while reserving `openai/gpt-oss-120b` / `gemini-3.5-flash` for `frontier` multi-hop synthesis, charts, comparisons, and code — with automatic RPD cooldown failover across both providers. `LiveEvalService` similarly grades groundedness via zero-output-token `Score` classification first, escalating to generative JSON audit only if scores dip below `0.75`.
- **Security & resource boundaries:**
  - Bounded `64 KB` chunked upload reader rejects oversized files (`MAX_UPLOAD_SIZE_MB=25`) before buffering in RAM.
  - Prompt Guard 2 screens both typed user queries and extracted image OCR text against indirect prompt injection; synthesis prompts treat retrieved excerpts and OCR output strictly as untrusted data.
  - Optional static `Authorization: Bearer` middleware (enforced automatically when `APP_ENV=production`) and sliding-window per-IP rate limiting (`RATE_LIMIT_RPM=60`). *Trade-off: in-process rate buckets require Redis or an API gateway once scaling beyond one backend worker.*
  - Non-root Docker images (`appuser` UID `10001` backend, `nginxinc/nginx-unprivileged` UID `101` frontend), Nginx security headers, `expires -1` HTML revalidation (`Cache-Control: no-cache`) + `proxy_buffering off` for SSE, `127.0.0.1`-bound Postgres port, and `SET statement_timeout = 15000`.

---

## Model & Retrieval Matrix

| Stage | Groq Route (`llm_provider: "groq"`) | Gemini Route (`llm_provider: "gemini"`) |
| --- | --- | --- |
| **Prompt Guardrail** | `meta-llama/llama-prompt-guard-2-86m` | `meta-llama/llama-prompt-guard-2-86m` (optional if `GROQ_API_KEY` set) |
| **Speech-to-Text** | `whisper-large-v3-turbo` | `whisper-large-v3-turbo` |
| **Vision / OCR** | `qwen/qwen3.8-27b` | `gemini-3.5-flash` (fails over to `gemini-3.5-flash-lite`) |
| **Control Plane / Classification** | Deterministic gate + `gemini-decision-2` (with `gpt-oss-20b` fallback) | Deterministic gate + `gemini-decision-2` (with `gemini-3.5-flash-lite` fallback) |
| **Live Judge** | `gemini-decision-2` Score pass -> `gpt-oss-20b` if `< 0.75` | `gemini-decision-2` Score pass -> `gemini-3.5-flash-lite` if `< 0.75` |
| **Synthesis Cascade (`fast` / `frontier`)** | `openai/gpt-oss-20b` / `openai/gpt-oss-120b` via `LiteLlm` | `gemini-3.5-flash-lite` / `gemini-3.5-flash` via ADK `Gemini` |
| **Embeddings** | Local `BAAI/bge-m3` (`1024`-dim via `fastembed`) | Same |
| **Hybrid Search** | `hybrid_search_chunks()` (HNSW cosine + GIN `tsvector`, RRF `k=60`) | Same |

---

## API & SSE Contract

| Method & Endpoint | Purpose | Notes |
| --- | --- | --- |
| `GET /api/v1/health` | DB, `pgvector`, embedding & provider readiness | Exempt from bearer auth |
| `POST /api/v1/chat/stream` | Execute ADK pipeline & stream SSE events | Accepts `llm_provider: "groq" \| "gemini"`, `images`, `top_k` |
| `POST /api/v1/documents/ingest` | Parse PDF / text / image, chunk & embed locally | SHA-256 deduplicated globally or per `conversation_id` |
| `GET /api/v1/documents` | List paginated indexed documents | Includes global (`null`) + conversation-scoped docs |
| `DELETE /api/v1/documents/{document_id}` | Delete an indexed document & chunks | Cascading delete cleans stored vector/tsvector chunks |
| `GET / POST /api/v1/conversations` | List or create conversations | Paginated `limit` / `offset` |
| `GET / DELETE /api/v1/conversations/{conversation_id}` | Load message/eval trace history or delete chat | Cascading delete removes messages, citations & traces |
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
│   │   └── services/             # Groq, Gemini, FastEmbed, HybridSearch, Ingestion, Persistence, LiveEval
│   ├── tests/                    # Unit/route/ADK tests + live PostgreSQL/pgvector integration tests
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
│   ├── groq_judge.py             # Custom DeepEval LLM wrapper with JSON Schema enforcement
│   ├── report.py                 # CI gate checks & JSON/Markdown report generator
│   ├── run_evals.py              # End-to-end eval runner (EVAL_PROVIDER=groq|gemini)
│   └── test_eval_suite.py        # Dataset integrity & offline CI gate threshold tests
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
3. Open `http://localhost:3000` (API docs: `http://localhost:8000/docs`, health check: `http://localhost:8000/api/v1/health`).
4. Optional: upload [samples/bajaj_finserv_factsheet_Oct.pdf](samples/bajaj_finserv_factsheet_Oct.pdf) from the composer to test dense financial table & multi-hop `search_knowledge_base` retrieval with inline citations.

---

## Verification, ADK Dev UI & Automated Evals

- **Backend lint & unit suite** (uses `backend` dev dependencies):
  ```bash
  cd backend && ruff check app tests && pytest -v
  ```
- **Google ADK Developer Web UI** (inspect agent graph & runs via [backend/app/adk/agent.py](backend/app/adk/agent.py)):
  ```bash
  cd backend && adk web app
  ```
- **Live PostgreSQL + `pgvector` integration tests** (against running Postgres on `5433`):
  ```bash
  cd backend && RUN_PG_TESTS=1 pytest tests/test_postgres_integration.py -v
  ```
- **Offline eval dataset & CI gate tests** (uses `evals` dependencies from [evals/pyproject.toml](evals/pyproject.toml)):
  ```bash
  cd evals && pytest -v -m "not live_eval"
  ```
- **Live 20-case DeepEval CI gate** (from repo root using `evals` env; enforces Faithfulness >= `0.75`, Relevancy >= `0.75`, Context Precision >= `0.70`, Injection Block Rate = `1.00`, Mean TTFT <= `2500 ms`):
  ```bash
  python -m evals.run_evals
  ```
- **Frontend typecheck, build & Playwright E2E** (against `http://localhost:3000`):
  ```bash
  cd frontend && npm run build && npx playwright test
  ```
