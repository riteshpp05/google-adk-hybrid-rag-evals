# Cairn

[![CI](https://github.com/riteshpp05/google-adk-hybrid-rag-evals/actions/workflows/ci.yml/badge.svg)](https://github.com/riteshpp05/google-adk-hybrid-rag-evals/actions/workflows/ci.yml)

**Cairn** is a multi-agent hybrid RAG workbench built on **Google ADK (`google-adk`)**, dual inference routing (**Groq LPU** + **Google Gemini** with automatic failover), local **BAAI/bge-m3** embeddings, **PostgreSQL + pgvector** Reciprocal Rank Fusion retrieval, live per-turn faithfulness scoring, and an automated **DeepEval** CI gate.

## Problem & Design

Most RAG demos fail in two predictable ways: they blend dense vector similarity and keyword matches poorly (missing exact SKUs, clause numbers, or financial tickers), and they leave the user guessing which model ran, which chunks supported the answer, and how long each stage took.

Cairn separates retrieval, safety, routing, synthesis, and evaluation into explicit Google ADK agents backed by structured SSE telemetry:

```mermaid
flowchart LR
    U["User Turn (Text, PDF, Image, Voice)"] --> G["GuardrailAgent (Prompt Guard 2)"]
    G -->|flagged| B["BlockedResponseAgent"]
    G -->|safe| V["VisionAnalysisAgent (Qwen Vision or Gemini Vision)"]
    V --> R["RouterAgent (gpt-oss-20b or gemini-3.5-flash-lite)"]
    R -->|rag_qa / vision_qa| H["HybridRetrievalAgent (bge-m3 + pgvector HNSW & GIN tsvector RRF, k=60)"]
    R -->|direct_chat| S
    H --> S["ADK LlmAgent Synthesis (Groq gpt-oss-120b OR Gemini 3.5 Flash -> Flash-Lite failover)"]
    S --> E["LiveEvalAgent (Faithfulness Grader & Stage Latency Trace)"]
```

## Model & Retrieval Matrix

| Stage | Groq Route (`llm_provider: "groq"`) | Gemini Route (`llm_provider: "gemini"`) |
| --- | --- | --- |
| Prompt Guardrail | `meta-llama/llama-prompt-guard-2-86m` | `meta-llama/llama-prompt-guard-2-86m` (optional when `GROQ_API_KEY` set) |
| Speech-to-Text | `whisper-large-v3-turbo` | `whisper-large-v3-turbo` |
| Vision / OCR | `qwen/qwen3.8-27b` | `gemini-3.5-flash` (fails over to `gemini-3.5-flash-lite`) |
| Router & Live Faithfulness | `openai/gpt-oss-20b` | `gemini-3.5-flash-lite` |
| Synthesis | `openai/gpt-oss-120b` via `LiteLlm` | `gemini-3.5-flash` via ADK `Gemini` (fails over to `gemini-3.5-flash-lite`) |
| Embeddings | Local `BAAI/bge-m3` (`1024`-dim via `fastembed`) | Local `BAAI/bge-m3` (`1024`-dim via `fastembed`) |
| Hybrid Search | `hybrid_search_chunks()` (HNSW cosine + GIN `tsvector`, RRF `k=60`, top `6`) | Same |

## Repository Layout

- `backend/`: FastAPI service, Google ADK agent pipeline (`app/adk/`), hybrid `pgvector` search, SHA-256 deduplicated ingestion, Groq & Gemini clients, and pytest unit suite.
- `frontend/`: Light monochrome React 18 + TypeScript + Tailwind v4 workspace with live ADK stage stepper, `Groq` / `Gemini` provider switcher, inline `[1]` citation modal, and collapsible trace inspector (`EvalInspectorDrawer`).
- `db/init.sql`: PostgreSQL 16 + `pgvector` schema (`conversations`, `messages`, `documents`, `document_chunks`, `message_eval_traces`) and `hybrid_search_chunks()`.
- `evals/`: 20-case golden dataset (`6` text, `10` RAG, `4` injection), DeepEval + custom judge runner, and JSON/Markdown threshold gate reports.

## Quickstart (Docker Compose)

1. Copy the environment template and add your API keys:
   ```bash
   cp .env.example .env
   ```
   Set `GROQ_API_KEY` and/or `GEMINI_API_KEY`. PostgreSQL exposes host port `5433` by default (`POSTGRES_HOST_PORT=5433`).
2. Start PostgreSQL (`pgvector`), FastAPI backend, and Nginx/React frontend:
   ```bash
   docker compose up -d --build --wait
   ```
3. Open `http://localhost:3000` (backend health endpoint: `http://localhost:8000/api/v1/health`).

## Verification & Evals

- **Backend unit suite & lint:**
  ```bash
  cd backend && pytest -v && ruff check app tests
  ```
- **Eval structure & CI gate tests (offline):**
  ```bash
  cd evals && pytest -v -m "not live_eval"
  ```
- **Live 20-case DeepEval run (requires running stack + API key):**
  ```bash
  python -m evals.run_evals
  ```
- **Frontend build & Playwright E2E:**
  ```bash
  cd frontend && npm run build && npx playwright test
  ```
