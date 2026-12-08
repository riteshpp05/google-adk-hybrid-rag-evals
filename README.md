# Nexus RAG — Multimodal AI Chatbot & Automated Evals Pipeline

Production-grade Multimodal AI Chatbot combining a minimal white enterprise React/TypeScript interface, an asynchronous **FastAPI + Google ADK (`google-adk` + `LiteLlm`)** multi-agent orchestration pipeline on **Groq LPU inference**, local **BAAI/bge-m3** embeddings via FastEmbed, **PostgreSQL + pgvector** Hybrid Search (HNSW cosine + `tsvector` GIN merged with Reciprocal Rank Fusion), and an automated **DeepEval** CI/CD evaluation suite.

## Architecture

- **Frontend (`frontend/`)**: React 18 + Vite + TypeScript + Tailwind CSS v4 (Minimal light aesthetic)
  - Drag-and-drop multimodal composer (PDF, PNG/JPEG/WEBP, TXT/MD/CSV/JSON) + browser `MediaRecorder` voice capture
  - Fetch SSE streaming client with `AbortController` and inline clickable `[1]` citation pills
  - Toggleable **Eval Inspector** drawer showing TTFT latency, stage timings, active routed model, Prompt Guard 2 score, retrieved RRF chunks, and live faithfulness score
- **Backend (`backend/`)**: FastAPI + Google ADK (`MultimodalRagOrchestrator`, `LlmAgent` + `LiteLlm`, `Runner`, `StreamingMode.SSE`, `before_model_callback`)
  - **Guardrail**: `meta-llama/llama-prompt-guard-2-86m` (sliding-window prompt-injection classifier)
  - **Speech-to-Text**: `whisper-large-v3-turbo` (`POST /api/v1/audio/transcribe`)
  - **Vision / Image Understanding**: `qwen/qwen3.8-27b`
  - **Intent Router, Query Rewriter & Live Faithfulness Scorer**: `openai/gpt-oss-20b`
  - **Primary Synthesis**: `openai/gpt-oss-120b`
  - **Embeddings**: Local `BAAI/bge-m3` (`1024` dims) via `fastembed` (zero API cost)
- **Database (`db/init.sql`)**: PostgreSQL 16 + `pgvector`
  - Persistent `conversations`, `messages`, `documents`, `document_chunks`, and `message_eval_traces`
  - `hybrid_search_chunks()` SQL function executing scoped vector HNSW + GIN `tsvector` Reciprocal Rank Fusion ($k=60$)
- **Automated Evals (`evals/`)**: DeepEval + Groq judge
  - 20-case `golden_dataset.json` (6 text, 10 RAG, 4 prompt-injection tests)
  - Evaluates Faithfulness, Answer Relevancy, Context Precision, Injection Block Rate, and TTFT
  - Outputs `evals/reports/eval_report.json` + `evals/reports/eval_report.md` and enforces CI/CD thresholds

## Quickstart (Docker Compose)

1. Copy the environment template and set your Groq API key:
   ```bash
   cp .env.example .env
   ```
2. Launch PostgreSQL (`pgvector`), FastAPI Backend, and React/Nginx Frontend:
   ```bash
   docker compose up -d --build
   ```
3. Open `http://localhost:3000` (API health check: `http://localhost:8000/api/v1/health`).

## Testing & Automated Evals

- **Backend Unit & Routing Tests**:
  ```bash
  cd backend && pytest -v
  ```
- **Eval Dataset & CI Gate Unit Tests**:
  ```bash
  cd evals && pytest -v -m "not live_eval"
  ```
- **Run Live 20-Case DeepEval CI Gate** (requires running stack + `GROQ_API_KEY`):
  ```bash
  python -m evals.run_evals
  ```
- **Playwright E2E Verification** (requires running stack at `http://localhost:3000` or `E2E_BASE_URL`):
  ```bash
  cd frontend && npm run test:e2e
  ```
