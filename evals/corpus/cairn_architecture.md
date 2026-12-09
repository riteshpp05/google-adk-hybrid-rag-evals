# Cairn Architecture Specification (Document ID: ARCH-2026-01)

## 1. Inference & Multi-Provider Routing Matrix
Cairn runs an asynchronous Google ADK multi-agent orchestration pipeline supporting both Groq LPU inference (via `LiteLlm`) and native Google Gemini models:
- **Primary Synthesis (`openai/gpt-oss-120b` on Groq or `gemini-3.5-flash` on Gemini)**: Handles deep synthesis, multi-step reasoning, and citation-grounded RAG responses. Groq `openai/gpt-oss-120b` uses a 131,072-token context window; Gemini primary synthesis automatically fails over to `gemini-3.5-flash-lite` if `gemini-3.5-flash` returns a transient `503` or `429`.
- **Fast Intent Router, Query Rewriter & Live Faithfulness Judge (`openai/gpt-oss-20b` or `gemini-3.5-flash-lite`)**: Classifies every turn into `rag_qa`, `vision_qa`, or `direct_chat`, rewrites ambiguous follow-ups into standalone search queries, and scores answer faithfulness after generation.
- **Vision & OCR (`qwen/qwen3.8-27b` or `gemini-3.5-flash`)**: Extracts OCR text, chart values, and diagram structure from PNG, JPEG, and WEBP attachments.
- **Speech-to-Text (`whisper-large-v3-turbo`)**: Transcribes browser WebM, WAV, and MP3 voice recordings before routing (`POST /api/v1/audio/transcribe`).
- **Prompt Security Guardrail (`meta-llama/llama-prompt-guard-2-86m`)**: Scores prompts across overlapping 1,500-character segments. Any score >= `0.50` triggers immediate blocking before downstream LLMs execute.

## 2. Embeddings & Hybrid Retrieval (pgvector RRF)
- Embeddings are computed locally at zero API cost using `BAAI/bge-m3` via `fastembed` (`1024` dense dimensions, L2-normalized).
- PostgreSQL 16 with `pgvector` stores `document_chunks` using an HNSW index (`vector_cosine_ops`, `m=16`, `ef_construction=64`) alongside a generated `tsvector` column indexed with GIN.
- `hybrid_search_chunks()` fetches top `30` candidates from vector cosine search and top `30` from `websearch_to_tsquery` lexical search, merges them via Reciprocal Rank Fusion (RRF) with smoothing constant `k = 60`, and returns the top `6` chunks.
- Scope filtering (`d.conversation_id IS NULL OR d.conversation_id = p_conversation_id`) runs inside both CTEs prior to fusion.

## 3. Streaming & Operational Error Codes
- Chat responses stream over Server-Sent Events (`POST /api/v1/chat/stream`) with Nginx `proxy_buffering off`.
- Operational SLAs and error identifiers:
  - `SLA-TTFT-1500MS`: Target Time-To-First-Token under 1,500 ms for primary reasoning turns.
  - `ERR-429-GROQ`: Upstream Groq rate-limit handled with exponential backoff up to 3 retries.
  - `ERR-413-SIZE`: Raised when an uploaded file exceeds the `25 MB` upload limit.
