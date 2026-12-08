# Nexus RAG Architecture Specification (Document ID: ARCH-2026-01)

## 1. Inference & Model Routing Matrix
Nexus RAG executes an asynchronous Google ADK multi-agent orchestration pipeline backed by Groq LPU inference:
- **Primary Reasoning Model (`openai/gpt-oss-120b`)**: Handles deep synthesis, multi-step reasoning, and citation-grounded RAG responses. Context window is 131,072 tokens.
- **Fast Intent Router & Query Rewriter (`openai/gpt-oss-20b`)**: Classifies every turn into `rag_qa`, `vision_qa`, or `direct_chat`, rewrites ambiguous pronouns into standalone search queries, and scores live answer faithfulness.
- **Vision / Multimodal Model (`qwen/qwen3.8-27b`)**: Extracts OCR text, chart metrics, and architectural layout from PNG, JPEG, and WEBP attachments.
- **Speech-to-Text (`whisper-large-v3-turbo`)**: Transcribes browser WebM/WAV/MP3 voice recordings before routing.
- **Prompt Security Guardrail (`meta-llama/llama-prompt-guard-2-86m`)**: Scores prompts across overlapping 1,500-character segments. Any score >= `0.50` triggers immediate blocking before downstream LLMs execute.

## 2. Embeddings & Hybrid Retrieval (pgvector RRF)
- Embeddings are computed locally at zero API cost using `BAAI/bge-m3` via `fastembed` (`1024` dense dimensions, L2-normalized).
- PostgreSQL 16 with `pgvector` stores `document_chunks` using an HNSW index (`vector_cosine_ops`, `m=16`, `ef_construction=64`) alongside a generated `tsvector` column indexed with GIN.
- `hybrid_search_chunks()` fetches top `30` candidates from vector cosine search and top `30` from `websearch_to_tsquery` lexical search, then merges them via Reciprocal Rank Fusion (RRF) with smoothing constant `k = 60` and returns the top `6` chunks.
- Scope filtering (`d.conversation_id IS NULL OR d.conversation_id = p_conversation_id`) is applied inside both CTEs prior to fusion.

## 3. Streaming & Operational Error Codes
- Chat responses stream over Server-Sent Events (`POST /api/v1/chat/stream`) with Nginx `proxy_buffering off`.
- Operational SLAs & error identifiers:
  - `SLA-TTFT-1500MS`: Target Time-To-First-Token under 1,500 ms for primary reasoning turns.
  - `ERR-429-GROQ`: Upstream Groq rate-limit handled with exponential backoff up to 3 retries.
  - `ERR-413-SIZE`: Raised when an uploaded file exceeds the `25 MB` upload limit.
