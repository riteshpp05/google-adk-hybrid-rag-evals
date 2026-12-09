# Cairn Security & Compliance Policy (Document ID: SEC-2026-09)

## 1. Prompt Injection & Jailbreak Controls
- User prompts pass through `meta-llama/llama-prompt-guard-2-86m` prior to routing or retrieval when `GROQ_API_KEY` is configured.
- The blocking threshold is `0.5` (`PROMPT_GUARD_THRESHOLD=0.5`).
- Blocked requests return `routed_intent = "blocked_injection"` and never invoke `openai/gpt-oss-120b`, `qwen/qwen3.8-27b`, or Gemini synthesis models.

## 2. Data Retention & Persistence
- Conversation messages, inline citations, and `message_eval_traces` are persisted in PostgreSQL with cascade deletion when a conversation is removed (`ON DELETE CASCADE`).
- Audit logs and compliance evaluation traces are retained for **90 days** (`RETENTION-90D`).
- Document uploads are deduplicated via SHA-256 digest (`sha256_hash`) within global and per-conversation scopes.

## 3. Transport & Upload Boundaries
- Production deployments terminate TLS 1.3 at the ingress gateway.
- Maximum allowed attachment size per file is **25 MB** (`MAX_UPLOAD_SIZE_MB=25`).
- Supported upload formats are PDF, PNG, JPEG, WEBP, TXT, MD, CSV, and JSON.
- Image attachments larger than `1800px` on their longest edge are downscaled before multimodal inference.
