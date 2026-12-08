-- =============================================================================
-- Multimodal AI Chatbot + Hybrid RAG + Automated Evals Schema
-- PostgreSQL 16+ with pgvector (HNSW cosine similarity) & tsvector (GIN FTS)
-- =============================================================================

-- Enable required extensions
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- -----------------------------------------------------------------------------
-- Utility trigger: keep updated_at synchronized on row modification
-- -----------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION trigger_set_updated_at()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

-- -----------------------------------------------------------------------------
-- 1. Conversations (Persistent Chat Sessions)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS conversations (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    title       TEXT NOT NULL DEFAULT 'New Conversation',
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_conversations_updated_at
    ON conversations (updated_at DESC);

DROP TRIGGER IF EXISTS trg_conversations_updated_at ON conversations;
CREATE TRIGGER trg_conversations_updated_at
    BEFORE UPDATE ON conversations
    FOR EACH ROW
    EXECUTE FUNCTION trigger_set_updated_at();

-- -----------------------------------------------------------------------------
-- 2. Documents (Uploaded PDFs, Images, and Knowledge Base Assets)
--    conversation_id IS NULL => global knowledge-base document (available to all chats & evals)
--    conversation_id SET     => conversation-scoped attachment
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS documents (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    conversation_id UUID REFERENCES conversations(id) ON DELETE CASCADE,
    filename        TEXT NOT NULL,
    content_type    TEXT NOT NULL,
    file_size_bytes BIGINT NOT NULL CHECK (file_size_bytes >= 0),
    sha256_hash     CHAR(64) NOT NULL,
    page_count      INTEGER CHECK (page_count IS NULL OR page_count >= 1),
    status          TEXT NOT NULL DEFAULT 'processing'
                    CHECK (status IN ('processing', 'indexed', 'failed')),
    error_message   TEXT,
    metadata        JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Idempotent deduplication within global scope and within each conversation scope
CREATE UNIQUE INDEX IF NOT EXISTS uq_documents_global_sha256
    ON documents (sha256_hash)
    WHERE conversation_id IS NULL;

CREATE UNIQUE INDEX IF NOT EXISTS uq_documents_conv_sha256
    ON documents (conversation_id, sha256_hash)
    WHERE conversation_id IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_documents_scope
    ON documents (status, conversation_id, created_at DESC);

DROP TRIGGER IF EXISTS trg_documents_updated_at ON documents;
CREATE TRIGGER trg_documents_updated_at
    BEFORE UPDATE ON documents
    FOR EACH ROW
    EXECUTE FUNCTION trigger_set_updated_at();

-- -----------------------------------------------------------------------------
-- 3. Document Chunks (Hybrid Vector + Full-Text Search Index)
--    Embedding dimension 1024 corresponds to BAAI/bge-m3 via FastEmbed.
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS document_chunks (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL CHECK (chunk_index >= 0),
    page_number INTEGER CHECK (page_number IS NULL OR page_number >= 1),
    content     TEXT NOT NULL,
    token_count INTEGER NOT NULL DEFAULT 0 CHECK (token_count >= 0),
    embedding   VECTOR(1024) NOT NULL,
    tsv         TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
    metadata    JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_document_chunk_index UNIQUE (document_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_document_chunks_doc_id
    ON document_chunks (document_id);

-- GIN index for exact-keyword, identifier, and lexical search
CREATE INDEX IF NOT EXISTS idx_document_chunks_tsv_gin
    ON document_chunks USING GIN (tsv);

-- HNSW index for fast approximate nearest-neighbor cosine similarity search
CREATE INDEX IF NOT EXISTS idx_document_chunks_embedding_hnsw
    ON document_chunks USING HNSW (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- -----------------------------------------------------------------------------
-- 4. Messages (Persistent Conversation History with Multimodal Attachments & Citations)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS messages (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    conversation_id UUID NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role            TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system')),
    content         TEXT NOT NULL,
    attachments     JSONB NOT NULL DEFAULT '[]'::jsonb,
    citations       JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_messages_conversation_created
    ON messages (conversation_id, created_at ASC);

-- Bump parent conversation updated_at automatically when new messages arrive
CREATE OR REPLACE FUNCTION trigger_touch_conversation()
RETURNS TRIGGER AS $$
BEGIN
    UPDATE conversations
    SET updated_at = NOW()
    WHERE id = NEW.conversation_id;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_messages_touch_conversation ON messages;
CREATE TRIGGER trg_messages_touch_conversation
    AFTER INSERT ON messages
    FOR EACH ROW
    EXECUTE FUNCTION trigger_touch_conversation();

-- -----------------------------------------------------------------------------
-- 5. Message Eval & Architecture Inspector Traces
--    Persists routing, latency (TTFT), retrieved chunks, and live faithfulness
--    per assistant turn so the Inspector Drawer works across reloads.
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS message_eval_traces (
    id                 UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    message_id         UUID NOT NULL UNIQUE REFERENCES messages(id) ON DELETE CASCADE,
    request_id         UUID NOT NULL,
    active_model       TEXT NOT NULL,
    router_model       TEXT,
    routed_intent      TEXT NOT NULL,
    rewritten_query    TEXT,
    guardrail_score    DOUBLE PRECISION CHECK (
                           guardrail_score IS NULL
                           OR (guardrail_score >= 0.0 AND guardrail_score <= 1.0)
                       ),
    guardrail_flagged  BOOLEAN NOT NULL DEFAULT FALSE,
    ttft_ms            DOUBLE PRECISION CHECK (ttft_ms IS NULL OR ttft_ms >= 0.0),
    total_latency_ms   DOUBLE PRECISION CHECK (total_latency_ms IS NULL OR total_latency_ms >= 0.0),
    stage_timings_ms   JSONB NOT NULL DEFAULT '{}'::jsonb,
    retrieved_chunks   JSONB NOT NULL DEFAULT '[]'::jsonb,
    faithfulness_score DOUBLE PRECISION CHECK (
                           faithfulness_score IS NULL
                           OR (faithfulness_score >= 0.0 AND faithfulness_score <= 1.0)
                       ),
    faithfulness_reason TEXT,
    token_usage        JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_message_eval_traces_created
    ON message_eval_traces (created_at DESC);

-- -----------------------------------------------------------------------------
-- 6. Hybrid Search Function: Reciprocal Rank Fusion (RRF)
--    Combines pgvector cosine similarity and PostgreSQL tsvector lexical search.
--    Scope predicates are pushed inside both CTEs to preserve top-N ranking.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION hybrid_search_chunks(
    p_query_text      TEXT,
    p_query_embedding VECTOR(1024),
    p_conversation_id UUID DEFAULT NULL,
    p_top_k           INTEGER DEFAULT 6,
    p_rrf_k           INTEGER DEFAULT 60,
    p_candidate_limit INTEGER DEFAULT 30
)
RETURNS TABLE (
    chunk_id          UUID,
    document_id       UUID,
    filename          TEXT,
    page_number       INTEGER,
    chunk_index       INTEGER,
    content           TEXT,
    metadata          JSONB,
    vector_similarity DOUBLE PRECISION,
    vector_rank       BIGINT,
    fts_score         DOUBLE PRECISION,
    fts_rank          BIGINT,
    rrf_score         DOUBLE PRECISION
)
LANGUAGE sql
STABLE
AS $$
    WITH query_ctx AS (
        SELECT
            NULLIF(TRIM(COALESCE(p_query_text, '')), '') AS clean_text,
            websearch_to_tsquery('english', COALESCE(p_query_text, '')) AS ts_query
    ),
    vector_candidates AS (
        SELECT
            c.id AS chunk_id,
            (1.0 - (c.embedding <=> p_query_embedding))::DOUBLE PRECISION AS vector_similarity,
            ROW_NUMBER() OVER (
                ORDER BY c.embedding <=> p_query_embedding ASC, c.id
            ) AS vector_rank
        FROM document_chunks c
        JOIN documents d ON d.id = c.document_id
        WHERE d.status = 'indexed'
          AND (d.conversation_id IS NULL OR d.conversation_id = p_conversation_id)
        ORDER BY c.embedding <=> p_query_embedding ASC, c.id
        LIMIT GREATEST(p_candidate_limit, p_top_k)
    ),
    fts_candidates AS (
        SELECT
            c.id AS chunk_id,
            ts_rank_cd(c.tsv, q.ts_query)::DOUBLE PRECISION AS fts_score,
            ROW_NUMBER() OVER (
                ORDER BY ts_rank_cd(c.tsv, q.ts_query) DESC, c.id
            ) AS fts_rank
        FROM document_chunks c
        JOIN documents d ON d.id = c.document_id
        CROSS JOIN query_ctx q
        WHERE q.clean_text IS NOT NULL
          AND d.status = 'indexed'
          AND (d.conversation_id IS NULL OR d.conversation_id = p_conversation_id)
          AND c.tsv @@ q.ts_query
        ORDER BY ts_rank_cd(c.tsv, q.ts_query) DESC, c.id
        LIMIT GREATEST(p_candidate_limit, p_top_k)
    ),
    fused AS (
        SELECT
            COALESCE(v.chunk_id, f.chunk_id) AS chunk_id,
            v.vector_similarity,
            v.vector_rank,
            f.fts_score,
            f.fts_rank,
            (
                COALESCE(1.0 / (p_rrf_k + v.vector_rank)::DOUBLE PRECISION, 0.0)
                + COALESCE(1.0 / (p_rrf_k + f.fts_rank)::DOUBLE PRECISION, 0.0)
            ) AS rrf_score
        FROM vector_candidates v
        FULL OUTER JOIN fts_candidates f ON v.chunk_id = f.chunk_id
    )
    SELECT
        c.id AS chunk_id,
        c.document_id,
        d.filename,
        c.page_number,
        c.chunk_index,
        c.content,
        c.metadata,
        fused.vector_similarity,
        fused.vector_rank,
        fused.fts_score,
        fused.fts_rank,
        fused.rrf_score
    FROM fused
    JOIN document_chunks c ON c.id = fused.chunk_id
    JOIN documents d ON d.id = c.document_id
    ORDER BY fused.rrf_score DESC, fused.vector_similarity DESC NULLS LAST
    LIMIT p_top_k;
$$;
