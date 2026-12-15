export type AttachmentKind = "image" | "pdf" | "text" | "audio";
export type LlmProvider = "groq" | "gemini";

export interface ImageAttachmentIn {
  filename: string;
  mime_type: "image/png" | "image/jpeg" | "image/webp";
  data_base64: string;
}

export interface AttachmentSummary {
  kind: AttachmentKind;
  filename: string;
  mime_type: string;
  document_id?: string | null;
  page_count?: number | null;
  preview_data_url?: string | null;
  transcript?: string | null;
}

export interface CitationItem {
  index: number;
  chunk_id: string;
  document_id: string;
  filename: string;
  page_number: number | null;
  chunk_index: number;
  excerpt: string;
  rrf_score: number;
  vector_similarity: number | null;
  fts_score: number | null;
}

export interface RetrievedChunkTelemetry {
  index: number;
  chunk_id: string;
  document_id: string;
  filename: string;
  page_number: number | null;
  chunk_index: number;
  content: string;
  vector_similarity: number | null;
  vector_rank: number | null;
  fts_score: number | null;
  fts_rank: number | null;
  rrf_score: number;
}

export interface EvalTracePayload {
  request_id: string;
  active_model: string;
  router_model: string | null;
  routed_intent: string;
  rewritten_query: string | null;
  guardrail_score: number | null;
  guardrail_flagged: boolean;
  ttft_ms: number | null;
  total_latency_ms: number | null;
  stage_timings_ms: Record<string, number>;
  retrieved_chunks: RetrievedChunkTelemetry[];
  search_tool_queries?: string[];
  faithfulness_score: number | null;
  faithfulness_reason: string | null;
  token_usage: Record<string, number>;
}

export interface ChatMessage {
  id: string;
  conversation_id: string;
  role: "user" | "assistant" | "system";
  content: string;
  attachments: AttachmentSummary[];
  citations: CitationItem[];
  eval_trace: EvalTracePayload | null;
  created_at: string;
  isStreaming?: boolean;
  statusText?: string | null;
  activeStage?: string | null;
}

export interface HealthStatusResponse {
  status: "ok" | "degraded";
  database_connected: boolean;
  pgvector_enabled: boolean;
  embedding_model: string;
  embedding_ready: boolean;
  models: Record<string, string>;
  providers: Record<string, boolean>;
  default_provider: string;
}

export interface ConversationSummary {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
  message_count: number;
}

export interface ConversationDetail {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
  messages: ChatMessage[];
}

export interface DocumentOut {
  id: string;
  conversation_id: string | null;
  filename: string;
  content_type: string;
  file_size_bytes: number;
  page_count: number | null;
  chunk_count: number;
  status: "processing" | "indexed" | "failed";
  error_message: string | null;
  metadata: Record<string, unknown>;
  created_at: string;
  updated_at: string;
}

export interface DocumentIngestResponse {
  document: DocumentOut;
  deduplicated: boolean;
  chunks_created: number;
  ingestion_latency_ms: number;
}

export interface AudioTranscriptionResponse {
  text: string;
  model: string;
  duration_ms: number;
}

export type SSEEventHandler = {
  onStatus?: (data: { stage: string; message: string; conversation_id: string }) => void;
  onGuardrail?: (data: { score: number; flagged: boolean; model: string; latency_ms: number }) => void;
  onRouting?: (data: {
    intent: string;
    active_model: string;
    router_model: string | null;
    rewritten_query: string | null;
    latency_ms: number;
  }) => void;
  onRetrieval?: (data: {
    chunks: RetrievedChunkTelemetry[];
    latency_ms: number;
    search_tool_queries?: string[];
  }) => void;
  onCitations?: (data: { citations: CitationItem[] }) => void;
  onToken?: (data: { delta: string }) => void;
  onEval?: (data: {
    request_id: string;
    ttft_ms: number | null;
    total_latency_ms: number;
    faithfulness_score: number | null;
    faithfulness_reason: string | null;
    stage_timings_ms: Record<string, number>;
    token_usage: Record<string, number>;
    search_tool_queries?: string[];
  }) => void;
  onDone?: (data: {
    conversation_id: string;
    message_id: string;
    citations: CitationItem[];
    eval_trace: EvalTracePayload;
  }) => void;
  onError?: (data: { code: string; message: string }) => void;
};
