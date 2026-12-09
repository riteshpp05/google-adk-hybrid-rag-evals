import type {
  AttachmentSummary,
  AudioTranscriptionResponse,
  ConversationDetail,
  ConversationSummary,
  DocumentIngestResponse,
  DocumentOut,
  HealthStatusResponse,
  ImageAttachmentIn,
  LlmProvider,
  SSEEventHandler,
} from "../types/api";

const API_BASE = (import.meta.env.VITE_API_BASE_URL ?? "").replace(/\/$/, "");

function apiUrl(path: string): string {
  return `${API_BASE}${path}`;
}

async function parseErrorMessage(res: Response): Promise<string> {
  try {
    const body = await res.json();
    if (body?.error?.message) return String(body.error.message);
    if (body?.detail) return String(body.detail);
  } catch {
    // ignore non-json error response
  }
  return `Request failed with status ${res.status}`;
}

export async function getHealth(): Promise<HealthStatusResponse> {
  const res = await fetch(apiUrl("/api/v1/health"));
  if (!res.ok) throw new Error(await parseErrorMessage(res));
  return res.json();
}

export async function listConversations(): Promise<ConversationSummary[]> {
  const res = await fetch(apiUrl("/api/v1/conversations"));
  if (!res.ok) throw new Error(await parseErrorMessage(res));
  return res.json();
}

export async function createConversation(title = "New Conversation"): Promise<ConversationSummary> {
  const res = await fetch(apiUrl("/api/v1/conversations"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ title }),
  });
  if (!res.ok) throw new Error(await parseErrorMessage(res));
  return res.json();
}

export async function getConversation(conversationId: string): Promise<ConversationDetail> {
  const res = await fetch(apiUrl(`/api/v1/conversations/${conversationId}`));
  if (!res.ok) throw new Error(await parseErrorMessage(res));
  return res.json();
}

export async function deleteConversation(conversationId: string): Promise<void> {
  const res = await fetch(apiUrl(`/api/v1/conversations/${conversationId}`), {
    method: "DELETE",
  });
  if (!res.ok) throw new Error(await parseErrorMessage(res));
}

export async function listDocuments(conversationId?: string | null): Promise<DocumentOut[]> {
  const query = conversationId ? `?conversation_id=${encodeURIComponent(conversationId)}` : "";
  const res = await fetch(apiUrl(`/api/v1/documents${query}`));
  if (!res.ok) throw new Error(await parseErrorMessage(res));
  const data = (await res.json()) as { documents: DocumentOut[] };
  return data.documents;
}

export async function ingestDocument(
  file: File,
  conversationId?: string | null
): Promise<DocumentIngestResponse> {
  const form = new FormData();
  form.append("file", file);
  if (conversationId) {
    form.append("conversation_id", conversationId);
  }
  const res = await fetch(apiUrl("/api/v1/documents/ingest"), {
    method: "POST",
    body: form,
  });
  if (!res.ok) throw new Error(await parseErrorMessage(res));
  return res.json();
}

export async function deleteDocument(documentId: string): Promise<void> {
  const res = await fetch(apiUrl(`/api/v1/documents/${documentId}`), {
    method: "DELETE",
  });
  if (!res.ok) throw new Error(await parseErrorMessage(res));
}

export async function transcribeAudio(
  audioBlob: Blob,
  filename = "voice-note.webm"
): Promise<AudioTranscriptionResponse> {
  const form = new FormData();
  form.append("file", audioBlob, filename);
  const res = await fetch(apiUrl("/api/v1/audio/transcribe"), {
    method: "POST",
    body: form,
  });
  if (!res.ok) throw new Error(await parseErrorMessage(res));
  return res.json();
}

export async function streamChat(
  params: {
    conversation_id: string | null;
    message: string;
    images: ImageAttachmentIn[];
    attachments: AttachmentSummary[];
    llm_provider?: LlmProvider;
  },
  handlers: SSEEventHandler,
  signal: AbortSignal
): Promise<void> {
  const res = await fetch(apiUrl("/api/v1/chat/stream"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
    signal,
  });

  if (!res.ok) {
    throw new Error(await parseErrorMessage(res));
  }
  if (!res.body) {
    throw new Error("Streaming response body is unavailable.");
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  const dispatchFrame = (rawFrame: string) => {
    const lines = rawFrame.split("\n");
    let eventName = "message";
    const dataLines: string[] = [];

    for (const line of lines) {
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trim());
      }
    }

    if (dataLines.length === 0) return;
    const payloadStr = dataLines.join("\n");
    let data: Record<string, unknown>;
    try {
      data = JSON.parse(payloadStr);
    } catch {
      return;
    }

    switch (eventName) {
      case "status":
        handlers.onStatus?.(data as Parameters<NonNullable<SSEEventHandler["onStatus"]>>[0]);
        break;
      case "guardrail":
        handlers.onGuardrail?.(data as Parameters<NonNullable<SSEEventHandler["onGuardrail"]>>[0]);
        break;
      case "routing":
        handlers.onRouting?.(data as Parameters<NonNullable<SSEEventHandler["onRouting"]>>[0]);
        break;
      case "retrieval":
        handlers.onRetrieval?.(data as Parameters<NonNullable<SSEEventHandler["onRetrieval"]>>[0]);
        break;
      case "citations":
        handlers.onCitations?.(data as Parameters<NonNullable<SSEEventHandler["onCitations"]>>[0]);
        break;
      case "token":
        handlers.onToken?.(data as Parameters<NonNullable<SSEEventHandler["onToken"]>>[0]);
        break;
      case "eval":
        handlers.onEval?.(data as Parameters<NonNullable<SSEEventHandler["onEval"]>>[0]);
        break;
      case "done":
        handlers.onDone?.(data as Parameters<NonNullable<SSEEventHandler["onDone"]>>[0]);
        break;
      case "error":
        handlers.onError?.(data as Parameters<NonNullable<SSEEventHandler["onError"]>>[0]);
        break;
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");

    let separatorIdx = buffer.indexOf("\n\n");
    while (separatorIdx !== -1) {
      const frame = buffer.slice(0, separatorIdx).trim();
      buffer = buffer.slice(separatorIdx + 2);
      if (frame) {
        dispatchFrame(frame);
      }
      separatorIdx = buffer.indexOf("\n\n");
    }
  }

  const trailing = buffer.trim();
  if (trailing) {
    dispatchFrame(trailing);
  }
}
