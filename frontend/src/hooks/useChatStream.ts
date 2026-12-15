import { useCallback, useRef, useState } from "react";
import { streamChat } from "../api/client";
import type {
  AttachmentSummary,
  ChatMessage,
  EvalTracePayload,
  ImageAttachmentIn,
  LlmProvider,
} from "../types/api";

interface SendMessageArgs {
  conversationId: string | null;
  message: string;
  images: ImageAttachmentIn[];
  attachments: AttachmentSummary[];
  llmProvider?: LlmProvider;
  onConversationCreated: (conversationId: string) => void;
  onComplete: (conversationId: string) => void;
}

export function useChatStream(
  setMessages: React.Dispatch<React.SetStateAction<ChatMessage[]>>,
  onSelectInspectedMessage: (messageId: string) => void
) {
  const [isStreaming, setIsStreaming] = useState(false);
  const [streamError, setStreamError] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const stopStream = useCallback(() => {
    abortRef.current?.abort();
    abortRef.current = null;
    setIsStreaming(false);
    setMessages((prev) =>
      prev.map((m) =>
        m.isStreaming ? { ...m, isStreaming: false, statusText: null, activeStage: null } : m
      )
    );
  }, [setMessages]);

  const sendMessage = useCallback(
    async ({
      conversationId,
      message,
      images,
      attachments,
      llmProvider,
      onConversationCreated,
      onComplete,
    }: SendMessageArgs) => {
      setStreamError(null);
      const tempUserId = `user-${Date.now()}`;
      const tempAssistantId = `assistant-${Date.now()}`;
      const nowIso = new Date().toISOString();

      const imageSummaries: AttachmentSummary[] = images.map((img) => ({
        kind: "image",
        filename: img.filename,
        mime_type: img.mime_type,
        preview_data_url: `data:${img.mime_type};base64,${img.data_base64}`,
      }));

      const userMsg: ChatMessage = {
        id: tempUserId,
        conversation_id: conversationId || "pending",
        role: "user",
        content: message,
        attachments: [...attachments, ...imageSummaries],
        citations: [],
        eval_trace: null,
        created_at: nowIso,
      };

      const initialTrace: EvalTracePayload = {
        request_id: "pending",
        active_model: "routing...",
        router_model: null,
        routed_intent: "pending",
        rewritten_query: null,
        guardrail_score: null,
        guardrail_flagged: false,
        ttft_ms: null,
        total_latency_ms: null,
        stage_timings_ms: {},
        retrieved_chunks: [],
        search_tool_queries: [],
        faithfulness_score: null,
        faithfulness_reason: null,
        token_usage: {},
      };

      const assistantMsg: ChatMessage = {
        id: tempAssistantId,
        conversation_id: conversationId || "pending",
        role: "assistant",
        content: "",
        attachments: [],
        citations: [],
        eval_trace: initialTrace,
        created_at: nowIso,
        isStreaming: true,
        statusText: "Initializing pipeline...",
        activeStage: "guardrail",
      };

      setMessages((prev) => [...prev, userMsg, assistantMsg]);
      onSelectInspectedMessage(tempAssistantId);
      setIsStreaming(true);

      const controller = new AbortController();
      abortRef.current = controller;

      let resolvedConvId = conversationId;
      let assistantStartedAt = performance.now();
      let clientTtftCaptured = false;

      const patchAssistant = (updater: (msg: ChatMessage) => ChatMessage) => {
        setMessages((prev) => prev.map((m) => (m.id === tempAssistantId ? updater(m) : m)));
      };

      try {
        await streamChat(
          {
            conversation_id: conversationId,
            message,
            images,
            attachments,
            llm_provider: llmProvider,
          },
          {
            onStatus: (data) => {
              if (!resolvedConvId && data.conversation_id) {
                resolvedConvId = data.conversation_id;
                onConversationCreated(data.conversation_id);
              }
              patchAssistant((m) => ({
                ...m,
                conversation_id: data.conversation_id || m.conversation_id,
                statusText: data.message,
                activeStage: data.stage,
              }));
            },
            onGuardrail: (data) => {
              patchAssistant((m) => ({
                ...m,
                eval_trace: {
                  ...(m.eval_trace ?? initialTrace),
                  guardrail_score: data.score,
                  guardrail_flagged: data.flagged,
                  stage_timings_ms: {
                    ...(m.eval_trace?.stage_timings_ms ?? {}),
                    guardrail_ms: data.latency_ms,
                  },
                },
              }));
            },
            onRouting: (data) => {
              assistantStartedAt = performance.now();
              patchAssistant((m) => ({
                ...m,
                eval_trace: {
                  ...(m.eval_trace ?? initialTrace),
                  routed_intent: data.intent,
                  active_model: data.active_model,
                  router_model: data.router_model,
                  rewritten_query: data.rewritten_query,
                  stage_timings_ms: {
                    ...(m.eval_trace?.stage_timings_ms ?? {}),
                    router_ms: data.latency_ms,
                  },
                },
              }));
            },
            onRetrieval: (data) => {
              patchAssistant((m) => ({
                ...m,
                eval_trace: {
                  ...(m.eval_trace ?? initialTrace),
                  retrieved_chunks: data.chunks,
                  search_tool_queries:
                    data.search_tool_queries ?? m.eval_trace?.search_tool_queries ?? [],
                  stage_timings_ms: {
                    ...(m.eval_trace?.stage_timings_ms ?? {}),
                    retrieval_ms: data.latency_ms,
                  },
                },
              }));
            },
            onCitations: (data) => {
              patchAssistant((m) => ({ ...m, citations: data.citations }));
            },
            onToken: (data) => {
              const clientTtft = !clientTtftCaptured
                ? Math.round((performance.now() - assistantStartedAt) * 10) / 10
                : undefined;
              if (!clientTtftCaptured) clientTtftCaptured = true;
              patchAssistant((m) => ({
                ...m,
                statusText: null,
                content: m.content + data.delta,
                eval_trace:
                  clientTtft !== undefined && m.eval_trace
                    ? { ...m.eval_trace, ttft_ms: m.eval_trace.ttft_ms ?? clientTtft }
                    : m.eval_trace,
              }));
            },
            onEval: (data) => {
              patchAssistant((m) => ({
                ...m,
                eval_trace: {
                  ...(m.eval_trace ?? initialTrace),
                  request_id: data.request_id,
                  ttft_ms: data.ttft_ms ?? m.eval_trace?.ttft_ms ?? null,
                  total_latency_ms: data.total_latency_ms,
                  faithfulness_score: data.faithfulness_score,
                  faithfulness_reason: data.faithfulness_reason,
                  stage_timings_ms: data.stage_timings_ms,
                  token_usage: data.token_usage,
                  search_tool_queries:
                    data.search_tool_queries ?? m.eval_trace?.search_tool_queries ?? [],
                },
              }));
            },
            onDone: (data) => {
              resolvedConvId = data.conversation_id;
              setMessages((prev) =>
                prev.map((m) => {
                  if (m.id === tempUserId) {
                    return { ...m, conversation_id: data.conversation_id };
                  }
                  if (m.id === tempAssistantId) {
                    return {
                      ...m,
                      id: data.message_id,
                      conversation_id: data.conversation_id,
                      citations: data.citations,
                      eval_trace: data.eval_trace,
                      isStreaming: false,
                      statusText: null,
                      activeStage: null,
                    };
                  }
                  return m;
                })
              );
              onSelectInspectedMessage(data.message_id);
              onComplete(data.conversation_id);
            },
            onError: (data) => {
              setStreamError(data.message);
              patchAssistant((m) => ({
                ...m,
                isStreaming: false,
                statusText: null,
                activeStage: null,
                content: m.content || `Error (${data.code}): ${data.message}`,
              }));
            },
          },
          controller.signal
        );
      } catch (err) {
        if ((err as Error).name !== "AbortError") {
          const msg = err instanceof Error ? err.message : "Streaming request failed.";
          setStreamError(msg);
          patchAssistant((m) => ({
            ...m,
            isStreaming: false,
            statusText: null,
            activeStage: null,
            content: m.content || `Error: ${msg}`,
          }));
        }
      } finally {
        setIsStreaming(false);
        abortRef.current = null;
      }
    },
    [onSelectInspectedMessage, setMessages]
  );

  return {
    isStreaming,
    streamError,
    sendMessage,
    stopStream,
  };
}
