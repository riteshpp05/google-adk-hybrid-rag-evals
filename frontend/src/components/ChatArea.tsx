import { useEffect, useRef } from "react";
import type { ChatMessage, CitationItem } from "../types/api";
import { CairnMark } from "./CairnMark";
import { MessageBubble } from "./MessageBubble";

interface ChatAreaProps {
  messages: ChatMessage[];
  documentCount: number;
  isLoadingHistory: boolean;
  inspectedMessageId: string | null;
  onInspectMessage: (messageId: string) => void;
  onCitationClick: (citation: CitationItem, messageId: string) => void;
  onQuickPrompt: (prompt: string) => void;
}

const DEFAULT_PROMPTS = [
  "Summarize the core metrics and holdings across the indexed documents.",
  "Compare risk ratios, expense ratios, and benchmark indices in the factsheet.",
  "Run a direct question or drop an image to trace routing and TTFT.",
];

export function ChatArea({
  messages,
  documentCount,
  isLoadingHistory,
  inspectedMessageId,
  onInspectMessage,
  onCitationClick,
  onQuickPrompt,
}: ChatAreaProps) {
  const bottomRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages.length, messages[messages.length - 1]?.content]);

  if (isLoadingHistory) {
    return (
      <div className="flex flex-1 items-center justify-center text-xs text-zinc-400">
        Loading conversation...
      </div>
    );
  }

  if (messages.length === 0) {
    return (
      <div className="flex flex-1 flex-col items-center justify-center px-4 py-12">
        <div className="w-full max-w-lg text-center">
          <div className="mx-auto mb-5 flex h-10 w-10 items-center justify-center rounded-xl border border-zinc-200 bg-white shadow-2xs">
            <CairnMark className="h-5 w-5 text-zinc-900" />
          </div>

          <h1 className="text-xl font-semibold tracking-tight text-zinc-900">
            Cairn Workspace
          </h1>
          <p className="mt-1.5 text-sm text-zinc-500">
            {documentCount > 0
              ? `${documentCount} indexed source${documentCount === 1 ? "" : "s"} ready for cited Q&A, or attach images and voice below.`
              : "Upload PDFs or images, record voice, or start a traced session."}
          </p>

          <div className="mt-7 space-y-2 text-left">
            {DEFAULT_PROMPTS.map((prompt) => (
              <button
                key={prompt}
                type="button"
                onClick={() => onQuickPrompt(prompt)}
                className="block w-full rounded-xl border border-zinc-200/80 bg-white px-4 py-2.5 text-[13px] text-zinc-600 shadow-2xs transition hover:border-zinc-300 hover:text-zinc-950"
              >
                {prompt}
              </button>
            ))}
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="flex-1 overflow-y-auto px-4 py-7">
      <div className="mx-auto max-w-2xl space-y-7">
        {messages.map((msg) => (
          <MessageBubble
            key={msg.id}
            message={msg}
            isInspected={inspectedMessageId === msg.id}
            onInspect={onInspectMessage}
            onCitationClick={onCitationClick}
          />
        ))}
        <div ref={bottomRef} />
      </div>
    </div>
  );
}
