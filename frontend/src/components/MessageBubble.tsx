import { Activity, Check, Copy, FileText, ShieldAlert } from "lucide-react";
import { isValidElement, type ReactNode, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import type { ChatMessage, CitationItem } from "../types/api";
import { DataChartBlock, MermaidBlock, normalizeVisualMarkdown, parseChartSpec } from "./VisualBlocks";

interface MessageBubbleProps {
  message: ChatMessage;
  isInspected: boolean;
  onInspect: (messageId: string) => void;
  onCitationClick: (citation: CitationItem, messageId: string) => void;
}

/**
 * Converts [1], 【1】, and 【1†L1-L4】 citation references outside code spans
 * into markdown links (`#citation-1`) so ReactMarkdown renders clickable pills.
 */
function injectCitationLinks(text: string, citations: CitationItem[]): string {
  if (!citations.length || !text) return text;
  const validIndices = new Set(citations.map((c) => c.index));
  const segments = text.split(/(```[\s\S]*?```|`[^`]*`)/g);
  return segments
    .map((segment, i) => {
      if (i % 2 === 1) return segment;
      return segment.replace(/(?:\[(\d+)\]|【(\d+)(?:†[^】]*)?】)/g, (full, asciiNum, cjkNum) => {
        const num = Number(asciiNum || cjkNum);
        if (!validIndices.has(num)) return full;
        return `[[${num}]](#citation-${num})`;
      });
    })
    .join("");
}

const ADK_STAGES = [
  { key: "guardrail", label: "Guard" },
  { key: "routing", label: "Route" },
  { key: "retrieval", label: "Search" },
  { key: "generation", label: "Synthesize" },
] as const;

function resolveStageIndex(stage?: string | null): number {
  if (!stage) return 0;
  if (stage === "vision") return 0;
  const idx = ADK_STAGES.findIndex((s) => s.key === stage);
  return idx >= 0 ? idx : 0;
}

export function MessageBubble({
  message,
  isInspected,
  onInspect,
  onCitationClick,
}: MessageBubbleProps) {
  const [copied, setCopied] = useState(false);

  if (message.role === "user") {
    return (
      <div className="flex justify-end">
        <div className="max-w-xl rounded-2xl bg-zinc-100 px-4 py-2.5 text-[15px] leading-relaxed text-zinc-900">
          {message.attachments.length > 0 && (
            <div className="mb-2 flex flex-wrap gap-1.5">
              {message.attachments.map((att, idx) =>
                att.kind === "image" && att.preview_data_url ? (
                  <img
                    key={`${att.filename}-${idx}`}
                    src={att.preview_data_url}
                    alt={att.filename}
                    className="h-16 w-16 rounded-lg border border-zinc-200 object-cover"
                  />
                ) : (
                  <span
                    key={`${att.filename}-${idx}`}
                    className="inline-flex items-center gap-1.5 rounded-md border border-zinc-200 bg-white px-2 py-0.5 text-xs text-zinc-700"
                  >
                    <FileText className="h-3 w-3 text-zinc-400" strokeWidth={1.6} />
                    {att.filename}
                  </span>
                )
              )}
            </div>
          )}
          <div className="whitespace-pre-wrap">{message.content}</div>
        </div>
      </div>
    );
  }

  const citationMap = new Map(message.citations.map((c) => [c.index, c]));
  const normalizedContent = normalizeVisualMarkdown(message.content);
  const markdownText = injectCitationLinks(normalizedContent, message.citations);
  const trace = message.eval_trace;
  const isBlocked = trace?.guardrail_flagged;
  const stageIdx = resolveStageIndex(message.activeStage);
  const usedFailover =
    trace?.active_model === "gemini-3.5-flash-lite" &&
    trace?.router_model === "gemini-3.5-flash-lite";

  const handleCopy = async () => {
    if (!message.content) return;
    await navigator.clipboard.writeText(message.content);
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1600);
  };

  return (
    <div
      data-testid="assistant-message"
      className={`group transition ${
        isBlocked ? "rounded-2xl border border-rose-200 bg-rose-50/70 px-4 py-3.5" : "py-1"
      }`}
    >
      {/* Subtle Live ADK Stage Strip & Status (only shown during processing/blocked) */}
      {(message.statusText || isBlocked) && (
        <div className="mb-2 space-y-1.5">
          {message.isStreaming && !isBlocked && (
            <div className="flex items-center gap-1 font-mono text-[10px] text-zinc-400">
              {ADK_STAGES.map((stage, idx) => {
                const done = idx < stageIdx;
                const current = idx === stageIdx;
                return (
                  <span key={stage.key} className="inline-flex items-center gap-1">
                    {idx > 0 && <span className="text-zinc-300">/</span>}
                    <span
                      className={
                        current
                          ? "font-medium text-zinc-900"
                          : done
                            ? "text-zinc-500"
                            : "text-zinc-300"
                      }
                    >
                      {stage.label}
                    </span>
                  </span>
                );
              })}
            </div>
          )}
          <div className="flex items-center gap-2 text-xs text-zinc-500">
            {isBlocked ? (
              <>
                <ShieldAlert className="h-3.5 w-3.5 text-rose-600" strokeWidth={1.75} />
                <span className="font-medium text-rose-700">Blocked by Prompt Guard</span>
              </>
            ) : (
              <>
                <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-zinc-400" />
                <span>{message.statusText}</span>
              </>
            )}
          </div>
        </div>
      )}

      {/* Markdown Body */}
      <div className="markdown-body max-w-none">
        {message.content ? (
          <ReactMarkdown
            remarkPlugins={[remarkGfm]}
            components={{
              pre: ({ children }) => {
                if (isValidElement<{ className?: string; children?: ReactNode }>(children)) {
                  const className =
                    typeof children.props.className === "string" ? children.props.className : "";
                  const raw =
                    typeof children.props.children === "string"
                      ? children.props.children
                      : Array.isArray(children.props.children)
                        ? children.props.children.map((node) => String(node ?? "")).join("")
                        : "";
                  if (className.includes("language-mermaid")) {
                    return <MermaidBlock code={raw} isStreaming={message.isStreaming} />;
                  }
                  if (
                    className.includes("language-chart") ||
                    ((className.includes("language-json") || !className) &&
                      parseChartSpec(raw) !== null)
                  ) {
                    return <DataChartBlock rawJson={raw} isStreaming={message.isStreaming} />;
                  }
                }
                return <pre>{children}</pre>;
              },
              a: ({ href, children }) => {
                if (href?.startsWith("#citation-")) {
                  const idx = Number(href.replace("#citation-", ""));
                  const citation = citationMap.get(idx);
                  if (citation) {
                    return (
                      <button
                        type="button"
                        data-testid={`citation-pill-${idx}`}
                        onClick={() => onCitationClick(citation, message.id)}
                        className="mx-0.5 inline-flex -translate-y-[1px] items-center rounded border border-zinc-200 bg-zinc-100 px-1.5 py-0 font-mono text-[10px] font-medium text-zinc-700 transition hover:border-zinc-900 hover:bg-zinc-900 hover:text-white"
                        title={`${citation.filename}${citation.page_number ? ` (p.${citation.page_number})` : ""}`}
                      >
                        {idx}
                      </button>
                    );
                  }
                }
                return (
                  <a
                    href={href}
                    target="_blank"
                    rel="noreferrer"
                    className="underline decoration-zinc-300 underline-offset-2 hover:decoration-zinc-900"
                  >
                    {children}
                  </a>
                );
              },
            }}
          >
            {markdownText}
          </ReactMarkdown>
        ) : (
          <div className="flex items-center gap-1.5 py-2">
            <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-zinc-300" />
            <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-zinc-300 [animation-delay:150ms]" />
            <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-zinc-300 [animation-delay:300ms]" />
          </div>
        )}
        {message.isStreaming && message.content && (
          <span className="ml-1 inline-block h-4 w-1 animate-pulse rounded-full bg-zinc-900 align-middle" />
        )}
      </div>

      {/* Minimal Citations + Action Micro-Toolbar */}
      {!message.isStreaming && message.content && (
        <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap gap-1.5">
            {message.citations.map((c) => (
              <button
                key={c.chunk_id}
                type="button"
                onClick={() => onCitationClick(c, message.id)}
                className="inline-flex items-center gap-1 rounded-full border border-zinc-200/90 bg-white px-2.5 py-0.5 text-[11px] text-zinc-600 transition hover:border-zinc-300 hover:text-zinc-950"
              >
                <span className="font-mono font-medium text-zinc-400">{c.index}</span>
                <span className="max-w-[160px] truncate">{c.filename}</span>
                {c.page_number && <span className="text-zinc-400">p.{c.page_number}</span>}
              </button>
            ))}
          </div>

          <div className="flex items-center gap-1 opacity-70 transition group-hover:opacity-100">
            <button
              type="button"
              onClick={handleCopy}
              className="inline-flex items-center gap-1 rounded-md px-2 py-1 text-[11px] text-zinc-500 transition hover:bg-zinc-100 hover:text-zinc-900"
              title="Copy response"
            >
              {copied ? (
                <Check className="h-3 w-3 text-emerald-600" strokeWidth={1.75} />
              ) : (
                <Copy className="h-3 w-3" strokeWidth={1.6} />
              )}
              <span>{copied ? "Copied" : "Copy"}</span>
            </button>

            <button
              type="button"
              data-testid="inspect-message-btn"
              onClick={() => onInspect(message.id)}
              className={`inline-flex items-center gap-1 rounded-md px-2 py-1 text-[11px] transition ${
                isInspected
                  ? "bg-zinc-900 text-white"
                  : "text-zinc-500 hover:bg-zinc-100 hover:text-zinc-900"
              }`}
              title="Open Trace & Eval Inspector"
            >
              <Activity className="h-3 w-3" strokeWidth={1.6} />
              <span>Inspect</span>
              {usedFailover && (
                <span className="rounded bg-amber-100 px-1 py-px font-mono text-[9px] text-amber-800">
                  failover
                </span>
              )}
              {trace?.ttft_ms !== null && trace?.ttft_ms !== undefined && (
                <span className="font-mono text-[10px] opacity-75">
                  {Math.round(trace.ttft_ms)}ms
                </span>
              )}
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
