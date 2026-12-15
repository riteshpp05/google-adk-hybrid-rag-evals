import { Activity, Check, Clock, Copy, Cpu, Database, ShieldAlert, ShieldCheck, X } from "lucide-react";
import { useState } from "react";
import type { EvalTracePayload } from "../types/api";

const STAGE_META: Record<string, { label: string; color: string }> = {
  guardrail_ms: { label: "Guard", color: "bg-zinc-400" },
  vision_ms: { label: "Vision", color: "bg-sky-500" },
  router_ms: { label: "Router", color: "bg-indigo-500" },
  embedding_ms: { label: "Embed", color: "bg-teal-500" },
  retrieval_ms: { label: "Search", color: "bg-emerald-500" },
  agentic_search_ms: { label: "Tool Hop", color: "bg-cyan-500" },
  generation_ms: { label: "Generate", color: "bg-zinc-900" },
  live_eval_ms: { label: "Verify", color: "bg-amber-500" },
};

interface EvalInspectorDrawerProps {
  isOpen: boolean;
  trace: EvalTracePayload | null;
  highlightedChunkId: string | null;
  onClose: () => void;
}

export function EvalInspectorDrawer({
  isOpen,
  trace,
  highlightedChunkId,
  onClose,
}: EvalInspectorDrawerProps) {
  const [copiedTrace, setCopiedTrace] = useState(false);
  if (!isOpen) return null;

  const faithfulnessPct =
    trace?.faithfulness_score !== null && trace?.faithfulness_score !== undefined
      ? Math.round(trace.faithfulness_score * 100)
      : null;

  const stageEntries = trace ? Object.entries(trace.stage_timings_ms) : [];
  const totalStageMs = stageEntries.reduce((sum, [, ms]) => sum + Math.max(0, ms), 0);

  const handleCopyTrace = async () => {
    if (!trace) return;
    await navigator.clipboard.writeText(JSON.stringify(trace, null, 2));
    setCopiedTrace(true);
    window.setTimeout(() => setCopiedTrace(false), 1600);
  };

  return (
    <aside
      data-testid="eval-inspector-drawer"
      className="fixed inset-y-0 right-0 z-40 flex h-full w-96 max-w-full shrink-0 flex-col border-l border-zinc-200/80 bg-white shadow-xl md:static md:z-auto md:shadow-none"
    >
      {/* Header */}
      <div className="flex h-12 items-center justify-between border-b border-zinc-200/80 px-4">
        <div className="flex items-center gap-2">
          <Activity className="h-3.5 w-3.5 text-zinc-500" strokeWidth={1.75} />
          <h2 className="text-xs font-semibold tracking-tight text-zinc-900">
            Eval Inspector
          </h2>
        </div>
        <div className="flex items-center gap-1">
          {trace && (
            <button
              type="button"
              onClick={handleCopyTrace}
              className="inline-flex items-center gap-1 rounded-lg px-2 py-1 text-[11px] text-zinc-500 transition hover:bg-zinc-100 hover:text-zinc-900"
              title="Copy eval trace JSON"
            >
              {copiedTrace ? (
                <Check className="h-3 w-3 text-emerald-600" strokeWidth={1.75} />
              ) : (
                <Copy className="h-3 w-3" strokeWidth={1.6} />
              )}
              <span>{copiedTrace ? "Copied" : "JSON"}</span>
            </button>
          )}
          <button
            type="button"
            aria-label="Close inspector"
            onClick={onClose}
            className="rounded-lg p-1 text-zinc-400 transition hover:bg-zinc-100 hover:text-zinc-700"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
      </div>

      {!trace ? (
        <div className="flex flex-1 items-center justify-center p-6 text-center text-xs leading-relaxed text-zinc-400">
          Send a message or click Inspect on any response to view latency, routed model, retrieved chunks, and faithfulness.
        </div>
      ) : (
        <div className="flex-1 space-y-4 overflow-y-auto p-4 text-xs">
          {/* Latency KPI Grid */}
          <section className="grid grid-cols-2 gap-2.5">
            <div className="rounded-xl border border-zinc-200/80 bg-[#FAFAFA] p-3">
              <div className="flex items-center gap-1.5 text-[11px] text-zinc-500">
                <Clock className="h-3 w-3 text-zinc-400" strokeWidth={1.6} />
                TTFT
              </div>
              <div
                data-testid="inspector-ttft"
                className="mt-1 font-mono text-base font-semibold tabular-nums text-zinc-900"
              >
                {trace.ttft_ms !== null ? `${Math.round(trace.ttft_ms)} ms` : "—"}
              </div>
            </div>
            <div className="rounded-xl border border-zinc-200/80 bg-[#FAFAFA] p-3">
              <div className="flex items-center gap-1.5 text-[11px] text-zinc-500">
                <Clock className="h-3 w-3 text-zinc-400" strokeWidth={1.6} />
                Total
              </div>
              <div className="mt-1 font-mono text-base font-semibold tabular-nums text-zinc-900">
                {trace.total_latency_ms !== null
                  ? `${Math.round(trace.total_latency_ms)} ms`
                  : "—"}
              </div>
            </div>
          </section>

          {/* Active Model Routing */}
          <section className="space-y-2 rounded-xl border border-zinc-200/80 bg-[#FAFAFA] p-3">
            <div className="flex items-center justify-between">
              <span className="flex items-center gap-1.5 font-medium text-zinc-800">
                <Cpu className="h-3.5 w-3.5 text-zinc-500" strokeWidth={1.6} />
                Routing
              </span>
              <span className="rounded-md border border-zinc-200 bg-white px-1.5 py-0.5 font-mono text-[10px] text-zinc-700">
                {trace.routed_intent}
              </span>
            </div>
            <div className="space-y-1.5 pt-0.5">
              <div className="flex items-center justify-between text-[11px]">
                <span className="text-zinc-500">Active Model</span>
                <span
                  data-testid="inspector-active-model"
                  className="font-mono font-medium text-zinc-900"
                >
                  {trace.active_model}
                </span>
              </div>
              {trace.router_model && (
                <div className="flex items-center justify-between text-[11px]">
                  <span className="text-zinc-500">Router</span>
                  <span className="font-mono text-zinc-600">{trace.router_model}</span>
                </div>
              )}
              {trace.rewritten_query && (
                <div className="mt-2 rounded-lg border border-zinc-200/80 bg-white p-2">
                  <div className="text-[10px] font-medium uppercase tracking-wider text-zinc-400">
                    Rewritten Query
                  </div>
                  <div className="mt-0.5 text-[11px] text-zinc-700">{trace.rewritten_query}</div>
                </div>
              )}
              {(trace.search_tool_queries?.length ?? 0) > 0 && (
                <div
                  data-testid="inspector-tool-queries"
                  className="mt-2 rounded-lg border border-zinc-200/80 bg-white p-2"
                >
                  <div className="text-[10px] font-medium uppercase tracking-wider text-zinc-400">
                    Agentic Tool Hops ({trace.search_tool_queries?.length ?? 0})
                  </div>
                  <div className="mt-1 flex flex-col gap-1">
                    {trace.search_tool_queries?.map((query, idx) => (
                      <div
                        key={`${idx}-${query}`}
                        className="rounded border border-zinc-100 bg-[#FAFAFA] px-2 py-1 font-mono text-[11px] text-zinc-700"
                      >
                        {idx + 1}. {query}
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          </section>

          {/* Guardrail Status */}
          <section className="rounded-xl border border-zinc-200/80 bg-[#FAFAFA] p-3">
            <div className="flex items-center justify-between">
              <span className="flex items-center gap-1.5 font-medium text-zinc-800">
                {trace.guardrail_flagged ? (
                  <ShieldAlert className="h-3.5 w-3.5 text-rose-600" strokeWidth={1.75} />
                ) : (
                  <ShieldCheck className="h-3.5 w-3.5 text-emerald-600" strokeWidth={1.75} />
                )}
                Prompt Guard
              </span>
              <span
                className={`rounded-md border px-1.5 py-0.5 font-mono text-[10px] tabular-nums ${
                  trace.guardrail_flagged
                    ? "border-rose-200 bg-rose-50 text-rose-700"
                    : "border-emerald-200 bg-emerald-50 text-emerald-700"
                }`}
              >
                {trace.guardrail_flagged ? "BLOCKED" : "SAFE"}
                {trace.guardrail_score !== null ? ` · ${trace.guardrail_score.toFixed(3)}` : ""}
              </span>
            </div>
          </section>

          {/* Live Faithfulness Score */}
          <section className="space-y-2 rounded-xl border border-zinc-200/80 bg-[#FAFAFA] p-3">
            <div className="flex items-center justify-between">
              <span className="font-medium text-zinc-800">Faithfulness</span>
              <span
                data-testid="inspector-faithfulness"
                className={`font-mono text-sm font-semibold tabular-nums ${
                  faithfulnessPct === null
                    ? "text-zinc-400"
                    : faithfulnessPct >= 75
                      ? "text-emerald-700"
                      : faithfulnessPct >= 50
                        ? "text-amber-700"
                        : "text-rose-700"
                }`}
              >
                {faithfulnessPct !== null ? `${faithfulnessPct}%` : "N/A"}
              </span>
            </div>
            {faithfulnessPct !== null && (
              <div className="h-1.5 w-full overflow-hidden rounded-full bg-zinc-200">
                <div
                  className={`h-full transition-all ${
                    faithfulnessPct >= 75
                      ? "bg-emerald-600"
                      : faithfulnessPct >= 50
                        ? "bg-amber-500"
                        : "bg-rose-600"
                  }`}
                  style={{ width: `${faithfulnessPct}%` }}
                />
              </div>
            )}
            {trace.faithfulness_reason && (
              <p className="text-[11px] leading-relaxed text-zinc-500">
                {trace.faithfulness_reason}
              </p>
            )}
          </section>

          {/* Stage Timings & Proportional Waterfall */}
          {stageEntries.length > 0 && (
            <section className="space-y-2.5 rounded-xl border border-zinc-200/80 bg-[#FAFAFA] p-3">
              <div className="flex items-center justify-between">
                <span className="font-medium text-zinc-800">Stage Timings</span>
                <span className="font-mono text-[10px] tabular-nums text-zinc-400">
                  {Math.round(totalStageMs)} ms summed
                </span>
              </div>

              {totalStageMs > 0 && (
                <div className="flex h-1.5 w-full overflow-hidden rounded-full bg-zinc-200">
                  {stageEntries.map(([stage, ms]) => {
                    const widthPct = Math.max(2, (ms / totalStageMs) * 100);
                    const meta = STAGE_META[stage] ?? { label: stage, color: "bg-zinc-500" };
                    return (
                      <div
                        key={stage}
                        className={`${meta.color} h-full border-r border-white/60 last:border-r-0`}
                        style={{ width: `${widthPct}%` }}
                        title={`${meta.label}: ${ms.toFixed(1)} ms`}
                      />
                    );
                  })}
                </div>
              )}

              <div className="space-y-1">
                {stageEntries.map(([stage, ms]) => {
                  const meta = STAGE_META[stage] ?? { label: stage, color: "bg-zinc-500" };
                  return (
                    <div key={stage} className="flex items-center justify-between text-[11px]">
                      <span className="flex items-center gap-1.5 font-mono text-zinc-500">
                        <span className={`h-1.5 w-1.5 rounded-full ${meta.color}`} />
                        {meta.label}
                      </span>
                      <span className="font-mono tabular-nums text-zinc-800">
                        {ms.toFixed(1)} ms
                      </span>
                    </div>
                  );
                })}
              </div>
            </section>
          )}

          {/* Token Footprint */}
          {(trace.token_usage.total_tokens ?? 0) > 0 && (
            <section className="space-y-1.5 rounded-xl border border-zinc-200/80 bg-[#FAFAFA] p-3">
              <div className="font-medium text-zinc-800">Tokens</div>
              <div className="grid grid-cols-3 gap-2 text-center">
                <div className="rounded-lg border border-zinc-200/70 bg-white py-1.5">
                  <div className="text-[10px] text-zinc-400">Prompt</div>
                  <div className="font-mono text-[11px] font-medium tabular-nums text-zinc-800">
                    {trace.token_usage.prompt_tokens ?? 0}
                  </div>
                </div>
                <div className="rounded-lg border border-zinc-200/70 bg-white py-1.5">
                  <div className="text-[10px] text-zinc-400">Output</div>
                  <div className="font-mono text-[11px] font-medium tabular-nums text-zinc-800">
                    {trace.token_usage.completion_tokens ?? 0}
                  </div>
                </div>
                <div className="rounded-lg border border-zinc-200/70 bg-white py-1.5">
                  <div className="text-[10px] text-zinc-400">Total</div>
                  <div className="font-mono text-[11px] font-medium tabular-nums text-zinc-900">
                    {trace.token_usage.total_tokens ?? 0}
                  </div>
                </div>
              </div>
            </section>
          )}

          {/* Retrieved Chunks */}
          <section className="space-y-2">
            <div className="flex items-center justify-between">
              <span className="flex items-center gap-1.5 font-medium text-zinc-800">
                <Database className="h-3.5 w-3.5 text-zinc-500" strokeWidth={1.6} />
                Chunks ({trace.retrieved_chunks.length})
              </span>
              <span className="font-mono text-[10px] text-zinc-400">Hybrid RRF</span>
            </div>
            {trace.retrieved_chunks.length === 0 ? (
              <div className="rounded-xl border border-zinc-200/80 bg-[#FAFAFA] p-3 text-[11px] text-zinc-400">
                No retrieval chunks used.
              </div>
            ) : (
              <div className="space-y-2">
                {trace.retrieved_chunks.map((chunk) => {
                  const isHighlighted = highlightedChunkId === chunk.chunk_id;
                  return (
                    <div
                      key={chunk.chunk_id}
                      data-testid={`inspector-chunk-${chunk.index}`}
                      className={`rounded-xl border p-3 transition ${
                        isHighlighted
                          ? "border-zinc-900 bg-white ring-1 ring-zinc-900/10"
                          : "border-zinc-200/80 bg-[#FAFAFA]"
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <div className="flex min-w-0 items-center gap-1.5">
                          <span className="rounded bg-zinc-200/70 px-1.5 py-0.5 font-mono text-[10px] font-medium text-zinc-800">
                            {chunk.index}
                          </span>
                          <span className="truncate font-medium text-zinc-800">
                            {chunk.filename}
                          </span>
                          {chunk.page_number && (
                            <span className="text-[10px] text-zinc-400">p.{chunk.page_number}</span>
                          )}
                        </div>
                        <span className="shrink-0 font-mono text-[10px] tabular-nums text-zinc-500">
                          {chunk.rrf_score.toFixed(4)}
                        </span>
                      </div>

                      <div className="mt-1.5 flex gap-2.5 font-mono text-[10px] tabular-nums text-zinc-400">
                        <span>
                          cos{" "}
                          {chunk.vector_similarity !== null
                            ? chunk.vector_similarity.toFixed(3)
                            : "—"}
                        </span>
                        <span>
                          fts {chunk.fts_score !== null ? chunk.fts_score.toFixed(3) : "—"}
                        </span>
                      </div>

                      <p className="mt-2 line-clamp-4 text-[11px] leading-relaxed text-zinc-600">
                        {chunk.content}
                      </p>
                    </div>
                  );
                })}
              </div>
            )}
          </section>
        </div>
      )}
    </aside>
  );
}
