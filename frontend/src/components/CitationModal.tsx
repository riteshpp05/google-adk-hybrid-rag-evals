import { FileText, X } from "lucide-react";
import { useEffect, useRef } from "react";
import type { CitationItem } from "../types/api";

interface CitationModalProps {
  citation: CitationItem | null;
  onClose: () => void;
}

export function CitationModal({ citation, onClose }: CitationModalProps) {
  const closeBtnRef = useRef<HTMLButtonElement | null>(null);

  useEffect(() => {
    if (!citation) return;
    const prevFocus = document.activeElement as HTMLElement | null;
    closeBtnRef.current?.focus();
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => {
      window.removeEventListener("keydown", handleKeyDown);
      prevFocus?.focus?.();
    };
  }, [citation, onClose]);

  if (!citation) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-zinc-950/25 p-4 backdrop-blur-[2px]"
      onClick={onClose}
    >
      <div
        data-testid="citation-modal"
        role="dialog"
        aria-modal="true"
        aria-labelledby="citation-modal-title"
        className="w-full max-w-lg rounded-2xl border border-zinc-200 bg-white p-5 shadow-xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-start justify-between gap-3">
          <div className="flex items-center gap-2">
            <span className="rounded-md bg-zinc-100 px-1.5 py-0.5 font-mono text-[11px] font-medium text-zinc-700">
              [{citation.index}]
            </span>
            <FileText className="h-4 w-4 text-zinc-400" strokeWidth={1.6} />
            <h3 id="citation-modal-title" className="text-sm font-medium text-zinc-900">
              {citation.filename}
            </h3>
            {citation.page_number && (
              <span className="text-xs text-zinc-400">p.{citation.page_number}</span>
            )}
          </div>
          <button
            ref={closeBtnRef}
            type="button"
            aria-label="Close citation"
            onClick={onClose}
            className="rounded-lg p-1 text-zinc-400 transition hover:bg-zinc-100 hover:text-zinc-700"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="mt-3 flex flex-wrap gap-1.5 font-mono text-[11px] text-zinc-500">
          <span className="rounded-md border border-zinc-200 bg-zinc-50 px-2 py-0.5 tabular-nums">
            RRF {citation.rrf_score.toFixed(4)}
          </span>
          {citation.vector_similarity !== null && (
            <span className="rounded-md border border-zinc-200 bg-zinc-50 px-2 py-0.5 tabular-nums">
              Cosine {citation.vector_similarity.toFixed(3)}
            </span>
          )}
          {citation.fts_score !== null && (
            <span className="rounded-md border border-zinc-200 bg-zinc-50 px-2 py-0.5 tabular-nums">
              FTS {citation.fts_score.toFixed(3)}
            </span>
          )}
        </div>

        <div className="mt-4 max-h-64 overflow-y-auto whitespace-pre-wrap rounded-xl border border-zinc-200/80 bg-[#FAFAFA] p-3.5 text-[13px] leading-relaxed text-zinc-700">
          {citation.excerpt}
        </div>
      </div>
    </div>
  );
}
