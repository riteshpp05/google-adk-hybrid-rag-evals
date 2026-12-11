import { FileText, Plus, Trash2 } from "lucide-react";
import type { ConversationSummary, DocumentOut } from "../types/api";
import { CairnMark } from "./CairnMark";

interface SidebarProps {
  isOpen: boolean;
  conversations: ConversationSummary[];
  activeConversationId: string | null;
  documents: DocumentOut[];
  onSelectConversation: (id: string) => void;
  onNewConversation: () => void;
  onDeleteConversation: (id: string) => void;
  onDeleteDocument: (id: string) => void;
}

export function Sidebar({
  isOpen,
  conversations,
  activeConversationId,
  documents,
  onSelectConversation,
  onNewConversation,
  onDeleteConversation,
  onDeleteDocument,
}: SidebarProps) {
  if (!isOpen) return null;

  return (
    <aside className="fixed inset-y-0 left-0 z-40 flex h-full w-60 shrink-0 flex-col border-r border-zinc-200/80 bg-[#F9F9FB] shadow-xl md:static md:z-auto md:shadow-none">
      {/* Header */}
      <div className="flex h-12 items-center justify-between px-3.5">
        <div className="flex items-center gap-2">
          <CairnMark className="h-4 w-4 text-zinc-900" />
          <span className="text-[13px] font-semibold tracking-tight text-zinc-900">Cairn</span>
        </div>
        <button
          type="button"
          data-testid="new-chat-btn"
          onClick={onNewConversation}
          className="inline-flex items-center gap-1 rounded-lg border border-zinc-200 bg-white px-2.5 py-1 text-xs font-medium text-zinc-700 shadow-2xs transition hover:border-zinc-300 hover:text-zinc-950"
        >
          <Plus className="h-3.5 w-3.5" strokeWidth={1.75} />
          New
        </button>
      </div>

      {/* Scrollable Lists */}
      <div className="flex-1 overflow-y-auto px-2 py-2">
        <div className="mb-1.5 px-2 text-[11px] font-medium text-zinc-400">Chats</div>

        {conversations.length === 0 ? (
          <p className="px-2 py-2 text-xs text-zinc-400">No conversations yet</p>
        ) : (
          <ul className="space-y-0.5">
            {conversations.map((conv) => {
              const active = conv.id === activeConversationId;
              return (
                <li key={conv.id} className="group relative flex items-center">
                  <button
                    type="button"
                    onClick={() => onSelectConversation(conv.id)}
                    className={`w-full truncate rounded-lg px-2.5 py-1.5 pr-7 text-left text-[13px] transition ${
                      active
                        ? "bg-white font-medium text-zinc-950 shadow-2xs ring-1 ring-zinc-200/80"
                        : "text-zinc-600 hover:bg-zinc-200/50 hover:text-zinc-900"
                    }`}
                  >
                    {conv.title}
                  </button>
                  <button
                    type="button"
                    aria-label="Delete conversation"
                    onClick={(e) => {
                      e.stopPropagation();
                      onDeleteConversation(conv.id);
                    }}
                    className="absolute right-1.5 hidden rounded p-1 text-zinc-400 hover:text-rose-600 group-hover:block"
                  >
                    <Trash2 className="h-3 w-3" strokeWidth={1.75} />
                  </button>
                </li>
              );
            })}
          </ul>
        )}

        {/* Indexed Files */}
        {documents.length > 0 && (
          <div className="mt-6">
            <div className="mb-1.5 px-2 text-[11px] font-medium text-zinc-400">
              Files ({documents.length})
            </div>
            <ul className="space-y-1">
              {documents.map((doc) => (
                <li
                  key={doc.id}
                  className="group flex items-center justify-between rounded-lg px-2.5 py-1.5 transition hover:bg-zinc-200/50"
                >
                  <div className="flex min-w-0 items-center gap-2">
                    <FileText className="h-3.5 w-3.5 shrink-0 text-zinc-400" strokeWidth={1.6} />
                    <div className="min-w-0">
                      <div className="truncate text-xs font-medium text-zinc-700">
                        {doc.filename}
                      </div>
                      <div className="flex items-center gap-1.5 font-mono text-[10px] text-zinc-400">
                        <span>
                          {doc.chunk_count} chunks{doc.page_count ? ` · ${doc.page_count}p` : ""}
                        </span>
                        <span className="rounded border border-zinc-200 bg-white px-1 py-px text-[9px] text-zinc-500">
                          {doc.conversation_id === null ? "shared" : "thread"}
                        </span>
                      </div>
                    </div>
                  </div>
                  <button
                    type="button"
                    aria-label={`Remove ${doc.filename}`}
                    onClick={() => onDeleteDocument(doc.id)}
                    className="hidden rounded p-1 text-zinc-400 hover:text-rose-600 group-hover:block"
                  >
                    <Trash2 className="h-3 w-3" strokeWidth={1.75} />
                  </button>
                </li>
              ))}
            </ul>
          </div>
        )}
      </div>
    </aside>
  );
}
