import { Activity, PanelLeft } from "lucide-react";
import { useMemo, useState } from "react";
import { ChatArea } from "./components/ChatArea";
import { CitationModal } from "./components/CitationModal";
import { EvalInspectorDrawer } from "./components/EvalInspectorDrawer";
import { MultimodalComposer } from "./components/MultimodalComposer";
import { Sidebar } from "./components/Sidebar";
import { useChatStream } from "./hooks/useChatStream";
import { useConversations } from "./hooks/useConversations";
import type { CitationItem, LlmProvider } from "./types/api";

export function App() {
  const {
    conversations,
    activeConversationId,
    setActiveConversationId,
    messages,
    setMessages,
    documents,
    isLoadingHistory,
    refreshSidebar,
    selectConversation,
    startNewConversation,
    ensureActiveConversationId,
    removeConversation,
    removeDocument,
  } = useConversations();

  const [isSidebarOpen, setIsSidebarOpen] = useState(true);
  const [isInspectorOpen, setIsInspectorOpen] = useState(false);
  const [inspectedMessageId, setInspectedMessageId] = useState<string | null>(null);
  const [activeCitation, setActiveCitation] = useState<CitationItem | null>(null);
  const [highlightedChunkId, setHighlightedChunkId] = useState<string | null>(null);
  const [provider, setProvider] = useState<LlmProvider>("groq");

  const { isStreaming, sendMessage, stopStream } = useChatStream(
    setMessages,
    setInspectedMessageId
  );

  const activeTitle = useMemo(() => {
    if (!activeConversationId) return "New chat";
    return conversations.find((c) => c.id === activeConversationId)?.title || "Conversation";
  }, [activeConversationId, conversations]);

  const inspectedTrace = useMemo(() => {
    const assistantMessages = messages.filter((m) => m.role === "assistant");
    if (inspectedMessageId) {
      const selected = assistantMessages.find((m) => m.id === inspectedMessageId);
      if (selected?.eval_trace) return selected.eval_trace;
    }
    const last = assistantMessages[assistantMessages.length - 1];
    return last?.eval_trace ?? null;
  }, [inspectedMessageId, messages]);

  const handleCitationClick = (citation: CitationItem, messageId: string) => {
    setInspectedMessageId(messageId);
    setHighlightedChunkId(citation.chunk_id);
    setActiveCitation(citation);
  };

  return (
    <div className="flex h-screen w-screen overflow-hidden bg-[#FAFAFA] text-zinc-900">
      <Sidebar
        isOpen={isSidebarOpen}
        conversations={conversations}
        activeConversationId={activeConversationId}
        documents={documents}
        onSelectConversation={(id) => {
          setInspectedMessageId(null);
          setHighlightedChunkId(null);
          selectConversation(id);
        }}
        onNewConversation={() => {
          setInspectedMessageId(null);
          setHighlightedChunkId(null);
          startNewConversation();
        }}
        onDeleteConversation={removeConversation}
        onDeleteDocument={removeDocument}
      />

      <main className="flex min-w-0 flex-1 flex-col bg-[#FAFAFA]">
        {/* Minimal Top Header */}
        <header className="flex h-12 shrink-0 items-center justify-between border-b border-zinc-200/70 bg-white/80 px-4 backdrop-blur-xs">
          <div className="flex min-w-0 items-center gap-2.5">
            <button
              type="button"
              aria-label="Toggle sidebar"
              onClick={() => setIsSidebarOpen((prev) => !prev)}
              className="rounded-lg p-1.5 text-zinc-500 transition hover:bg-zinc-100 hover:text-zinc-900"
            >
              <PanelLeft className="h-4 w-4" strokeWidth={1.6} />
            </button>
            <span className="truncate text-[13px] font-medium text-zinc-700">
              {activeTitle}
            </span>
          </div>

          <button
            type="button"
            data-testid="inspector-toggle-btn"
            onClick={() => setIsInspectorOpen((prev) => !prev)}
            className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-xs font-medium transition ${
              isInspectorOpen
                ? "border-zinc-900 bg-zinc-900 text-white"
                : "border-zinc-200 bg-white text-zinc-600 hover:border-zinc-300 hover:text-zinc-900"
            }`}
          >
            <Activity className="h-3.5 w-3.5" strokeWidth={1.6} />
            <span>Inspector</span>
          </button>
        </header>

        <ChatArea
          messages={messages}
          documentCount={documents.length}
          isLoadingHistory={isLoadingHistory}
          inspectedMessageId={inspectedMessageId}
          onInspectMessage={(id) => {
            setInspectedMessageId(id);
            setIsInspectorOpen(true);
          }}
          onCitationClick={handleCitationClick}
          onQuickPrompt={(prompt) =>
            sendMessage({
              conversationId: activeConversationId,
              message: prompt,
              images: [],
              attachments: [],
              llmProvider: provider,
              onConversationCreated: setActiveConversationId,
              onComplete: (convId) => refreshSidebar(convId),
            })
          }
        />

        <MultimodalComposer
          isStreaming={isStreaming}
          provider={provider}
          onProviderChange={setProvider}
          ensureConversationId={() => ensureActiveConversationId("Document Session")}
          onDocumentIndexed={() => refreshSidebar(activeConversationId)}
          onSend={({ message, images, attachments }) =>
            sendMessage({
              conversationId: activeConversationId,
              message,
              images,
              attachments,
              llmProvider: provider,
              onConversationCreated: setActiveConversationId,
              onComplete: (convId) => refreshSidebar(convId),
            })
          }
          onStop={stopStream}
        />
      </main>

      <EvalInspectorDrawer
        isOpen={isInspectorOpen}
        trace={inspectedTrace}
        highlightedChunkId={highlightedChunkId}
        onClose={() => setIsInspectorOpen(false)}
      />

      <CitationModal citation={activeCitation} onClose={() => setActiveCitation(null)} />
    </div>
  );
}

export default App;
