import { useCallback, useEffect, useState } from "react";
import {
  createConversation,
  deleteConversation,
  deleteDocument,
  getConversation,
  listConversations,
  listDocuments,
} from "../api/client";
import type { ChatMessage, ConversationSummary, DocumentOut } from "../types/api";

export function useConversations() {
  const [conversations, setConversations] = useState<ConversationSummary[]>([]);
  const [activeConversationId, setActiveConversationId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [documents, setDocuments] = useState<DocumentOut[]>([]);
  const [isLoadingHistory, setIsLoadingHistory] = useState(false);
  const [workspaceError, setWorkspaceError] = useState<string | null>(null);

  const clearWorkspaceError = useCallback(() => setWorkspaceError(null), []);

  const refreshSidebar = useCallback(async (convId?: string | null) => {
    const [convs, docs] = await Promise.all([
      listConversations(),
      listDocuments(convId ?? null),
    ]);
    setConversations(convs);
    setDocuments(docs);
    setWorkspaceError(null);
  }, []);

  useEffect(() => {
    refreshSidebar(activeConversationId).catch((err) => {
      setWorkspaceError(err instanceof Error ? err.message : "Failed to load workspace data.");
    });
  }, [activeConversationId, refreshSidebar]);

  const selectConversation = useCallback(async (conversationId: string) => {
    setIsLoadingHistory(true);
    setWorkspaceError(null);
    try {
      const detail = await getConversation(conversationId);
      setActiveConversationId(detail.id);
      setMessages(detail.messages);
      const docs = await listDocuments(detail.id);
      setDocuments(docs);
    } catch (err) {
      setWorkspaceError(err instanceof Error ? err.message : "Failed to load conversation.");
    } finally {
      setIsLoadingHistory(false);
    }
  }, []);

  const startNewConversation = useCallback(() => {
    setActiveConversationId(null);
    setMessages([]);
    setWorkspaceError(null);
    listDocuments(null)
      .then(setDocuments)
      .catch((err) => {
        setWorkspaceError(err instanceof Error ? err.message : "Failed to refresh files.");
      });
  }, []);

  const ensureActiveConversationId = useCallback(
    async (titleHint?: string): Promise<string> => {
      if (activeConversationId) return activeConversationId;
      const created = await createConversation(titleHint || "New Conversation");
      setActiveConversationId(created.id);
      setConversations((prev) => [created, ...prev]);
      return created.id;
    },
    [activeConversationId]
  );

  const removeConversation = useCallback(
    async (conversationId: string) => {
      try {
        await deleteConversation(conversationId);
        setConversations((prev) => prev.filter((c) => c.id !== conversationId));
        if (activeConversationId === conversationId) {
          setActiveConversationId(null);
          setMessages([]);
        }
      } catch (err) {
        setWorkspaceError(err instanceof Error ? err.message : "Failed to delete conversation.");
      }
    },
    [activeConversationId]
  );

  const removeDocument = useCallback(async (documentId: string) => {
    try {
      await deleteDocument(documentId);
      setDocuments((prev) => prev.filter((d) => d.id !== documentId));
    } catch (err) {
      setWorkspaceError(err instanceof Error ? err.message : "Failed to delete document.");
    }
  }, []);

  return {
    conversations,
    activeConversationId,
    setActiveConversationId,
    messages,
    setMessages,
    documents,
    setDocuments,
    isLoadingHistory,
    workspaceError,
    clearWorkspaceError,
    refreshSidebar,
    selectConversation,
    startNewConversation,
    ensureActiveConversationId,
    removeConversation,
    removeDocument,
  };
}
