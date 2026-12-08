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

  const refreshSidebar = useCallback(async (convId?: string | null) => {
    const [convs, docs] = await Promise.all([
      listConversations(),
      listDocuments(convId ?? null),
    ]);
    setConversations(convs);
    setDocuments(docs);
  }, []);

  useEffect(() => {
    refreshSidebar(activeConversationId).catch((err) => {
      console.error("Failed to load initial workspace state:", err);
    });
  }, [activeConversationId, refreshSidebar]);

  const selectConversation = useCallback(async (conversationId: string) => {
    setIsLoadingHistory(true);
    try {
      const detail = await getConversation(conversationId);
      setActiveConversationId(detail.id);
      setMessages(detail.messages);
      const docs = await listDocuments(detail.id);
      setDocuments(docs);
    } finally {
      setIsLoadingHistory(false);
    }
  }, []);

  const startNewConversation = useCallback(() => {
    setActiveConversationId(null);
    setMessages([]);
    listDocuments(null).then(setDocuments).catch(console.error);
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
      await deleteConversation(conversationId);
      setConversations((prev) => prev.filter((c) => c.id !== conversationId));
      if (activeConversationId === conversationId) {
        setActiveConversationId(null);
        setMessages([]);
      }
    },
    [activeConversationId]
  );

  const removeDocument = useCallback(
    async (documentId: string) => {
      await deleteDocument(documentId);
      setDocuments((prev) => prev.filter((d) => d.id !== documentId));
    },
    []
  );

  return {
    conversations,
    activeConversationId,
    setActiveConversationId,
    messages,
    setMessages,
    documents,
    setDocuments,
    isLoadingHistory,
    refreshSidebar,
    selectConversation,
    startNewConversation,
    ensureActiveConversationId,
    removeConversation,
    removeDocument,
  };
}
