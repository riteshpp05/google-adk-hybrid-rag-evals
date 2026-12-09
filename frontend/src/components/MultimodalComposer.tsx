import { ArrowUp, FileText, Loader2, Mic, Paperclip, Square, Upload, X } from "lucide-react";
import { useCallback, useRef, useState } from "react";
import { ingestDocument } from "../api/client";
import { useAudioRecorder } from "../hooks/useAudioRecorder";
import type { AttachmentSummary, ImageAttachmentIn, LlmProvider } from "../types/api";
import { VoiceRecorderBar } from "./VoiceRecorderBar";

interface PendingImage extends ImageAttachmentIn {
  previewUrl: string;
}

interface MultimodalComposerProps {
  isStreaming: boolean;
  provider: LlmProvider;
  availableProviders?: Record<string, boolean>;
  onProviderChange: (provider: LlmProvider) => void;
  ensureConversationId: () => Promise<string>;
  onDocumentIndexed: () => void;
  onSend: (payload: {
    message: string;
    images: ImageAttachmentIn[];
    attachments: AttachmentSummary[];
  }) => Promise<void>;
  onStop: () => void;
}

async function fileToBase64(file: File): Promise<{ base64: string; dataUrl: string }> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      const dataUrl = String(reader.result);
      const base64 = dataUrl.includes(",") ? dataUrl.split(",", 2)[1] : dataUrl;
      resolve({ base64, dataUrl });
    };
    reader.onerror = () => reject(new Error(`Failed to read ${file.name}`));
    reader.readAsDataURL(file);
  });
}

export function MultimodalComposer({
  isStreaming,
  provider,
  availableProviders,
  onProviderChange,
  ensureConversationId,
  onDocumentIndexed,
  onSend,
  onStop,
}: MultimodalComposerProps) {
  const [text, setText] = useState("");
  const [images, setImages] = useState<PendingImage[]>([]);
  const [docAttachments, setDocAttachments] = useState<AttachmentSummary[]>([]);
  const [isUploading, setIsUploading] = useState(false);
  const [isDragOver, setIsDragOver] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const handleTranscript = useCallback((transcript: string) => {
    setText((prev) => (prev.trim() ? `${prev.trim()} ${transcript}` : transcript));
  }, []);

  const recorder = useAudioRecorder(handleTranscript);

  const processFiles = useCallback(
    async (fileList: FileList | File[]) => {
      const files = Array.from(fileList);
      if (files.length === 0) return;
      setUploadError(null);

      const imageFiles = files.filter((f) =>
        ["image/png", "image/jpeg", "image/webp"].includes(f.type)
      );
      const docFiles = files.filter(
        (f) => !["image/png", "image/jpeg", "image/webp"].includes(f.type)
      );

      for (const imgFile of imageFiles) {
        try {
          const { base64, dataUrl } = await fileToBase64(imgFile);
          setImages((prev) => [
            ...prev,
            {
              filename: imgFile.name,
              mime_type: imgFile.type as "image/png" | "image/jpeg" | "image/webp",
              data_base64: base64,
              previewUrl: dataUrl,
            },
          ]);
        } catch (err) {
          setUploadError(err instanceof Error ? err.message : "Image read error.");
        }
      }

      if (docFiles.length > 0) {
        setIsUploading(true);
        try {
          const convId = await ensureConversationId();
          for (const docFile of docFiles) {
            const res = await ingestDocument(docFile, convId);
            setDocAttachments((prev) => [
              ...prev,
              {
                kind: res.document.content_type === "application/pdf" ? "pdf" : "text",
                filename: res.document.filename,
                mime_type: res.document.content_type,
                document_id: res.document.id,
                page_count: res.document.page_count,
              },
            ]);
          }
          onDocumentIndexed();
        } catch (err) {
          setUploadError(err instanceof Error ? err.message : "Document ingestion failed.");
        } finally {
          setIsUploading(false);
        }
      }
    },
    [ensureConversationId, onDocumentIndexed]
  );

  const handleSubmit = async () => {
    const trimmed = text.trim();
    if (!trimmed || isStreaming || isUploading) return;

    const currentImages = images.map(({ filename, mime_type, data_base64 }) => ({
      filename,
      mime_type,
      data_base64,
    }));
    const currentDocs = [...docAttachments];

    setText("");
    setImages([]);
    setDocAttachments([]);
    setUploadError(null);

    await onSend({
      message: trimmed,
      images: currentImages,
      attachments: currentDocs,
    });
  };

  return (
    <div className="mx-auto w-full max-w-2xl px-4 pb-6 pt-2">
      <VoiceRecorderBar
        isRecording={recorder.isRecording}
        isTranscribing={recorder.isTranscribing}
        elapsedSeconds={recorder.elapsedSeconds}
        onStop={recorder.stopRecording}
        onCancel={recorder.cancelRecording}
      />

      {(uploadError || recorder.error) && (
        <div className="mb-2 rounded-xl border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-700">
          {uploadError || recorder.error}
        </div>
      )}

      <div
        data-testid="composer-dropzone"
        onDragOver={(e) => {
          e.preventDefault();
          setIsDragOver(true);
        }}
        onDragLeave={() => setIsDragOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setIsDragOver(false);
          if (e.dataTransfer.files?.length) {
            processFiles(e.dataTransfer.files);
          }
        }}
        className={`relative rounded-2xl border bg-white p-3 transition ${
          isDragOver
            ? "border-zinc-900 bg-zinc-50 ring-2 ring-zinc-900/10"
            : "border-zinc-200/90 shadow-[0_2px_10px_rgba(0,0,0,0.03)] focus-within:border-zinc-400 focus-within:shadow-[0_4px_20px_rgba(0,0,0,0.06)]"
        }`}
      >
        {isDragOver && (
          <div className="pointer-events-none absolute inset-0 z-10 flex items-center justify-center rounded-2xl bg-white/90 text-xs font-medium text-zinc-900 backdrop-blur-[2px]">
            <Upload className="mr-2 h-4 w-4" strokeWidth={1.6} />
            Drop PDFs, markdown, or images
          </div>
        )}

        {/* Staged Multimodal Chips */}
        {(images.length > 0 || docAttachments.length > 0 || isUploading) && (
          <div className="mb-2.5 flex flex-wrap items-center gap-2">
            {images.map((img, idx) => (
              <div
                key={`${img.filename}-${idx}`}
                className="group relative overflow-hidden rounded-lg border border-zinc-200"
              >
                <img
                  src={img.previewUrl}
                  alt={img.filename}
                  className="h-12 w-12 object-cover"
                />
                <button
                  type="button"
                  aria-label={`Remove ${img.filename}`}
                  onClick={() => setImages((prev) => prev.filter((_, i) => i !== idx))}
                  className="absolute right-0.5 top-0.5 rounded-full bg-zinc-900/80 p-0.5 text-white hover:bg-zinc-950"
                >
                  <X className="h-2.5 w-2.5" />
                </button>
              </div>
            ))}

            {docAttachments.map((doc, idx) => (
              <div
                key={`${doc.filename}-${idx}`}
                data-testid="attached-doc-chip"
                className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-200 bg-zinc-50 px-2.5 py-1 text-xs text-zinc-700"
              >
                <FileText className="h-3.5 w-3.5 text-zinc-400" strokeWidth={1.6} />
                <span className="max-w-[180px] truncate font-medium">{doc.filename}</span>
                <button
                  type="button"
                  aria-label={`Remove ${doc.filename}`}
                  onClick={() =>
                    setDocAttachments((prev) => prev.filter((_, i) => i !== idx))
                  }
                  className="ml-0.5 text-zinc-400 hover:text-zinc-900"
                >
                  <X className="h-3 w-3" />
                </button>
              </div>
            ))}

            {isUploading && (
              <span className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-200 bg-zinc-50 px-2.5 py-1 text-xs text-zinc-600">
                <Loader2 className="h-3.5 w-3.5 animate-spin text-zinc-500" />
                Indexing...
              </span>
            )}
          </div>
        )}

        <textarea
          data-testid="chat-input"
          rows={2}
          value={text}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              handleSubmit();
            }
          }}
          placeholder="Ask a question, drop files, or record voice..."
          className="w-full resize-none bg-transparent px-1 text-[14px] leading-relaxed text-zinc-900 placeholder:text-zinc-400 focus:outline-none"
        />

        <div className="mt-1.5 flex items-center justify-between">
          <div className="flex items-center gap-1">
            <input
              ref={fileInputRef}
              data-testid="file-upload-input"
              type="file"
              multiple
              accept=".pdf,.png,.jpg,.jpeg,.webp,.txt,.md,.csv,.json"
              className="hidden"
              onChange={(e) => {
                if (e.target.files?.length) {
                  processFiles(e.target.files);
                  e.target.value = "";
                }
              }}
            />
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              title="Attach PDF, image, or text file"
              className="inline-flex items-center gap-1.5 rounded-lg px-2 py-1.5 text-xs text-zinc-500 transition hover:bg-zinc-100 hover:text-zinc-900"
            >
              <Paperclip className="h-3.5 w-3.5" strokeWidth={1.6} />
              <span>Attach</span>
            </button>

            <button
              type="button"
              data-testid="voice-record-btn"
              onClick={() =>
                recorder.isRecording ? recorder.stopRecording() : recorder.startRecording()
              }
              disabled={recorder.isTranscribing}
              title="Record voice query"
              className={`inline-flex items-center gap-1.5 rounded-lg px-2 py-1.5 text-xs transition ${
                recorder.isRecording
                  ? "bg-rose-50 text-rose-700"
                  : "text-zinc-500 hover:bg-zinc-100 hover:text-zinc-900"
              }`}
            >
              <Mic className="h-3.5 w-3.5" strokeWidth={1.6} />
              <span>Voice</span>
            </button>
          </div>

          <div className="flex items-center gap-2">
            <div
              role="group"
              aria-label="LLM provider"
              className="inline-flex items-center rounded-lg border border-zinc-200/90 bg-zinc-50 p-0.5 text-[11px] font-medium"
            >
              {(["groq", "gemini"] as const).map((option) => {
                const active = provider === option;
                const online = availableProviders?.[option];
                return (
                  <button
                    key={option}
                    type="button"
                    data-testid={`provider-${option}-btn`}
                    aria-pressed={active}
                    onClick={() => onProviderChange(option)}
                    className={`inline-flex items-center gap-1.5 rounded-md px-2 py-1 transition ${
                      active
                        ? "bg-white text-zinc-900 shadow-xs"
                        : "text-zinc-500 hover:text-zinc-900"
                    }`}
                  >
                    {online !== undefined && (
                      <span
                        className={`h-1.5 w-1.5 rounded-full ${
                          online ? "bg-emerald-500" : "bg-zinc-300"
                        }`}
                      />
                    )}
                    {option === "groq" ? "Groq" : "Gemini"}
                  </button>
                );
              })}
            </div>

            {isStreaming ? (
              <button
                type="button"
                data-testid="stop-stream-btn"
                onClick={onStop}
                className="inline-flex h-8 w-8 items-center justify-center rounded-xl bg-zinc-900 text-white transition hover:bg-zinc-800"
                title="Stop generating"
              >
                <Square className="h-3 w-3 fill-current" />
              </button>
            ) : (
              <button
                type="button"
                data-testid="send-message-btn"
                onClick={handleSubmit}
                disabled={!text.trim() || isUploading}
                className="inline-flex h-8 w-8 items-center justify-center rounded-xl bg-zinc-900 text-white transition hover:bg-zinc-800 disabled:cursor-not-allowed disabled:bg-zinc-100 disabled:text-zinc-400"
                title="Send message"
              >
                <ArrowUp className="h-4 w-4" strokeWidth={1.75} />
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
