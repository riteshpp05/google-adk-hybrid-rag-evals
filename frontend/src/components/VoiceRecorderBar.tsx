import { Loader2, Square, X } from "lucide-react";

interface VoiceRecorderBarProps {
  isRecording: boolean;
  isTranscribing: boolean;
  elapsedSeconds: number;
  onStop: () => void;
  onCancel: () => void;
}

export function VoiceRecorderBar({
  isRecording,
  isTranscribing,
  elapsedSeconds,
  onStop,
  onCancel,
}: VoiceRecorderBarProps) {
  if (!isRecording && !isTranscribing) return null;

  const mins = String(Math.floor(elapsedSeconds / 60)).padStart(2, "0");
  const secs = String(elapsedSeconds % 60).padStart(2, "0");

  return (
    <div className="mb-2 flex items-center justify-between rounded-xl border border-zinc-200 bg-white px-3.5 py-2 text-xs shadow-2xs">
      <div className="flex items-center gap-2.5">
        {isTranscribing ? (
          <>
            <Loader2 className="h-3.5 w-3.5 animate-spin text-zinc-600" />
            <span className="text-zinc-600">Transcribing audio...</span>
          </>
        ) : (
          <>
            <span className="relative flex h-2 w-2">
              <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-rose-500 opacity-75" />
              <span className="relative inline-flex h-2 w-2 rounded-full bg-rose-600" />
            </span>
            <span className="font-medium text-zinc-800">Recording</span>
            <span className="font-mono tabular-nums text-zinc-500">
              {mins}:{secs}
            </span>
          </>
        )}
      </div>

      {isRecording && (
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={onCancel}
            className="inline-flex items-center gap-1 rounded-lg px-2 py-1 text-zinc-500 transition hover:bg-zinc-100 hover:text-zinc-900"
          >
            <X className="h-3.5 w-3.5" />
            Cancel
          </button>
          <button
            type="button"
            onClick={onStop}
            className="inline-flex items-center gap-1.5 rounded-lg bg-zinc-900 px-2.5 py-1 font-medium text-white transition hover:bg-zinc-800"
          >
            <Square className="h-2.5 w-2.5 fill-current" />
            Done
          </button>
        </div>
      )}
    </div>
  );
}
