import CaravanLoader from "@/components/brand/CaravanLoader";
import ThinkIcon from "@/components/brand/ThinkIcon";
import { Message as MessageType, DownloadEvent, ErrorEvent } from "@/gotypes";
import React from "react";
import Message from "./Message";
import Downloading from "./Downloading";
import { ErrorMessage } from "./ErrorMessage";

export default function MessageList({
  messages,
  spacerHeight,
  isWaitingForLoad,
  isStreaming,
  downloadProgress,
  onEditMessage,
  editingMessageIndex,
  error,
  onRetry,
  thinks,
}: {
  messages: MessageType[];
  spacerHeight: number;
  isWaitingForLoad?: boolean;
  isStreaming: boolean;
  downloadProgress?: DownloadEvent;
  onEditMessage?: (content: string, index: number) => void | Promise<void>;
  editingMessageIndex?: number;
  error?: ErrorEvent | null;
  onRetry?: (index: number) => void;
  /** Whether the reply will start by thinking, which sets how the wait looks. */
  thinks?: boolean;
}) {
  const [showDots, setShowDots] = React.useState(false);
  const isDownloadingModel = downloadProgress && !downloadProgress.done;
  const shouldShowDownload = messages.length > 0;

  React.useEffect(() => {
    let timer: number;
    if (
      (isStreaming || isWaitingForLoad) &&
      !isDownloadingModel &&
      messages.length > 0 &&
      messages[messages.length - 1]?.role === "user"
    ) {
      timer = window.setTimeout(() => {
        setShowDots(true);
      }, 300); // A moment, so a quick first word shows no wait at all
    } else {
      setShowDots(false);
    }

    return () => window.clearTimeout(timer);
  }, [isStreaming, isWaitingForLoad, isDownloadingModel, messages]);

  const lastIdx = messages.length - 1;

  return (
    <div
      className="mx-auto flex max-w-[768px] flex-1 flex-col px-6 pb-12 select-text"
      data-role="message-list"
    >
      {messages.map((message, idx) => {
        return (
          <div key={`${message.created_at}-${idx}`} data-message-index={idx}>
            <Message
              message={message}
              onEditMessage={onEditMessage}
              messageIndex={idx}
              isStreaming={isStreaming && idx === lastIdx}
              isLatest={idx === lastIdx}
              onRetry={isStreaming ? undefined : onRetry}
              isFaded={
                editingMessageIndex !== undefined && idx >= editingMessageIndex
              }
            />
          </div>
        );
      })}

      {/* Inline error message */}
      {error &&
        error.code !== "usage_limit_upgrade" &&
        error.code !== "cloud_unauthorized" && <ErrorMessage error={error} />}

      {/* Before the first word: the small caravan, as the brand draws it */}
      {showDots && (
        <div
          role="status"
          className="k-rise mb-8 flex items-center gap-2.5 self-start"
        >
          {thinks && !isWaitingForLoad ? (
            <ThinkIcon size={18} state="thinking" />
          ) : (
            <CaravanLoader size="sm" />
          )}
          <span className="font-serif text-sm text-ink-2">
            {isWaitingForLoad ? "Getting the model ready" : "Thinking"}
          </span>
        </div>
      )}

      {/* Downloading model */}
      {/* Only show for models larger than 1KiB */}
      {downloadProgress?.total && downloadProgress.total > 1024 && (
        <section
          className={`
          transition-all ease-out
          ${shouldShowDownload ? "duration-300" : "duration-0"}
          ${
            downloadProgress
              ? downloadProgress.done
                ? "opacity-0 -translate-y-8"
                : "opacity-100 translate-y-0"
              : "opacity-0 translate-y-4 pointer-events-none"
          }
        `}
        >
          <Downloading
            completed={downloadProgress?.completed || 0}
            total={downloadProgress?.total || 0}
          />
        </section>
      )}

      {/* Dynamic spacer to allow scrolling the last message to the top of the container */}
      <div style={{ height: `${spacerHeight}px` }} aria-hidden="true" />
    </div>
  );
}
