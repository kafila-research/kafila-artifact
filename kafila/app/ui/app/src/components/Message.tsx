import { Message as MessageType, ToolCall, File } from "@/gotypes";
import Thinking from "./Thinking";
import StreamingMarkdownContent from "./StreamingMarkdownContent";
import { ImageThumbnail } from "./ImageThumbnail";
import { isImageFile } from "@/utils/imageUtils";
import { ActionButton, CopyAction, ReplyActions } from "./MessageActions";
import React, { useState, useRef } from "react";

const Message = React.memo(
  ({
    message,
    onEditMessage,
    messageIndex,
    isStreaming,
    isFaded,
    onRetry,
    isLatest,
  }: {
    message: MessageType;
    onEditMessage?: (content: string, index: number) => void;
    messageIndex?: number;
    isStreaming: boolean;
    isFaded?: boolean;
    onRetry?: (index: number) => void;
    isLatest?: boolean;
  }) => {
    if (message.role === "user") {
      return (
        <UserMessage
          message={message}
          onEditMessage={onEditMessage}
          messageIndex={messageIndex}
          isFaded={isFaded}
        />
      );
    } else {
      return (
        <OtherRoleMessage
          message={message}
          isStreaming={isStreaming}
          isFaded={isFaded}
          onRetry={
            onRetry && messageIndex !== undefined
              ? () => onRetry(messageIndex)
              : undefined
          }
          isLatest={isLatest}
        />
      );
    }
  },
  (prevProps, nextProps) => {
    return (
      prevProps.message === nextProps.message &&
      prevProps.onEditMessage === nextProps.onEditMessage &&
      prevProps.messageIndex === nextProps.messageIndex &&
      prevProps.isStreaming === nextProps.isStreaming &&
      prevProps.isFaded === nextProps.isFaded &&
      prevProps.onRetry === nextProps.onRetry &&
      prevProps.isLatest === nextProps.isLatest
    );
  },
);

export default Message;

// ToolRoleContent shows what a tool returned: its text, or its raw result
// collapsed behind a toggle.
function ToolRoleContent({ message }: { message: MessageType }) {
  const content = message.content;
  const rawToolResult = message.tool_result;
  const [isCollapsed, setIsCollapsed] = useState(true);

  if (!rawToolResult) {
    return content ? (
      <pre className="text-xs whitespace-pre-wrap overflow-x-auto bg-raised text-ink p-2 rounded-md max-h-40">
        <code>{content}</code>
      </pre>
    ) : null;
  }

  return (
    <div className="flex flex-col w-full text-ink-2 relative select-text hover:text-ink transition-colors">
      <button
        type="button"
        className="flex cursor-pointer self-start items-center gap-1"
        onClick={() => setIsCollapsed(!isCollapsed)}
      >
        <svg
          className={`h-4 w-4 transition-transform ${isCollapsed ? "-rotate-90" : "rotate-0"}`}
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth="2"
          strokeLinecap="round"
          strokeLinejoin="round"
        >
          <polyline points="6 9 12 15 18 9"></polyline>
        </svg>
        <span>
          {message.tool_name ? `${message.tool_name} result` : "Tool result"}
        </span>
      </button>
      {!isCollapsed && (
        <pre className="text-xs overflow-x-auto bg-card text-ink p-2 rounded-md border border-line ml-5 mt-2 max-h-80">
          <code>{JSON.stringify(rawToolResult, null, 2)}</code>
        </pre>
      )}
    </div>
  );
}

function InlineSearchTerm({ term }: { term: string }) {
  return (
    // <span className="font-bold before:content-['\201C'] after:content-['\201D']">
    <span className="font-medium">{term}</span>
  );
}

// ToolCallDisplay shows a call the model made: the tool, and the argument
// that best identifies what it was asked for.
function ToolCallDisplay({ toolCall }: { toolCall: ToolCall }) {
  let preview = "";
  try {
    const args = JSON.parse(toolCall.function.arguments) as Record<
      string,
      unknown
    >;
    const key = ["query", "url", "pattern", "id", "file", "path"].find(
      (k) => typeof args[k] === "string",
    );
    if (key) {
      preview = String(args[key]);
    }
  } catch {
    // Arguments that are not JSON are shown without a preview.
  }

  return (
    <div className="text-ink-2 relative select-text">
      <svg
        className="h-4 w-4 absolute top-1.5"
        viewBox="0 0 24 24"
        fill="none"
        stroke="currentColor"
        strokeWidth="2"
        strokeLinecap="round"
        strokeLinejoin="round"
      >
        <path d="M10 20l4-16m4 4l4 4-4 4M6 16l-4-4 4-4" />
      </svg>
      <div className="ml-6">
        Calling <span className="font-mono">{toolCall.function.name}</span>
        {preview ? (
          <>
            : <InlineSearchTerm term={preview} />
          </>
        ) : null}
        &#8230;
      </div>
    </div>
  );
}

function UserMessage({
  message,
  onEditMessage,
  messageIndex,
  isFaded,
}: {
  message: MessageType;
  onEditMessage?: (content: string, index: number) => void;
  messageIndex?: number;
  isFaded?: boolean;
}) {
  const handleEdit = () => {
    if (onEditMessage && messageIndex !== undefined) {
      onEditMessage(message.content, messageIndex);
    }
  };

  return (
    <div
      className={`flex flex-col transition-opacity duration-300 ${isFaded ? "opacity-50" : "opacity-100"}`}
    >
      {/* Show image attachments above the message background */}
      {message.attachments && message.attachments.length > 0 && (
        <div className="flex gap-2 mb-2 overflow-x-auto justify-end max-w-md self-end">
          {message.attachments
            .filter((attachment: File) => isImageFile(attachment.filename))
            .map((attachment: File, index: number) => (
              <div key={`image-attachment-${index}`} className="flex-shrink-0">
                <ImageThumbnail
                  image={attachment}
                  className="w-16 h-16 object-cover rounded-md"
                />
              </div>
            ))}
        </div>
      )}

      <div className="message-container group/message k-rise mb-8 flex max-w-[480px] flex-col items-end self-end">
        <div
          className="message relative rounded-xl border border-line bg-raised px-[17px] py-[13px] font-serif text-[15px] leading-[1.6] text-ink"
          data-role="user"
        >
          {/* Show non-image attachments inside the message */}
          {message.attachments &&
            message.attachments.some(
              (attachment: File) => !isImageFile(attachment.filename),
            ) && (
              <div className="flex gap-2 mb-2 overflow-x-auto">
                {message.attachments
                  .filter(
                    (attachment: File) => !isImageFile(attachment.filename),
                  )
                  .map((attachment: File, index: number) => (
                    <div
                      key={`file-attachment-${index}`}
                      className="flex items-center gap-2 py-1 px-2 rounded-lg bg-card transition-colors flex-shrink-0"
                    >
                      <svg
                        className="w-3 h-3 text-faint flex-shrink-0"
                        fill="none"
                        viewBox="0 0 24 24"
                        stroke="currentColor"
                      >
                        <path
                          strokeLinecap="round"
                          strokeLinejoin="round"
                          strokeWidth={1.5}
                          d="M9 12h6m-6 4h6m2 5H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z"
                        />
                      </svg>
                      <span className="text-xs text-ink-2 max-w-[120px] truncate">
                        {attachment.filename}
                      </span>
                    </div>
                  ))}
              </div>
            )}

          <div className="message-content whitespace-pre-line break-words">
            {message.content}
          </div>
        </div>
        {/* Edit and copy, under the bubble when pointed at */}
        <div
          className={`mt-2 flex gap-3.5 transition-opacity duration-200 ${
            isFaded
              ? "pointer-events-none opacity-0"
              : "opacity-0 group-hover/message:opacity-100 focus-within:opacity-100"
          }`}
        >
          <ActionButton className="edit-button" onClick={handleEdit}>
            Edit
          </ActionButton>
          <CopyAction text={message.content} />
        </div>
      </div>
    </div>
  );
}

function OtherRoleMessage({
  message,
  isStreaming,
  isFaded,
  onRetry,
  isLatest,
}: {
  message: MessageType;
  isStreaming: boolean;
  isFaded?: boolean;
  onRetry?: () => void;
  isLatest?: boolean;
}) {
  const messageRef = useRef<HTMLDivElement>(null);

  return (
    <div
      className={`group/reply k-rise flex mb-8 max-w-[620px] flex-col transition-opacity duration-300 ${isFaded ? "opacity-50" : "opacity-100"}`}
    >
      <div className="flex-1 flex flex-col justify-start relative group max-w-none text-wrap break-words">
        {/* Thinking area */}
        {message.thinking && (
          <Thinking
            thinking={message.thinking}
            startTime={message.thinkingTimeStart}
            endTime={message.thinkingTimeEnd}
          />
        )}

        {/* Only render content div if there's actual content to show */}
        {(() => {
          // Skip rendering content div for tool messages with structured tool_calls
          if (
            message.role === "tool" &&
            message.tool_calls &&
            message.tool_calls.length > 0
          ) {
            return null;
          }

          if (
            message.role !== "tool" &&
            (!message.content || !message.content.trim())
          ) {
            return null;
          }

          // Render appropriate content
          return (
            <div
              className={`max-w-full prose assistant-message-content break-words ${isStreaming ? "k-streaming" : ""}`}
              id="message-container"
              ref={messageRef}
            >
              {message.role === "tool" ? (
                <ToolRoleContent message={message} />
              ) : (
                <StreamingMarkdownContent
                  content={message.content}
                  isStreaming={isStreaming}
                />
              )}
            </div>
          );
        })()}
      </div>

      {message.tool_calls && message.tool_calls.length > 0 && (
        <div>
          {message.tool_calls.map((toolCall: ToolCall, index: number) => (
            <ToolCallDisplay key={index} toolCall={toolCall} />
          ))}
        </div>
      )}

      {message.tool_call && <ToolCallDisplay toolCall={message.tool_call} />}

      {!isStreaming &&
        message.role === "assistant" &&
        message.content &&
        message.content.trim() &&
        (!message.tool_calls || message.tool_calls.length === 0) &&
        !message.tool_call && (
          <ReplyActions
            content={message.content}
            onRetry={onRetry}
            latest={isLatest}
          />
        )}
    </div>
  );
}
