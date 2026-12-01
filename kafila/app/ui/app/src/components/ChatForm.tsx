import clsx from "clsx";
import CaravanStrip from "@/components/brand/CaravanStrip";
import CaravanLoader from "@/components/brand/CaravanLoader";
import { AttachmentChip, formatFileSize } from "./AttachmentChip";
import { ModelPicker } from "@/components/ModelPicker";
import { isImageFile } from "@/utils/imageUtils";
import {
  useRef,
  useState,
  useEffect,
  useLayoutEffect,
  useCallback,
} from "react";
import {
  useSendMessage,
  useIsStreaming,
  useCancelMessage,
} from "@/hooks/useChats";
import { useNavigate } from "@tanstack/react-router";
import { useSelectedModel } from "@/hooks/useSelectedModel";
import { useHasVisionCapability } from "@/hooks/useModelCapabilities";
import { ErrorEvent, Message } from "@/gotypes";
import { useSettings } from "@/hooks/useSettings";
import { useCatalogue } from "@/hooks/useGroups";
import { modelTitle } from "@/lib/groups";
import { ThinkButton } from "./ThinkButton";
import { ErrorMessage } from "./ErrorMessage";
import { processFiles } from "@/utils/fileValidation";
import type { ImageData } from "@/types/webview";

export type ThinkingLevel = "low" | "medium" | "high";

// Ways into a new chat, for anyone who has not chatted with a model before.
// Each starts the prompt and leaves the rest to the person.
const starters = [
  { label: "Explain something simply", text: "Explain in simple terms: " },
  { label: "Help me write a message", text: "Help me write a message to " },
  { label: "Plan something", text: "Help me plan " },
  {
    label: "Check my thinking",
    text: "Here's my reasoning. What am I missing?\n\n",
  },
];

interface FileAttachment {
  filename: string;
  data: Uint8Array;
  type?: string; // MIME type
}

interface MessageInput {
  content: string;
  attachments: Array<{
    id: string;
    filename: string;
    data?: Uint8Array; // undefined for existing files from editing
  }>;
  fileErrors: Array<{ filename: string; error: string }>;
}

interface ChatFormProps {
  hasMessages: boolean;
  onSubmit?: (
    message: string,
    options: {
      attachments?: FileAttachment[];
      index?: number;
      think?: boolean | string;
    },
  ) => void;
  autoFocus?: boolean;
  chatId?: string;
  isDownloadingModel?: boolean;
  isDisabled?: boolean;
  // A chat in a group runs the group's model, so there is nothing to pick.
  group?: { model: string };
  // Editing props - when provided, ChatForm enters edit mode
  editingMessage?: {
    content: string;
    index: number;
    originalMessage: Message;
  } | null;
  onCancelEdit?: () => void;
  onFilesReceived?: (
    callback: (
      files: Array<{ filename: string; data: Uint8Array; type?: string }>,
      errors: Array<{ filename: string; error: string }>,
    ) => void,
  ) => void;
}

function ChatForm({
  hasMessages,
  onSubmit,
  autoFocus = false,
  chatId = "new",
  isDownloadingModel = false,
  isDisabled = false,
  group,
  editingMessage,
  onCancelEdit,
  onFilesReceived,
}: ChatFormProps) {
  const [message, setMessage] = useState<MessageInput>({
    content: "",
    attachments: [],
    fileErrors: [],
  });
  const [isEditing, setIsEditing] = useState<boolean>(false);
  const compositionEndTimeoutRef = useRef<number | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const thinkButtonRef = useRef<HTMLButtonElement>(null);
  const thinkingLevelButtonRef = useRef<HTMLButtonElement>(null);
  const modelPickerRef = useRef<HTMLButtonElement>(null);
  const submitButtonRef = useRef<HTMLButtonElement>(null);

  const { mutate: sendMessageMutation } = useSendMessage(chatId);
  const navigate = useNavigate();
  const isStreaming = useIsStreaming(chatId);
  const cancelMessage = useCancelMessage();
  const isDownloading = isDownloadingModel;
  const { selectedModel } = useSelectedModel();
  // A group's models read text only; a model here says for itself.
  const hasVisionCapability = useHasVisionCapability(
    group ? undefined : selectedModel?.model,
  );
  const [fileUploadError, setFileUploadError] = useState<ErrorEvent | null>(
    null,
  );

  const handleThinkingLevelDropdownToggle = (isOpen: boolean) => {
    if (
      isOpen &&
      modelPickerRef.current &&
      (modelPickerRef.current as any).closeDropdown
    ) {
      (modelPickerRef.current as any).closeDropdown();
    }
  };

  const handleModelPickerDropdownToggle = (isOpen: boolean) => {
    if (
      isOpen &&
      thinkingLevelButtonRef.current &&
      (thinkingLevelButtonRef.current as any).closeDropdown
    ) {
      (thinkingLevelButtonRef.current as any).closeDropdown();
    }
  };

  const {
    settings: { thinkEnabled, thinkLevel: settingsThinkLevel },
    setSettings,
  } = useSettings();

  // Use per-chat thinking level instead of global
  const thinkLevel: ThinkingLevel =
    settingsThinkLevel === "none" || !settingsThinkLevel
      ? "medium"
      : (settingsThinkLevel as ThinkingLevel);
  const setThinkingLevel = (newLevel: ThinkingLevel) => {
    setSettings({ ThinkLevel: newLevel });
  };

  // How a model thinks is the catalogue's to say.
  const { data: catalogue } = useCatalogue();
  const chatModel = group?.model ?? selectedModel?.model;
  const thinkMode = catalogue?.find((m) => m.name === chatModel)?.think_mode;
  const modelSupportsThinkingLevels = thinkMode === "levels";
  const supportsThinkToggling = thinkMode === "toggle";
  const chatTitle = chatModel ? modelTitle(chatModel, catalogue) : "";
  const placeholder = chatTitle ? `Message ${chatTitle}` : "Send a message";
  const replyPlaceholder = chatTitle ? `Reply to ${chatTitle}` : "Reply";
  // The message area's three states: empty, ready to send, and replying.
  const replying = isStreaming || isDownloading;
  const ready =
    message.content.trim() !== "" && message.fileErrors.length === 0;

  const removeFile = (index: number) => {
    setMessage((prev) => ({
      ...prev,
      attachments: prev.attachments.filter((_, i) => i !== index),
    }));
  };

  const removeFileError = (index: number) => {
    setMessage((prev) => ({
      ...prev,
      fileErrors: prev.fileErrors.filter((_, i) => i !== index),
    }));
  };

  // Create stable callback for file handling
  const handleFilesReceived = useCallback(
    (
      files: Array<{ filename: string; data: Uint8Array; type?: string }>,
      errors: Array<{ filename: string; error: string }> = [],
    ) => {
      if (files.length > 0) {
        setFileUploadError(null);

        const newAttachments = files.map((file) => ({
          id: crypto.randomUUID(),
          filename: file.filename,
          data: file.data,
        }));

        setMessage((prev) => ({
          ...prev,
          attachments: [...prev.attachments, ...newAttachments],
        }));
      }

      // Add validation errors to form state
      if (errors.length > 0) {
        setMessage((prev) => ({
          ...prev,
          fileErrors: [...prev.fileErrors, ...errors],
        }));
      }
    },
    [],
  );

  useEffect(() => {
    if (onFilesReceived) {
      onFilesReceived(handleFilesReceived);
    }
  }, [onFilesReceived, handleFilesReceived]);

  const resetChatForm = () => {
    setMessage({
      content: "",
      attachments: [],
      fileErrors: [],
    });

    if (textareaRef.current) {
      textareaRef.current.style.height = "auto";
    }
  };

  // When entering edit mode, populate the composition with existing data
  useEffect(() => {
    if (!editingMessage) {
      // Clear composition and reset textarea height when not editing
      resetChatForm();
      return;
    }

    const existingAttachments =
      editingMessage.originalMessage?.attachments || [];
    setMessage({
      content: editingMessage.content,
      attachments: existingAttachments.map((att) => ({
        id: crypto.randomUUID(),
        filename: att.filename,
        // No data for existing files - backend will handle them
      })),
      fileErrors: [],
    });
  }, [editingMessage]);

  // Focus and setup textarea when editing
  useLayoutEffect(() => {
    if (editingMessage && textareaRef.current) {
      textareaRef.current.focus();
      textareaRef.current.style.transition =
        "height 0.2s ease-out, opacity 0.3s ease-in";
      textareaRef.current.style.height = "auto";
      textareaRef.current.style.height =
        Math.min(textareaRef.current.scrollHeight, 24 * 8) + "px";
    }
  }, [editingMessage]);

  // Clear composition and reset textarea height when chatId changes
  useEffect(() => {
    resetChatForm();
  }, [chatId]);

  // Auto-focus textarea when autoFocus is true or when streaming completes (but not when editing)
  useEffect(() => {
    if ((autoFocus || !isStreaming) && textareaRef.current && !editingMessage) {
      const timer = setTimeout(
        () => {
          textareaRef.current?.focus();
        },
        autoFocus ? 0 : 100,
      );
      return () => clearTimeout(timer);
    }
  }, [autoFocus, isStreaming, editingMessage]);

  const focusChatFormInput = () => {
    // Focus textarea after model selection or navigation
    if (textareaRef.current) {
      setTimeout(() => {
        textareaRef.current?.focus();
      }, 100);
    }
  };

  // Navigation helper function
  const navigateToNextElement = useCallback(
    (current: HTMLElement, direction: "next" | "prev") => {
      const elements = [
        textareaRef,
        modelSupportsThinkingLevels ? thinkingLevelButtonRef : thinkButtonRef,
        modelPickerRef,
        submitButtonRef,
      ]
        .map((ref) => ref.current)
        .filter(Boolean) as HTMLElement[];
      const index = elements.indexOf(current);
      if (index === -1) return;
      const nextIndex =
        direction === "next"
          ? (index + 1) % elements.length
          : (index - 1 + elements.length) % elements.length;
      elements[nextIndex].focus();
    },
    [],
  );

  // Focus textarea when navigating to a chat (when chatId changes)
  useEffect(() => {
    if (chatId !== "new") {
      focusChatFormInput();
    }
  }, [chatId]);

  // Global keyboard and paste event handlers
  useEffect(() => {
    const focusTextareaIfAppropriate = (target: HTMLElement) => {
      if (
        !textareaRef.current ||
        textareaRef.current === document.activeElement
      ) {
        return;
      }

      const isEditableTarget =
        target.tagName === "INPUT" ||
        target.tagName === "TEXTAREA" ||
        target.contentEditable === "true" ||
        target.closest("input") ||
        target.closest("textarea") ||
        target.closest("[contenteditable='true']");

      if (!isEditableTarget) {
        textareaRef.current.focus();
      }
    };

    const handleKeyDown = (e: KeyboardEvent) => {
      // Handle escape key for canceling
      if (e.key === "Escape") {
        e.preventDefault();
        if (editingMessage && onCancelEdit) {
          handleCancelEdit();
        } else if (isStreaming) {
          handleCancel();
        }
        return;
      }

      // Handle Tab navigation between controls
      if (e.key === "Tab" && e.target !== textareaRef.current) {
        const target = e.target as HTMLElement;
        const focusableElements = [
          modelSupportsThinkingLevels
            ? thinkingLevelButtonRef.current
            : thinkButtonRef.current,
          modelPickerRef.current,
          submitButtonRef.current,
        ].filter(Boolean) as HTMLElement[];

        if (focusableElements.includes(target)) {
          e.preventDefault();
          if (e.shiftKey) {
            navigateToNextElement(target, "prev");
          } else {
            navigateToNextElement(target, "next");
          }
          return;
        }
      }

      // Handle paste shortcuts
      const isPasteShortcut = (e.ctrlKey || e.metaKey) && e.key === "v";
      if (isPasteShortcut) {
        focusTextareaIfAppropriate(e.target as HTMLElement);
        return;
      }

      // Handle auto-focus when typing printable characters
      const target = e.target as HTMLElement;
      const isInInputField =
        target.tagName === "INPUT" ||
        target.tagName === "TEXTAREA" ||
        target.contentEditable === "true";

      if (
        !isInInputField &&
        e.key.length === 1 &&
        !e.ctrlKey &&
        !e.metaKey &&
        !e.altKey &&
        textareaRef.current
      ) {
        textareaRef.current.focus();
      }
    };

    const handlePaste = (e: ClipboardEvent) => {
      focusTextareaIfAppropriate(e.target as HTMLElement);
    };

    window.addEventListener("keydown", handleKeyDown);
    document.addEventListener("paste", handlePaste);

    return () => {
      window.removeEventListener("keydown", handleKeyDown);
      document.removeEventListener("paste", handlePaste);
    };
  }, [isStreaming, editingMessage, onCancelEdit, navigateToNextElement]);

  const handleSubmit = async () => {
    if (!message.content.trim() || isStreaming || isDownloading) return;

    // Prepare attachments for submission, excluding unsupported images
    const attachmentsToSend: FileAttachment[] = message.attachments
      .filter((att) => hasVisionCapability || !isImageFile(att.filename))
      .map((att) => ({
        filename: att.filename,
        data: att.data || new Uint8Array(0), // Empty data for existing files
      }));

    const useThink = modelSupportsThinkingLevels
      ? thinkLevel
      : supportsThinkToggling
        ? thinkEnabled
        : undefined;

    if (onSubmit) {
      onSubmit(message.content, {
        attachments: attachmentsToSend,
        index: undefined,
        think: useThink,
      });
    } else {
      sendMessageMutation({
        message: message.content,
        attachments: attachmentsToSend,
        think: useThink,
        onChatEvent: (event) => {
          if (event.eventName === "chat_created" && event.chatId) {
            navigate({
              to: "/c/$chatId",
              params: {
                chatId: event.chatId,
              },
            });
          }
        },
      });
    }

    // Clear composition after successful submission
    setMessage({
      content: "",
      attachments: [],
      fileErrors: [],
    });

    // Reset textarea height and refocus after submit
    setTimeout(() => {
      if (textareaRef.current) {
        textareaRef.current.style.height = "auto";
        textareaRef.current.focus();
      }
    }, 100);
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    // Handle Enter to submit
    if (e.key === "Enter" && !e.shiftKey && !isEditing) {
      e.preventDefault();
      if (!isStreaming && !isDownloading) {
        handleSubmit();
      }
      return;
    }

    // Handle Tab navigation
    if (e.key === "Tab") {
      e.preventDefault();
      const focusableElements = [
        modelSupportsThinkingLevels
          ? thinkingLevelButtonRef.current
          : thinkButtonRef.current,
        modelPickerRef.current,
        submitButtonRef.current,
      ].filter(Boolean);

      if (e.shiftKey) {
        // Shift+Tab: focus last focusable element
        const lastElement = focusableElements[focusableElements.length - 1];
        lastElement?.focus();
      } else {
        // Tab: focus first focusable element
        const firstElement = focusableElements[0];
        firstElement?.focus();
      }
      return;
    }
  };

  const handleCompositionStart = () => {
    if (compositionEndTimeoutRef.current) {
      window.clearTimeout(compositionEndTimeoutRef.current);
    }
    setIsEditing(true);
  };

  const handleCompositionEnd = () => {
    // Add a small delay to handle the timing issue where Enter keydown
    // fires immediately after composition end
    compositionEndTimeoutRef.current = window.setTimeout(() => {
      setIsEditing(false);
    }, 10);
  };

  const handleCancel = () => {
    cancelMessage(chatId);
  };

  const handleCancelEdit = () => {
    // Clear composition and call parent callback
    setMessage({
      content: "",
      attachments: [],
      fileErrors: [],
    });

    onCancelEdit?.();

    // Focus the textarea after canceling edit mode
    setTimeout(() => {
      textareaRef.current?.focus();
    }, 0);
  };

  const handleFileInputChange = async (
    e: React.ChangeEvent<HTMLInputElement>,
  ) => {
    const input = e.currentTarget;
    const files = Array.from(input.files ?? []);
    // Cleared at once, so choosing the same file again still counts.
    input.value = "";
    if (files.length === 0) return;
    const { validFiles, errors } = await processFiles(files, {
      selectedModel,
      hasVisionCapability,
    });
    if (validFiles.length > 0 || errors.length > 0) {
      handleFilesReceived(validFiles, errors);
    }
  };

  // Auto-resize textarea function
  const handleTextareaChange = (e: React.ChangeEvent<HTMLTextAreaElement>) => {
    setMessage((prev) => ({ ...prev, content: e.target.value }));

    // Reset height to auto to get the correct scrollHeight, then cap at 8 lines
    e.target.style.height = "auto";
    e.target.style.height = Math.min(e.target.scrollHeight, 24 * 8) + "px";
  };

  const handleFilesUpload = async () => {
    try {
      setFileUploadError(null);

      // Outside the app's own window (a browser, or a desktop without the
      // native picker) the page's own file input does the choosing.
      if (!window.webview?.selectMultipleFiles) {
        fileInputRef.current?.click();
        return;
      }
      const results = await window.webview.selectMultipleFiles();
      if (results && results.length > 0) {
        // Convert native dialog results to File objects
        const files = results
          .map((result: ImageData) => {
            if (result.dataURL) {
              // Convert dataURL back to File object
              const base64Data = result.dataURL.split(",")[1];
              const mimeType = result.dataURL.split(";")[0].split(":")[1];
              const binaryString = atob(base64Data);
              const bytes = new Uint8Array(binaryString.length);
              for (let i = 0; i < binaryString.length; i++) {
                bytes[i] = binaryString.charCodeAt(i);
              }

              const blob = new Blob([bytes], { type: mimeType });
              const file = new File([blob], result.filename, {
                type: mimeType,
              });
              return file;
            }
            return null;
          })
          .filter(Boolean) as File[];

        if (files.length > 0) {
          const { validFiles, errors } = await processFiles(files, {
            selectedModel,
            hasVisionCapability,
          });

          // Send processed files and errors to the same handler as FileUpload
          if (validFiles.length > 0 || errors.length > 0) {
            handleFilesReceived(validFiles, errors);
          }
        }
      }
    } catch (error) {
      console.error("Error selecting multiple files:", error);

      const errorEvent = new ErrorEvent({
        eventName: "error" as const,
        error:
          error instanceof Error ? error.message : "Failed to select files",
        code: "file_selection_error",
        details:
          "An error occurred while trying to open the file selection dialog. Please try again.",
      });

      setFileUploadError(errorEvent);
    }
  };
  return (
    <div className={`pb-3 px-3 ${hasMessages ? "mt-auto" : "my-auto"}`}>
      {chatId === "new" && (
        <div className="mb-8 flex justify-center">
          <CaravanStrip size={56} />
        </div>
      )}

      {/* File upload error message */}
      {fileUploadError && <ErrorMessage error={fileUploadError} />}
      <div
        className={clsx(
          "relative mx-auto flex w-full max-w-[720px] flex-col gap-3.5 rounded-xl border bg-field px-4 pt-3.5 pb-2.5 transition-[border-color,opacity] duration-200",
          ready && !replying ? "border-saffron-dim" : "border-line-strong",
          isDisabled ? "opacity-50" : "opacity-100",
        )}
      >
        {isDisabled && (
          // overlay to block interaction
          <div className="absolute inset-0 z-50 rounded-xl" />
        )}
        {editingMessage && (
          <p className="font-mono text-[11px] text-faint">
            Editing your message · Esc to cancel
          </p>
        )}
        {(message.attachments.length > 0 || message.fileErrors.length > 0) && (
          <div className="flex flex-wrap gap-2">
            {message.attachments.map((attachment, index) => {
              const isUnsupportedImage =
                !hasVisionCapability && isImageFile(attachment.filename);
              return (
                <AttachmentChip
                  key={attachment.id}
                  filename={attachment.filename}
                  image={
                    isImageFile(attachment.filename)
                      ? attachment.data || new Uint8Array(0)
                      : undefined
                  }
                  note={
                    isUnsupportedImage
                      ? "This model can't read images"
                      : attachment.data
                        ? formatFileSize(attachment.data.length)
                        : undefined
                  }
                  fault={isUnsupportedImage}
                  onRemove={() => removeFile(index)}
                />
              );
            })}
            {message.fileErrors.map((fileError, index) => (
              <AttachmentChip
                key={`error-${index}`}
                filename={fileError.filename}
                note={fileError.error}
                fault
                onRemove={() => removeFileError(index)}
              />
            ))}
          </div>
        )}

        <textarea
          ref={textareaRef}
          value={message.content}
          onChange={handleTextareaChange}
          placeholder={replying ? replyPlaceholder : placeholder}
          disabled={isDisabled}
          aria-label={placeholder}
          className={`allow-context-menu min-h-[24px] w-full resize-none overflow-y-auto border-none bg-transparent font-serif text-[15px] leading-[1.55] text-ink caret-saffron-bright outline-none placeholder:text-faint focus-visible:outline-none ${
            editingMessage ? "animate-fade-in" : ""
          }`}
          rows={1}
          onKeyDown={handleKeyDown}
          onCompositionStart={handleCompositionStart}
          onCompositionEnd={handleCompositionEnd}
        />

        {/* Controls */}
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={handleFilesUpload}
            disabled={isDisabled}
            className="flex h-7 w-7 items-center justify-center rounded-md font-mono text-[15px] text-muted transition-colors hover:bg-line-soft hover:text-ink-2"
            title="Add files"
            aria-label="Add files"
          >
            +
          </button>
          {replying ? (
            <span className="ml-1 flex items-center gap-2.5" role="status">
              <CaravanLoader size="xs" />
              <span className="font-mono text-[11px] text-muted">
                {isDownloading ? "Getting the model" : "Writing"}
              </span>
            </span>
          ) : modelSupportsThinkingLevels ? (
            <ThinkButton
              mode="thinkingLevel"
              ref={thinkingLevelButtonRef}
              isVisible
              currentLevel={thinkLevel}
              onLevelChange={setThinkingLevel}
              onDropdownToggle={handleThinkingLevelDropdownToggle}
            />
          ) : supportsThinkToggling ? (
            <ThinkButton
              mode="think"
              ref={thinkButtonRef}
              isVisible
              isActive={thinkEnabled}
              onToggle={() => {
                setSettings({ ThinkEnabled: !thinkEnabled });
              }}
            />
          ) : null}

          <div className="relative z-20 ml-auto flex items-center gap-2">
            {!group && (
              <ModelPicker
                ref={modelPickerRef}
                chatId={chatId}
                onModelSelect={focusChatFormInput}
                onEscape={focusChatFormInput}
                isDisabled={isDisabled}
                onDropdownToggle={handleModelPickerDropdownToggle}
              />
            )}
            {replying ? (
              <button
                ref={submitButtonRef}
                type="button"
                onClick={handleCancel}
                aria-label="Stop"
                title="Stop"
                className="group/stop flex h-[30px] w-[30px] items-center justify-center rounded-full border-[1.5px] border-muted transition-colors hover:border-ink"
              >
                <span className="h-[9px] w-[9px] rounded-[1.5px] bg-ink" />
              </button>
            ) : (
              <button
                ref={submitButtonRef}
                type="button"
                onClick={handleSubmit}
                disabled={!ready}
                aria-label="Send"
                title="Send"
                className={clsx(
                  "flex h-[30px] w-[30px] items-center justify-center rounded-full font-mono text-[13px] transition-colors",
                  ready
                    ? "bg-saffron font-semibold text-on-saffron hover:bg-saffron-bright"
                    : "cursor-default bg-line text-faint",
                )}
              >
                ↑
              </button>
            )}
          </div>
        </div>
      </div>

      {chatId === "new" &&
        !editingMessage &&
        message.content === "" &&
        message.attachments.length === 0 && (
          <div className="mx-auto mt-4 flex max-w-[720px] flex-wrap justify-center gap-2">
            {starters.map((s, i) => (
              <button
                key={s.label}
                type="button"
                disabled={isDisabled}
                style={{ animationDelay: `${120 + i * 50}ms` }}
                onClick={() => {
                  setMessage((prev) => ({ ...prev, content: s.text }));
                  requestAnimationFrame(() => {
                    const ta = textareaRef.current;
                    if (!ta) return;
                    ta.focus();
                    ta.setSelectionRange(s.text.length, s.text.length);
                  });
                }}
                className="k-rise rounded-full border border-line px-3.5 py-1.5 font-serif text-[13px] text-ink-2 transition-colors hover:border-line-strong hover:bg-card hover:text-ink disabled:opacity-40"
              >
                {s.label}
              </button>
            ))}
          </div>
        )}

      <p className="mx-auto mt-2.5 max-w-[720px] text-center font-mono text-[10.5px] text-faint">
        {replying
          ? "Stop anytime. What's written so far is kept."
          : ready
            ? "Enter to send · Shift + Enter for a new line"
            : group
              ? "Your chats stay on your group's computers."
              : "Your chats stay on this computer."}
      </p>

      {/* Hidden file input for fallback */}
      <input
        ref={fileInputRef}
        type="file"
        accept="*/*"
        multiple
        onChange={handleFileInputChange}
        className="hidden"
      />
    </div>
  );
}

export default ChatForm;
