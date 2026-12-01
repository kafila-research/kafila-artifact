import MessageList from "./MessageList";
import ChatForm from "./ChatForm";
import { FileUpload } from "./FileUpload";
import {
  useChat,
  useSendMessage,
  useIsStreaming,
  useIsWaitingForLoad,
  useDownloadProgress,
  useChatError,
} from "@/hooks/useChats";
import { useHealth } from "@/hooks/useHealth";
import { useMessageAutoscroll } from "@/hooks/useMessageAutoscroll";
import {
  useState,
  useEffect,
  useLayoutEffect,
  useRef,
  useCallback,
  useMemo,
} from "react";
import { useQueryClient } from "@tanstack/react-query";
import { useNavigate } from "@tanstack/react-router";
import { useSelectedModel } from "@/hooks/useSelectedModel";
import { useHasVisionCapability } from "@/hooks/useModelCapabilities";
import { Message, type SessionInfo } from "@/gotypes";
import { Link } from "@tanstack/react-router";
import { PausedCard } from "@/components/group/PausedCard";
import { useCatalogue } from "@/hooks/useGroups";
import { phaseOf } from "@/lib/groups";
import { useSettings } from "@/hooks/useSettings";

export default function Chat({
  chatId,
  group,
}: {
  chatId: string;
  // The group this chat runs on, when it runs on one.
  group?: SessionInfo;
}) {
  const queryClient = useQueryClient();
  const navigate = useNavigate();
  const chatQuery = useChat(chatId === "new" ? "" : chatId);
  const chatErrorQuery = useChatError(chatId === "new" ? "" : chatId);
  const { selectedModel } = useSelectedModel(chatId);
  const hasVisionCapability = useHasVisionCapability(
    group ? undefined : selectedModel?.model,
  );
  const { isHealthy } = useHealth();

  const [editingMessage, setEditingMessage] = useState<{
    content: string;
    index: number;
    originalMessage: Message;
  } | null>(null);
  const prevChatIdRef = useRef<string>(chatId);

  const chatFormCallbackRef = useRef<
    | ((
        files: Array<{ filename: string; data: Uint8Array; type?: string }>,
        errors: Array<{ filename: string; error: string }>,
      ) => void)
    | null
  >(null);

  const handleFilesReceived = useCallback(
    (
      callback: (
        files: Array<{
          filename: string;
          data: Uint8Array;
          type?: string;
        }>,
        errors: Array<{ filename: string; error: string }>,
      ) => void,
    ) => {
      chatFormCallbackRef.current = callback;
    },
    [],
  );

  const handleFilesProcessed = useCallback(
    (
      files: Array<{ filename: string; data: Uint8Array; type?: string }>,
      errors: Array<{ filename: string; error: string }> = [],
    ) => {
      chatFormCallbackRef.current?.(files, errors);
    },
    [],
  );

  const chatMessages = chatQuery?.data?.chat?.messages;
  const messages = useMemo(() => chatMessages ?? [], [chatMessages]);
  const chatError = chatErrorQuery.data;
  const isStreaming = useIsStreaming(chatId);
  const isWaitingForLoad = useIsWaitingForLoad(chatId);
  const downloadProgress = useDownloadProgress(chatId);
  const isDownloadingModel = downloadProgress && !downloadProgress.done;
  const { data: catalogue } = useCatalogue();
  const phase = group ? phaseOf(group) : undefined;
  const groupModel = group
    ? group.snapshot?.model || group.session.model
    : undefined;
  const isDisabled = !isHealthy || (!!group && phase !== "running");

  // Asking again sends the prompt before a reply as it was, thinking as the
  // chat is set to think now.
  const { settings } = useSettings();
  const chatModel = groupModel ?? selectedModel?.model;
  const thinkMode = catalogue?.find((m) => m.name === chatModel)?.think_mode;
  const think =
    thinkMode === "levels"
      ? settings.thinkLevel && settings.thinkLevel !== "none"
        ? settings.thinkLevel
        : "medium"
      : thinkMode === "toggle"
        ? settings.thinkEnabled
        : undefined;

  // Clear editing state when navigating to a different chat
  useEffect(() => {
    setEditingMessage(null);
  }, [chatId]);

  const sendMessageMutation = useSendMessage(chatId);

  const { containerRef, handleNewUserMessage, spacerHeight } =
    useMessageAutoscroll({
      messages,
      isStreaming,
      chatId,
    });

  // Someone reading back up a long chat can jump to where it has got to.
  const [awayFromEnd, setAwayFromEnd] = useState(false);
  const hasMessages = messages.length > 0;
  // Measured to the last message, not the end of the scroll area, which has
  // room kept below a reply.
  const measureAway = useCallback(() => {
    const el = containerRef.current;
    const items = el?.querySelectorAll("[data-message-index]");
    const last = items?.[items.length - 1] as HTMLElement | undefined;
    if (!el || !last) return setAwayFromEnd(false);
    const past =
      last.getBoundingClientRect().bottom - el.getBoundingClientRect().bottom;
    setAwayFromEnd(past > 240);
  }, [containerRef]);
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    el.addEventListener("scroll", measureAway, { passive: true });
    return () => el.removeEventListener("scroll", measureAway);
  }, [containerRef, chatId, hasMessages, measureAway]);

  // A reply being written is followed as it grows past the window, until
  // the person scrolls up to read; coming back down to the latest words
  // follows again.
  const following = useRef(true);
  const latestBottom = useCallback(() => {
    const el = containerRef.current;
    const items = el?.querySelectorAll("[data-message-index]");
    const last = items?.[items.length - 1] as HTMLElement | undefined;
    if (!el || !last) return 0;
    // Past the bottom of the window by this much, less a little room.
    return (
      last.getBoundingClientRect().bottom -
      el.getBoundingClientRect().bottom +
      32
    );
  }, [containerRef]);
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const up = () => {
      following.current = false;
    };
    const onWheel = (e: WheelEvent) => {
      if (e.deltaY < 0) up();
    };
    const onKey = (e: KeyboardEvent) => {
      if (["PageUp", "ArrowUp", "Home"].includes(e.key)) up();
    };
    const onScroll = () => {
      if (latestBottom() <= 40) following.current = true;
    };
    el.addEventListener("wheel", onWheel, { passive: true });
    el.addEventListener("touchmove", up, { passive: true });
    el.addEventListener("keydown", onKey);
    el.addEventListener("scroll", onScroll, { passive: true });
    return () => {
      el.removeEventListener("wheel", onWheel);
      el.removeEventListener("touchmove", up);
      el.removeEventListener("keydown", onKey);
      el.removeEventListener("scroll", onScroll);
    };
  }, [containerRef, chatId, hasMessages, latestBottom]);
  useLayoutEffect(() => {
    const el = containerRef.current;
    if (el && isStreaming && following.current) {
      const past = latestBottom();
      if (past > 0) el.scrollTop += past;
    }
    // Text can arrive without a scroll, so whether the view is away from the
    // latest words is measured again after each change.
    const frame = requestAnimationFrame(measureAway);
    return () => cancelAnimationFrame(frame);
  }, [messages, isStreaming, containerRef, latestBottom, measureAway]);

  const toLatest = () => {
    const el = containerRef.current;
    following.current = true;
    el?.scrollTo({ top: el.scrollHeight, behavior: "smooth" });
  };

  // Scroll to bottom only when switching to a different existing chat
  useLayoutEffect(() => {
    // Only scroll if the chatId actually changed (not just messages updating)
    if (
      prevChatIdRef.current !== chatId &&
      containerRef.current &&
      messages.length > 0 &&
      chatId !== "new"
    ) {
      // Always scroll to the bottom when opening a chat
      containerRef.current.scrollTop = containerRef.current.scrollHeight;
    }
    prevChatIdRef.current = chatId;
  }, [chatId, messages.length]);

  // Simplified submit handler - ChatForm handles all the attachment logic
  const handleChatFormSubmit = (
    message: string,
    options: {
      attachments?: Array<{ filename: string; data: Uint8Array }>;
      index?: number;
      think?: boolean | string;
    },
  ) => {
    // Clear any existing errors when sending a new message
    sendMessageMutation.reset();
    if (chatError) {
      clearChatError();
    }

    // Prepare attachments for backend
    const allAttachments = (options.attachments || []).map((att) => ({
      filename: att.filename,
      data: att.data.length === 0 ? new Uint8Array(0) : att.data,
    }));

    sendMessageMutation.mutate({
      message,
      attachments: allAttachments,
      index: editingMessage ? editingMessage.index : options.index,
      think: options.think,
      group: group
        ? {
            sessionId: chatId === "new" ? group.session.id : undefined,
            model: groupModel ?? "",
          }
        : undefined,
      onChatEvent: (event) => {
        if (event.eventName === "chat_created" && event.chatId) {
          navigate({
            to: "/c/$chatId",
            params: {
              chatId: event.chatId,
            },
            // Until the chat loads, the group it is in comes from here.
            search: group ? { group: group.session.id } : {},
          });
        }
      },
    });

    // Clear edit mode after submission
    setEditingMessage(null);
    following.current = true;
    handleNewUserMessage();
  };

  const handleRetry = (replyIndex: number) => {
    let prompt = replyIndex - 1;
    while (prompt >= 0 && messages[prompt].role !== "user") prompt--;
    if (prompt < 0 || isStreaming || isDisabled) return;
    const asked = messages[prompt];
    handleChatFormSubmit(asked.content, {
      index: prompt,
      think,
      attachments: (asked.attachments ?? []).map((a) => ({
        filename: a.filename,
        data: new Uint8Array(0),
      })),
    });
  };

  const handleEditMessage = (content: string, index: number) => {
    setEditingMessage({
      content,
      index,
      originalMessage: messages[index],
    });
  };

  const handleCancelEdit = () => {
    setEditingMessage(null);
    if (chatError) {
      clearChatError();
    }
  };

  const clearChatError = () => {
    queryClient.setQueryData(
      ["chatError", chatId === "new" ? "" : chatId],
      null,
    );
  };

  const isWindows = navigator.platform.toLowerCase().includes("win");

  // Every chat runs in a group, a model on this computer in a group of one,
  // so outside one there is nothing to answer: it says so and where to go,
  // rather than taking a message that goes nowhere.
  const groupNotice = !group ? (
    <div className="mx-auto mb-4 w-full max-w-[720px] rounded-xl border border-line bg-card px-5 py-4 font-serif text-[15px] text-ink-2">
      Chats run in a group, even one with only this computer in it.{" "}
      <Link
        to="/"
        className="font-mono text-[13px] text-ink underline decoration-line-strong underline-offset-4"
      >
        Start or join a group
      </Link>
    </div>
  ) : phase === "paused" ? (
    <div className="flex justify-center px-6 pb-4">
      <PausedCard info={group} catalogue={catalogue} />
    </div>
  ) : phase !== "running" ? (
    <div className="mx-auto mb-4 w-full max-w-[720px] rounded-xl border border-line bg-card px-5 py-4 font-serif text-[15px] text-ink-2">
      {phase === "ended" || phase === "failed"
        ? "This group has ended. Its chats stay here for you to read."
        : "The group is getting ready. You can chat once it's running."}{" "}
      <Link
        to="/group/$id"
        params={{ id: group.session.id }}
        className="font-mono text-[13px] text-ink underline decoration-line-strong underline-offset-4"
      >
        See the group
      </Link>
    </div>
  ) : null;
  const readOnly = !group || phase === "ended" || phase === "failed";
  const groupForm = group ? { model: groupModel ?? "" } : undefined;

  return chatId === "new" || chatQuery ? (
    <FileUpload
      onFilesAdded={handleFilesProcessed}
      selectedModel={selectedModel}
      hasVisionCapability={hasVisionCapability}
    >
      {chatId === "new" ? (
        <div className="relative flex min-h-0 flex-1 flex-col justify-center">
          <div className="px-6">
            {groupNotice}
            {!readOnly && (
              <ChatForm
                group={groupForm}
                hasMessages={false}
                onSubmit={handleChatFormSubmit}
                chatId={chatId}
                autoFocus={true}
                editingMessage={editingMessage}
                onCancelEdit={handleCancelEdit}
                isDownloadingModel={isDownloadingModel}
                isDisabled={isDisabled}
                onFilesReceived={handleFilesReceived}
              />
            )}
          </div>
        </div>
      ) : (
        <main className="relative flex min-h-0 w-full flex-1 flex-col allow-context-menu select-none">
          <section
            key={chatId} // This key forces React to recreate the element when chatId changes
            ref={containerRef}
            className={`flex-1 overflow-y-auto overscroll-contain relative min-h-0 select-none ${isWindows ? "pt-4" : "pt-8"}`}
          >
            <MessageList
              messages={messages}
              spacerHeight={spacerHeight}
              isWaitingForLoad={isWaitingForLoad}
              isStreaming={isStreaming}
              downloadProgress={downloadProgress}
              onEditMessage={(content: string, index: number) => {
                handleEditMessage(content, index);
              }}
              editingMessageIndex={editingMessage?.index}
              error={chatError}
              onRetry={readOnly || isDisabled ? undefined : handleRetry}
              thinks={!!think}
            />
          </section>

          <div className="flex-shrink-0 sticky bottom-0 z-20 bg-window">
            <button
              type="button"
              onClick={toLatest}
              aria-label="Jump to the latest message"
              tabIndex={awayFromEnd ? 0 : -1}
              className={`absolute -top-12 left-1/2 flex h-8 w-8 -translate-x-1/2 items-center justify-center rounded-full border border-line-strong bg-card font-mono text-sm text-ink-2 shadow-lg shadow-black/30 transition-all duration-200 hover:text-ink ${
                awayFromEnd
                  ? "translate-y-0 opacity-100"
                  : "pointer-events-none translate-y-2 opacity-0"
              }`}
            >
              ↓
            </button>
            {groupNotice}
            {!readOnly && (
              <ChatForm
                group={groupForm}
                hasMessages={messages.length > 0}
                onSubmit={handleChatFormSubmit}
                chatId={chatId}
                autoFocus={true}
                editingMessage={editingMessage}
                onCancelEdit={handleCancelEdit}
                isDisabled={isDisabled}
                isDownloadingModel={isDownloadingModel}
                onFilesReceived={handleFilesReceived}
              />
            )}
          </div>
        </main>
      )}
    </FileUpload>
  ) : (
    <div>Loading...</div>
  );
}
