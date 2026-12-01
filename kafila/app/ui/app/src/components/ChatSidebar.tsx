import { useChats } from "@/hooks/useChats";
import { useRenameChat } from "@/hooks/useRenameChat";
import { useDeleteChat } from "@/hooks/useDeleteChat";
import { useQueryClient } from "@tanstack/react-query";
import { getChat } from "@/api";
import { Link } from "@/components/ui/link";
import { useState, useRef, useEffect, useCallback, useMemo } from "react";
import { ChatsResponse } from "@/gotypes";
import { Link as RouterLink } from "@tanstack/react-router";
import clsx from "clsx";
import { AvatarStack } from "@/components/kit/Avatar";
import { Label } from "@/components/kit/Label";
import { useGroups } from "@/hooks/useGroups";
import {
  dateBucket,
  liveGroup,
  memberTone,
  phaseOf,
  type DateBucket,
} from "@/lib/groups";
import type { SessionInfo } from "@/gotypes";

// there's a hidden debug feature to copy a chat's data to the clipboard by
// holding shift and clicking this many times within this many seconds
const DEBUG_SHIFT_CLICKS_REQUIRED = 5;
const DEBUG_SHIFT_CLICK_WINDOW_MS = 7000; // 7 seconds
interface ChatSidebarProps {
  currentChatId?: string;
}

export function ChatSidebar({ currentChatId }: ChatSidebarProps) {
  const { data, isLoading, error } = useChats();
  const queryClient = useQueryClient();
  const renameMutation = useRenameChat();
  const deleteMutation = useDeleteChat();
  const [editingChatId, setEditingChatId] = useState<string | null>(null);
  const [editValue, setEditValue] = useState("");
  const inputRef = useRef<HTMLInputElement>(null);
  const [shiftClicks, setShiftClicks] = useState<Record<string, number[]>>({});
  const [copiedChatId, setCopiedChatId] = useState<string | null>(null);

  const handleMouseEnter = useCallback(
    (chatId: string) => {
      queryClient.prefetchQuery({
        queryKey: ["chat", chatId],
        queryFn: () => getChat(chatId),
        staleTime: 1500,
      });
    },
    [queryClient],
  );

  const startEditing = useCallback((chatId: string, currentTitle: string) => {
    setEditingChatId(chatId);
    setEditValue(currentTitle);
  }, []);

  const saveRename = useCallback(async () => {
    if (!editingChatId || !editValue.trim()) {
      setEditingChatId(null);
      return;
    }

    const newTitle = editValue.trim();
    const chatId = editingChatId;

    // Exit edit mode immediately to prevent flash
    setEditingChatId(null);
    setEditValue("");

    // Optimistically update the cache
    queryClient.setQueryData(
      ["chats"],
      (oldData: ChatsResponse | undefined) => {
        if (!oldData?.chatInfos) return oldData;
        return {
          ...oldData,
          chatInfos: oldData.chatInfos.map((chat) =>
            chat.id === chatId ? { ...chat, title: newTitle } : chat,
          ),
        };
      },
    );

    try {
      await renameMutation.mutateAsync({
        chatId: chatId,
        title: newTitle,
      });
      // eslint-disable-next-line @typescript-eslint/no-unused-vars
    } catch (error: unknown) {
      // Revert optimistic update on error
      queryClient.invalidateQueries({ queryKey: ["chats"] });
    }
  }, [editingChatId, editValue, renameMutation, queryClient]);

  useEffect(() => {
    if (editingChatId && inputRef.current) {
      inputRef.current.focus();
      inputRef.current.select();
    }
  }, [editingChatId]);

  useEffect(() => {
    const handleClickOutside = (event: MouseEvent) => {
      if (
        inputRef.current &&
        !inputRef.current.contains(event.target as Node)
      ) {
        saveRename();
      }
    };

    if (editingChatId) {
      document.addEventListener("mousedown", handleClickOutside);
      return () => {
        document.removeEventListener("mousedown", handleClickOutside);
      };
    }
  }, [editingChatId, editValue, saveRename]);

  const sortedChats = useMemo(() => {
    if (!data?.chatInfos) return [];
    return [...data.chatInfos].sort((a, b) => {
      const comparison = b.updatedAt.getTime() - a.updatedAt.getTime();
      if (comparison === 0) {
        return b.id.localeCompare(a.id);
      }
      return comparison;
    });
  }, [data?.chatInfos]);

  // Finding a chat: ⌘K (Ctrl+K elsewhere) goes to the search box.
  const [query, setQuery] = useState("");
  const searchRef = useRef<HTMLInputElement>(null);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        searchRef.current?.focus();
        searchRef.current?.select();
      }
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, []);

  // Chats by when they were last touched, newest first.
  const chatGroups = useMemo(() => {
    const order: DateBucket[] = ["Today", "Yesterday", "This week", "Earlier"];
    const now = new Date();
    const q = query.trim().toLowerCase();
    const found = q
      ? sortedChats.filter((c) =>
          `${c.title} ${c.userExcerpt}`.toLowerCase().includes(q),
        )
      : sortedChats;
    return order
      .map((name) => ({
        name,
        chats: found.filter((c) => dateBucket(c.updatedAt, now) === name),
      }))
      .filter((group) => group.chats.length > 0);
  }, [sortedChats, query]);

  const { data: groups } = useGroups();
  const live = groups ? liveGroup(groups) : undefined;
  const chatInGroup = live && phaseOf(live) === "running";

  const handleDeleteChat = useCallback(
    async (chatId: string) => {
      const confirmed = window.confirm(
        `Are you sure you want to remove this chat?`,
      );

      if (!confirmed) return;

      try {
        await deleteMutation.mutateAsync(chatId);
      } catch (error) {
        console.error("Failed to delete chat:", error);
      }
    },
    [deleteMutation],
  );

  // implementation of the hidden debug feature to copy a chat's data to the clipboard
  const handleShiftClick = useCallback(
    async (e: React.MouseEvent, chatId: string) => {
      if (!e.shiftKey) return false;

      e.preventDefault();
      const now = Date.now();

      const clicks = shiftClicks[chatId] || [];
      const recentClicks = clicks.filter(
        (timestamp) => now - timestamp < DEBUG_SHIFT_CLICK_WINDOW_MS,
      );
      recentClicks.push(now);

      setShiftClicks((prev) => ({
        ...prev,
        [chatId]: recentClicks,
      }));

      if (recentClicks.length >= DEBUG_SHIFT_CLICKS_REQUIRED) {
        try {
          const chatData = await getChat(chatId);
          const jsonString = JSON.stringify(chatData, null, 2);
          await navigator.clipboard.writeText(jsonString);

          // visual feedback
          setCopiedChatId(chatId);
          setTimeout(() => setCopiedChatId(null), 2000);

          setShiftClicks((prev) => ({
            ...prev,
            [chatId]: [],
          }));
        } catch (error) {
          console.error("Failed to copy chat data:", error);
        }
      }

      return true;
    },
    [shiftClicks],
  );

  const handleContextMenu = useCallback(
    async (_: React.MouseEvent, chatId: string, chatTitle: string) => {
      const selectedAction = await window.menu([
        { label: "Rename", enabled: true },
        { label: "Delete", enabled: true },
      ]);

      if (selectedAction === "Rename") {
        startEditing(chatId, chatTitle);
      } else if (selectedAction === "Delete") {
        handleDeleteChat(chatId);
      }
    },
    [startEditing, handleDeleteChat],
  );

  return (
    <nav
      aria-busy={isLoading || undefined}
      className="flex flex-1 flex-col min-h-0 select-none"
    >
      <header className="px-3.5 pt-[18px] pb-2">
        <RouterLink
          to="/c/$chatId"
          params={{ chatId: "new" }}
          search={chatInGroup ? { group: live.session.id } : {}}
          draggable={false}
          className="flex w-full items-center gap-2 rounded-md border border-line-strong px-3 py-2 font-mono text-xs text-ink-2 hover:border-muted hover:text-ink"
        >
          <span aria-hidden>+</span> New chat
        </RouterLink>
        <div className="relative mt-2">
          <input
            ref={searchRef}
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Escape") {
                setQuery("");
                e.currentTarget.blur();
              }
            }}
            placeholder="Search chats"
            aria-label="Search chats"
            className="w-full rounded-md border border-transparent bg-transparent px-3 py-1.5 font-serif text-[13px] text-ink placeholder:text-faint hover:border-line focus:border-line-strong focus:bg-field focus:outline-none"
          />
          {!query && (
            <kbd className="pointer-events-none absolute top-1/2 right-2.5 -translate-y-1/2 font-mono text-[10px] text-faint">
              {/mac/i.test(navigator.platform) ? "⌘K" : "Ctrl K"}
            </kbd>
          )}
        </div>
      </header>
      <div className="flex flex-1 flex-col px-3.5 py-1 overflow-y-auto overscroll-auto scrollbar-gutter">
        {error ? (
          <div className="px-2 pt-4 font-serif text-sm text-fault">
            Couldn't load your chats
          </div>
        ) : query && chatGroups.length === 0 ? (
          <p className="px-2.5 pt-3 font-serif text-[13px] text-muted">
            No chats match “{query.trim()}”.
          </p>
        ) : (
          <div className="flex flex-col gap-4 pt-3">
            {chatGroups.map((group) => (
              <div key={group.name} className="flex flex-col gap-0.5">
                <Label className="px-2.5 py-1 text-[10px]">{group.name}</Label>
                {group.chats.map((chat) => (
                  <div
                    key={chat.id}
                    className={clsx(
                      "allow-context-menu relative flex items-center rounded-md font-serif text-sm hover:bg-raised",
                      chat.id === currentChatId
                        ? "bg-raised text-ink"
                        : "text-ink-2",
                    )}
                    onMouseEnter={() => handleMouseEnter(chat.id)}
                    onContextMenu={(e) =>
                      handleContextMenu(
                        e,
                        chat.id,
                        chat.title ||
                          chat.userExcerpt ||
                          chat.createdAt.toLocaleString(),
                      )
                    }
                  >
                    {editingChatId === chat.id ? (
                      <div className="flex-1 flex items-center min-w-0 px-2.5 py-2 bg-raised text-ink rounded-md">
                        <span className="truncate w-full">
                          <input
                            ref={inputRef}
                            type="text"
                            value={editValue}
                            onChange={(e) => setEditValue(e.target.value)}
                            onKeyDown={(e) => {
                              if (e.key === "Enter") {
                                e.preventDefault();
                                saveRename();
                              } else if (e.key === "Escape") {
                                setEditingChatId(null);
                                setEditValue("");
                              }
                            }}
                            className="bg-transparent border-0 focus:outline-none w-full"
                            style={{
                              font: "inherit",
                              lineHeight: "inherit",
                              padding: 0,
                              margin: 0,
                            }}
                          />
                        </span>
                      </div>
                    ) : (
                      <Link
                        to="/c/$chatId"
                        params={{ chatId: chat.id }}
                        className="flex-1 flex items-center min-w-0 px-2.5 py-2 select-none"
                        onClick={(e) => {
                          handleShiftClick(e, chat.id);
                        }}
                        draggable={false}
                      >
                        <span className="truncate">
                          {chat.title ||
                            chat.userExcerpt ||
                            chat.createdAt.toLocaleString()}
                        </span>
                        {copiedChatId === chat.id && (
                          <span className="ml-2 text-xs text-ok">Copied!</span>
                        )}
                      </Link>
                    )}
                  </div>
                ))}
              </div>
            ))}
          </div>
        )}
      </div>
      <footer className="flex flex-col gap-2 px-3.5 pt-2 pb-3.5">
        {live ? (
          <GroupCard group={live} />
        ) : (
          <RouterLink
            to="/"
            draggable={false}
            className="rounded-lg border border-dashed border-line-strong px-3.5 py-3 font-serif text-sm text-ink-2 hover:text-ink"
          >
            Start or join a group
          </RouterLink>
        )}
      </footer>
    </nav>
  );
}

/** The group this computer is in, at the foot of the sidebar. */
export function GroupCard({ group }: { group: SessionInfo }) {
  const phase = phaseOf(group);
  const paused = phase === "paused";
  const members = group.snapshot?.members ?? [];
  const status =
    phase === "running"
      ? "everyone can chat"
      : paused
        ? "paused"
        : phase === "lobby"
          ? "waiting to start"
          : "getting ready";
  return (
    <RouterLink
      to="/group/$id"
      params={{ id: group.session.id }}
      draggable={false}
      className={clsx(
        "block rounded-lg border bg-card px-3.5 py-3 hover:bg-card-hover",
        paused ? "border-fault-line" : "border-line",
      )}
    >
      <div className="flex items-center gap-2">
        <span
          aria-hidden
          className={clsx(
            "h-2 w-2 shrink-0 rounded-full",
            phase === "running" ? "bg-ok" : paused ? "bg-fault" : "bg-muted",
          )}
        />
        <span className="truncate font-serif text-sm text-ink">
          {group.snapshot?.group || group.session.name || "Your group"}
        </span>
      </div>
      <div className="mt-2 flex items-center justify-between gap-2">
        <AvatarStack
          people={members.map((m) => ({ name: m.name, tone: memberTone(m) }))}
        />
        <span
          className={clsx(
            "font-mono text-[11px]",
            paused ? "text-fault" : "text-faint",
          )}
        >
          {status}
        </span>
      </div>
    </RouterLink>
  );
}
