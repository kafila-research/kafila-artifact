import { createFileRoute, redirect } from "@tanstack/react-router";
import { useChat } from "@/hooks/useChats";
import Chat from "@/components/Chat";
import { getChat } from "@/api";
import { AppNav } from "@/components/layout/AppNav";
import { SidebarLayout } from "@/components/layout/layout";
import { ChatSidebar } from "@/components/ChatSidebar";
import { useCatalogue, useGroup } from "@/hooks/useGroups";
import type { SessionInfo } from "@/gotypes";
import { Loading } from "@/components/brand/CaravanLoader";
import { requireUnlocked } from "@/lib/unlock";
import clsx from "clsx";
import { CopyChatButton } from "@/components/MessageActions";
import { modelTitle, phaseOf } from "@/lib/groups";
import { chatAsMarkdown } from "@/lib/chatExport";

export const Route = createFileRoute("/c/$chatId")({
  component: RouteComponent,
  // A new chat in a group names the group; after its first message the
  // chat itself remembers.
  validateSearch: (search: Record<string, unknown>): { group?: string } =>
    typeof search.group === "string" ? { group: search.group } : {},
  beforeLoad: ({ params }) => {
    if (params.chatId === "launch") {
      throw redirect({
        to: "/c/$chatId",
        params: { chatId: "new" },
        mask: { to: "/" },
      });
    }
  },
  loader: async ({ context, params }) => {
    await requireUnlocked(context.queryClient);
    if (params.chatId !== "new") {
      context.queryClient.ensureQueryData({
        queryKey: ["chat", params.chatId],
        queryFn: () => getChat(params.chatId),
        staleTime: 1500,
      });
    }
  },
});

function ChatBar({ chatId, group }: { chatId: string; group?: SessionInfo }) {
  const { data: catalogue } = useCatalogue();
  const { data: chat } = useChat(chatId === "new" ? "" : chatId);
  // A chat's model is its group's; one outside a group has none to show.
  const model = group ? group.snapshot?.model || group.session.model : "";
  if (!model)
    return (
      <div className="ml-auto flex items-center">
        <AppNav here="chats" />
      </div>
    );
  const title = modelTitle(model, catalogue);
  const messages = chat?.chat?.messages ?? [];
  return (
    <div className="flex flex-1 items-center justify-between gap-3">
      <span className="truncate font-serif text-[15px] font-semibold text-ink">
        {title}
      </span>
      <div className="flex shrink-0 items-center gap-4">
        {/* Where it runs is a fact, so it reads as one: a dot and words. */}
        <span className="flex items-center gap-2 font-serif text-[13px] text-muted">
          <span
            aria-hidden
            className={clsx(
              "h-1.5 w-1.5 rounded-full",
              group && phaseOf(group) !== "running" ? "bg-fault" : "bg-ok",
            )}
          />
          Running on your group
        </span>
        {messages.length > 0 && (
          <CopyChatButton
            text={chatAsMarkdown(chat?.chat?.title, messages, title)}
          />
        )}
        <AppNav here="chats" />
      </div>
    </div>
  );
}

function RouteComponent() {
  const { chatId } = Route.useParams();
  const search = Route.useSearch();

  const {
    data: chatData,
    isLoading: chatLoading,
    error: chatError,
  } = useChat(chatId === "new" ? "" : chatId);

  const groupId =
    chatId === "new"
      ? search.group
      : chatData?.chat?.session_id || search.group || undefined;
  const { data: group } = useGroup(groupId);
  const waitingForGroup = !!groupId && !group;

  const layout = (body: React.ReactNode) => (
    <SidebarLayout
      sidebar={<ChatSidebar currentChatId={chatId} />}
      header={<ChatBar chatId={chatId} group={group} />}
    >
      {body}
    </SidebarLayout>
  );

  if (chatId === "new") {
    return layout(
      waitingForGroup ? null : <Chat chatId={chatId} group={group} />,
    );
  }
  if (chatLoading || waitingForGroup) {
    return layout(<Loading label="Opening your chat" />);
  }
  if (chatError) {
    return layout(
      <div className="p-6 font-serif text-fault">Couldn't open this chat.</div>,
    );
  }
  if (!chatData) {
    return layout(
      <div className="p-6 font-serif text-muted">Chat not found.</div>,
    );
  }
  return layout(<Chat chatId={chatId} group={group} />);
}
