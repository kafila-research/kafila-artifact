import { useNavigate } from "@tanstack/react-router";
import { BarButton } from "@/components/layout/layout";
import { useGroups, useMachine } from "@/hooks/useGroups";
import { appUnlocked } from "@/lib/groups";

/**
 * Where the app goes from any of its screens, always in the same place: the
 * end of the row under the title bar, or of the chat's header. Every screen
 * used to say this its own way, so a person who went to Settings from one
 * screen and came back to another found the way there gone.
 *
 * Chats and Settings come after the first group, as they always have; here
 * is the screen a person is on, which is not offered as somewhere to go.
 */
export function AppNav({ here }: { here?: "chats" }) {
  const navigate = useNavigate();
  const { data: groups } = useGroups();
  const { data: machine } = useMachine();
  return (
    <AppNavView
      unlocked={appUnlocked(groups, machine?.machine)}
      here={here}
      onChats={() => navigate({ to: "/c/$chatId", params: { chatId: "new" } })}
      onSettings={() => navigate({ to: "/settings" })}
    />
  );
}

export function AppNavView({
  unlocked,
  here,
  onChats,
  onSettings,
}: {
  unlocked: boolean;
  here?: "chats";
  onChats?: () => void;
  onSettings?: () => void;
}) {
  if (!unlocked) return null;
  return (
    <>
      {here !== "chats" && <BarButton onClick={onChats}>Chats</BarButton>}
      <BarButton onClick={onSettings}>Settings</BarButton>
    </>
  );
}
