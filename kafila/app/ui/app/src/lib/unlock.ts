import type { QueryClient } from "@tanstack/react-query";
import { redirect } from "@tanstack/react-router";
import { groupKeys } from "@/hooks/useGroups";
import { getGroups, getMachine } from "@/lib/groups-api";
import { appUnlocked } from "@/lib/groups";

/**
 * Sends a computer that has not yet been in a group back to the welcome
 * screen: chats and Settings come after the first group.
 */
export async function requireUnlocked(queryClient: QueryClient) {
  const groups = await queryClient
    .fetchQuery({ queryKey: groupKeys.all, queryFn: getGroups })
    .catch(() => undefined);
  if ((groups?.length ?? 0) > 0) return;
  const machine = await queryClient
    .fetchQuery({
      queryKey: ["machine"],
      queryFn: getMachine,
      staleTime: Infinity,
    })
    .catch(() => undefined);
  if (!appUnlocked(groups, machine?.machine)) {
    throw redirect({ to: "/" });
  }
}
