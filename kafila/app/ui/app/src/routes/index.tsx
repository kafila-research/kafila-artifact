import { createFileRoute, redirect } from "@tanstack/react-router";
import Welcome from "@/components/screens/Welcome";
import { groupKeys } from "@/hooks/useGroups";
import { getGroups } from "@/lib/groups-api";
import { liveGroup, phaseOf } from "@/lib/groups";

// Home is the welcome screen, or the group this computer is in.
export const Route = createFileRoute("/")({
  loader: async ({ context }) => {
    const groups = await context.queryClient
      .fetchQuery({ queryKey: groupKeys.all, queryFn: getGroups })
      .catch(() => []);
    const live = liveGroup(groups);
    // A group that is running is chatted in; one on its way there is where
    // its screens are.
    if (live && phaseOf(live) === "running") {
      throw redirect({
        to: "/c/$chatId",
        params: { chatId: "new" },
        search: { group: live.session.id },
      });
    }
    if (live) {
      throw redirect({ to: "/group/$id", params: { id: live.session.id } });
    }
  },
  component: () => <Welcome />,
});
