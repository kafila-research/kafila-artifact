import { createFileRoute } from "@tanstack/react-router";
import GroupScreen from "@/components/group/GroupScreen";

export const Route = createFileRoute("/group/$id/")({
  component: GroupRoute,
});

function GroupRoute() {
  const { id } = Route.useParams();
  return <GroupScreen key={id} id={id} />;
}
