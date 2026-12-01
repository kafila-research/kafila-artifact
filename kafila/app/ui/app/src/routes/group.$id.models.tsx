import { createFileRoute } from "@tanstack/react-router";
import ModelsScreen from "@/components/group/ModelsScreen";

export const Route = createFileRoute("/group/$id/models")({
  component: ModelsRoute,
});

function ModelsRoute() {
  const { id } = Route.useParams();
  return <ModelsScreen key={id} id={id} />;
}
