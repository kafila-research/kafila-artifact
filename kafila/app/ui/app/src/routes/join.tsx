import { createFileRoute } from "@tanstack/react-router";
import Welcome from "@/components/screens/Welcome";

// Where a kafila://join/<code> link lands: the welcome screen with the code
// typed in, waiting for a yes.
export const Route = createFileRoute("/join")({
  validateSearch: (search: Record<string, unknown>) => ({
    code: typeof search.code === "string" ? search.code : undefined,
  }),
  component: JoinRoute,
});

function JoinRoute() {
  const { code } = Route.useSearch();
  return <Welcome key={code} code={code} />;
}
