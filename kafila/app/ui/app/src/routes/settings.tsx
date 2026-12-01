import {
  createFileRoute,
  useCanGoBack,
  useNavigate,
  useRouter,
} from "@tanstack/react-router";
import { BarButton, Frame } from "@/components/layout/layout";
import Settings, { type SettingsTab } from "@/components/Settings";
import { requireUnlocked } from "@/lib/unlock";

const settingsTabs: SettingsTab[] = ["sharing", "groups", "models", "computer"];

export const Route = createFileRoute("/settings")({
  validateSearch: (search: Record<string, unknown>): { tab?: SettingsTab } =>
    settingsTabs.includes(search.tab as SettingsTab)
      ? { tab: search.tab as SettingsTab }
      : {},
  loader: ({ context }) => requireUnlocked(context.queryClient),
  component: SettingsRoute,
});

function SettingsRoute() {
  const { tab } = Route.useSearch();
  const navigate = useNavigate();
  const router = useRouter();
  // Back to the screen this was opened from, which is in the app's own
  // history; opened from the menu bar with nothing before it, home.
  // window.history.length counts entries the app did not make, and sent
  // Back to one that brought Settings straight back.
  const canGoBack = useCanGoBack();
  return (
    <Frame
      title="Settings"
      left={
        <BarButton
          onClick={() =>
            canGoBack ? router.history.back() : navigate({ to: "/" })
          }
        >
          ← Back
        </BarButton>
      }
    >
      <Settings
        key={tab}
        initialTab={tab}
        onOpenGroup={(id) => navigate({ to: "/group/$id", params: { id } })}
      />
    </Frame>
  );
}
