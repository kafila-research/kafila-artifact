import type { QueryClient } from "@tanstack/react-query";
import {
  createRootRouteWithContext,
  Link,
  Outlet,
} from "@tanstack/react-router";
import CaravanStrip from "@/components/brand/CaravanStrip";
import { Frame } from "@/components/layout/layout";
import { getSettings } from "@/api";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { preloadChatData } from "@/lib/chatPreload";
import { preventPageSelectAll } from "@/lib/keyboard";
import { useEffect } from "react";

function RootComponent() {
  const queryClient = useQueryClient();

  useEffect(() => {
    document.addEventListener("keydown", preventPageSelectAll);
    return () => document.removeEventListener("keydown", preventPageSelectAll);
  }, []);

  useEffect(() => {
    void preloadChatData(queryClient);
  }, [queryClient]);

  // This hook ensures settings are fetched on app startup
  const { data: settings } = useQuery({
    queryKey: ["settings"],
    queryFn: getSettings,
  });

  // Dark or light when chosen; otherwise the computer's own choice, which
  // index.css follows when the page names no theme.
  const theme = settings?.settings?.Theme;
  useEffect(() => {
    const root = document.documentElement;
    if (theme === "dark" || theme === "light") root.dataset.theme = theme;
    else delete root.dataset.theme;
  }, [theme]);

  return (
    <div>
      <Outlet />
    </div>
  );
}

// An address the app has no screen for, which a stale link can lead to.
function NotFound() {
  return (
    <Frame>
      <div className="k-rise flex flex-1 flex-col items-center justify-center gap-4 px-4 text-center">
        <CaravanStrip size={48} />
        <p className="font-serif text-[17px] text-ink">There's nothing here.</p>
        <Link
          to="/"
          className="font-mono text-[13px] text-ink-2 underline decoration-line-strong underline-offset-4 hover:text-ink"
        >
          Back to the start
        </Link>
      </div>
    </Frame>
  );
}

export const Route = createRootRouteWithContext<{
  queryClient: QueryClient;
}>()({
  component: RootComponent,
  notFoundComponent: NotFound,
});
