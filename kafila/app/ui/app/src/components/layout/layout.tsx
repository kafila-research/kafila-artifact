import clsx from "clsx";
import { useState } from "react";
import { useCanGoBack, useRouter } from "@tanstack/react-router";
import { hasInsetWindowButtons } from "@/lib/platform";

let sessionSidebarOpen = true;

const drag = {
  onDoubleClick: () => window.doubleClick?.(),
  onMouseDown: () => window.drag?.(),
};

/**
 * The window: a title bar that moves it, holding only the window's own
 * buttons and its name, as the design draws it; beneath it, when a screen
 * has any, a row for going back and elsewhere. Controls in the title bar
 * itself would sit out of line with the window's buttons.
 */
export function Frame({
  title = "Kafila",
  left,
  right,
  children,
}: React.PropsWithChildren<{
  title?: string;
  /** Going back, at the start of the row under the title bar. */
  left?: React.ReactNode;
  /** Going elsewhere, and actions on the screen as a whole, at its end. */
  right?: React.ReactNode;
}>) {
  return (
    <div className="flex h-screen w-full flex-col overflow-hidden bg-window text-ink">
      <div
        {...drag}
        className={clsx(
          "relative flex h-10 flex-none items-center justify-center border-b border-line-soft select-none",
          hasInsetWindowButtons() ? "pl-[78px]" : "pl-3",
        )}
      >
        <span className="pointer-events-none font-mono text-xs text-muted">
          {title}
        </span>
      </div>
      {(left || right) && (
        <nav className="flex h-11 flex-none items-center gap-2 border-b border-line-soft px-4">
          {left}
          <div className="ml-auto flex items-center gap-1">{right}</div>
        </nav>
      )}
      <div className="flex min-h-0 flex-1">{children}</div>
    </div>
  );
}

/** A control in the row under the title bar. */
export function BarButton({
  className,
  ...props
}: React.ButtonHTMLAttributes<HTMLButtonElement>) {
  return (
    <button
      type="button"
      onMouseDown={(e) => e.stopPropagation()}
      onDoubleClick={(e) => e.stopPropagation()}
      className={clsx(
        "flex h-7 items-center justify-center rounded-md px-2 font-mono text-xs text-faint transition-colors hover:bg-raised hover:text-ink",
        className,
      )}
      {...props}
    />
  );
}

export function SidebarLayout({
  sidebar,
  header,
  title,
  children,
}: React.PropsWithChildren<{
  sidebar: React.ReactNode;
  /** The top of the main area, above what it shows. */
  header?: React.ReactNode;
  title?: string;
}>) {
  const [sidebarOpen, setSidebarOpen] = useState(sessionSidebarOpen);

  const toggleSidebar = () => {
    sessionSidebarOpen = !sidebarOpen;
    setSidebarOpen(sessionSidebarOpen);
  };

  const toggle = (
    <BarButton
      onClick={toggleSidebar}
      aria-label={sidebarOpen ? "Hide sidebar" : "Show sidebar"}
      title={sidebarOpen ? "Hide sidebar" : "Show sidebar"}
      className="-ml-1.5 w-7 px-0"
    >
      <svg className="h-4 w-4" viewBox="0 0 16 16" fill="none">
        <rect
          x="1.5"
          y="2.5"
          width="13"
          height="11"
          rx="2"
          stroke="currentColor"
        />
        <path d="M6 2.5v11" stroke="currentColor" />
      </svg>
    </BarButton>
  );

  return (
    <Frame title={title}>
      <aside
        className={clsx(
          "flex flex-none flex-col overflow-hidden bg-sunken transition-[width] duration-300 ease-out",
          sidebarOpen ? "w-[250px] border-r border-line-soft" : "w-0",
        )}
        aria-hidden={!sidebarOpen}
      >
        <div className="flex h-full w-[250px] flex-col">{sidebar}</div>
      </aside>
      <main className="flex min-w-0 flex-1 flex-col">
        {/* The sidebar's button leads the main area's header, beside what
            the screen is, rather than in the title bar. */}
        <header className="flex h-[52px] flex-none items-center gap-3 border-b border-line-soft px-6">
          {toggle}
          {header}
        </header>
        {children}
      </main>
    </Frame>
  );
}

/**
 * Back to the page before, when there was one in the app: never a way back
 * to somewhere the person did not come from.
 */
export function BackButton({ label = "Back" }: { label?: string }) {
  const router = useRouter();
  const canGoBack = useCanGoBack();
  if (!canGoBack) return null;
  return <BarButton onClick={() => router.history.back()}>← {label}</BarButton>;
}
