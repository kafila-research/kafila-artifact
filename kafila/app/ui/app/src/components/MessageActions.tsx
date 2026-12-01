import clsx from "clsx";
import { useState } from "react";

/** A small text button in a message's action row. */
export function ActionButton({
  className,
  ...props
}: React.ButtonHTMLAttributes<HTMLButtonElement>) {
  return (
    <button
      type="button"
      className={clsx(
        "font-mono text-[11px] text-faint transition-colors hover:text-saffron-bright focus-visible:text-saffron-bright disabled:pointer-events-none disabled:opacity-40",
        className,
      )}
      {...props}
    />
  );
}

/** Copies text, and says so for a moment. */
export function CopyAction({
  text,
  label = "Copy",
}: {
  text: string;
  label?: string;
}) {
  const [copied, setCopied] = useState(false);
  return (
    <ActionButton
      aria-live="polite"
      onClick={async () => {
        try {
          await navigator.clipboard.writeText(text);
          setCopied(true);
          setTimeout(() => setCopied(false), 1500);
        } catch {
          // Refused by the system; the text is on screen to select.
        }
      }}
    >
      {copied ? <span className="text-ok">Copied</span> : label}
    </ActionButton>
  );
}

/**
 * Under a reply: copy it, or ask again. The latest reply shows its row;
 * earlier ones show theirs when pointed at.
 */
export function ReplyActions({
  content,
  onRetry,
  latest,
}: {
  content: string;
  onRetry?: () => void;
  latest?: boolean;
}) {
  return (
    <div
      className={clsx(
        "mt-4 flex items-center gap-3.5 transition-opacity duration-200",
        latest
          ? "opacity-100"
          : "opacity-0 group-hover/reply:opacity-100 focus-within:opacity-100",
      )}
    >
      <CopyAction text={content} />
      {onRetry && (
        <ActionButton onClick={onRetry} title="Ask for a new reply">
          Try again
        </ActionButton>
      )}
    </div>
  );
}

/** Copies a whole chat. A button that looks like one, in the chat's header. */
export function CopyChatButton({ text }: { text: string }) {
  const [copied, setCopied] = useState(false);
  return (
    <button
      type="button"
      title="Copy the whole chat as Markdown"
      onClick={async () => {
        try {
          await navigator.clipboard.writeText(text);
          setCopied(true);
          setTimeout(() => setCopied(false), 1500);
        } catch {
          // Refused by the system; nothing to undo.
        }
      }}
      className="rounded-md border border-line px-2.5 py-1 font-mono text-[11px] text-ink-2 transition-colors hover:border-line-strong hover:text-ink"
    >
      {copied ? <span className="text-ok">Copied</span> : "Copy chat"}
    </button>
  );
}
