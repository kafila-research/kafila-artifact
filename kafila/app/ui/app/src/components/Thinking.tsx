import { useEffect, useState } from "react";
import clsx from "clsx";
import StreamingMarkdownContent from "./StreamingMarkdownContent";
import ThinkIcon from "@/components/brand/ThinkIcon";

// A model's thinking, as the design draws it. While it thinks: the icon with
// its bars lit in turn, the seconds so far, and the sentence it is on under
// the one before, fading. Once it has thought: one quiet row saying for how
// long, which opens the whole thought in a panel.

function toDate(d?: Date | string): Date | undefined {
  if (!d) return undefined;
  const out = d instanceof Date ? d : new Date(d);
  return isNaN(out.getTime()) ? undefined : out;
}

export function thoughtFor(seconds: number): string {
  if (seconds < 2) return "Thought for a moment";
  const s = Math.round(seconds);
  if (s < 90) return `Thought for ${s} seconds`;
  const m = Math.round(s / 60);
  return `Thought for ${m} ${m === 1 ? "minute" : "minutes"}`;
}

/**
 * The last two sentences of a thought so far: the one before, and the one
 * being written, which may not have ended yet.
 */
export function lastSentences(thinking: string): [string, string] {
  const sentences = thinking
    .replace(/\s+/g, " ")
    .split(/(?<=[.!?])\s+/)
    .map((s) => s.trim())
    .filter(Boolean);
  const n = sentences.length;
  return [sentences[n - 2] ?? "", sentences[n - 1] ?? ""];
}

/** Seconds since start, ticking once a second while live. */
function useSecondsSince(start: Date | undefined, live: boolean): number {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (!live) return;
    const t = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(t);
  }, [live]);
  return start ? Math.max(0, Math.floor((now - start.getTime()) / 1000)) : 0;
}

export default function Thinking({
  thinking,
  startTime,
  endTime,
}: {
  thinking: string;
  startTime?: Date;
  endTime?: Date;
}) {
  const start = toDate(startTime);
  const end = toDate(endTime);
  const live = !end;
  const [open, setOpen] = useState(false);
  const seconds = useSecondsSince(start, live);

  if (live) {
    const [before, now] = lastSentences(thinking);
    return (
      <div className="k-rise mb-4 flex flex-col gap-2.5" role="status">
        <div className="flex items-center gap-2.5">
          <ThinkIcon size={18} state="thinking" />
          <span className="font-serif text-sm text-ink-2">Thinking</span>
          <span className="font-mono text-xs text-faint tabular-nums">
            {seconds}s
          </span>
        </div>
        {/* Exactly three lines tall, with the text held to its foot: the
            newest words always show, older lines leave by the top whole,
            and the top one fades as it goes. Two blocks that each wrap
            would be squeezed into it and cut through their lines. */}
        <div className="ml-7 flex h-[4.8em] flex-col justify-end overflow-hidden font-serif text-sm leading-[1.6] italic [mask-image:linear-gradient(to_bottom,transparent,black_1.6em)]">
          <p className="shrink-0">
            {before && <span className="text-thought-dim">{before} </span>}
            <span className="text-thought">{now}</span>
          </p>
        </div>
      </div>
    );
  }

  const took = start && end ? (end.getTime() - start.getTime()) / 1000 : 0;
  return (
    <div className="mb-4 flex flex-col gap-4">
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        aria-expanded={open}
        className="-ml-1.5 flex items-center gap-2.5 self-start rounded-md py-1.5 pr-2.5 pl-1.5 text-muted transition-colors hover:bg-card hover:text-ink-2"
      >
        <ThinkIcon size={18} state="quiet" />
        <span className="font-serif text-sm">{thoughtFor(took)}</span>
        <span
          aria-hidden
          className={clsx(
            "font-mono text-[11px] text-faint transition-transform duration-200",
            open && "rotate-90",
          )}
        >
          ▸
        </span>
      </button>
      {open && (
        <div className="thought k-rise max-h-[320px] overflow-y-auto overscroll-contain rounded-lg border border-line-soft bg-field px-[18px] py-4 select-text">
          <StreamingMarkdownContent
            content={thinking}
            isStreaming={false}
            size="sm"
          />
        </div>
      )}
    </div>
  );
}
