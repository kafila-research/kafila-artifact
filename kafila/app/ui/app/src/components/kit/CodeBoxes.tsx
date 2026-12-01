import clsx from "clsx";
import { Fragment, useRef } from "react";
import { CODE_LENGTH, codeCells } from "@/lib/groups";

/**
 * Eight boxes for a group's code, four and four. Typing moves along, and
 * pasting a whole code (with or without its dash) fills every box.
 */
export function CodeBoxes({
  cells,
  onChange,
  onComplete,
  invalid = -1,
  disabled,
  autoFocus,
  size = "md",
}: {
  cells: string[];
  onChange: (cells: string[]) => void;
  onComplete?: (cells: string[]) => void;
  /** The box to mark as wrong, or -1. */
  invalid?: number;
  disabled?: boolean;
  autoFocus?: boolean;
  size?: "md" | "lg";
}) {
  const boxes = useRef<(HTMLInputElement | null)[]>([]);
  const focus = (i: number) =>
    boxes.current[Math.max(0, Math.min(CODE_LENGTH - 1, i))]?.focus();

  const fill = (from: number, text: string) => {
    const typed = codeCells(text).filter((c) => c !== "");
    if (typed.length === 0) return;
    // A whole code replaces what is there, wherever it lands.
    const start = typed.length >= CODE_LENGTH ? 0 : from;
    const next = [...cells];
    typed.forEach((c, k) => {
      if (start + k < CODE_LENGTH) next[start + k] = c;
    });
    onChange(next);
    focus(start + typed.length);
    if (next.every((c) => c !== "")) onComplete?.(next);
  };

  const clear = (i: number) => {
    const next = [...cells];
    next[i] = "";
    onChange(next);
  };

  return (
    <div className="flex items-center gap-1" role="group" aria-label="Code">
      {cells.map((c, i) => (
        <Fragment key={i}>
          {i === CODE_LENGTH / 2 && (
            <span aria-hidden className="font-mono text-faint">
              -
            </span>
          )}
          <input
            ref={(el) => {
              boxes.current[i] = el;
            }}
            value={c.toUpperCase()}
            disabled={disabled}
            autoFocus={autoFocus && i === 0}
            inputMode="text"
            autoCapitalize="characters"
            autoComplete="off"
            spellCheck={false}
            aria-label={`Character ${i + 1}`}
            aria-invalid={i === invalid || undefined}
            onFocus={(e) => e.currentTarget.select()}
            onPaste={(e) => {
              e.preventDefault();
              fill(i, e.clipboardData.getData("text"));
            }}
            onChange={(e) => {
              const v = e.currentTarget.value;
              if (v === "") clear(i);
              // What was typed, without the character already there.
              else
                fill(i, c && v.length > 1 ? v.replace(c.toUpperCase(), "") : v);
            }}
            onKeyDown={(e) => {
              if (e.key === "Backspace" && c === "") {
                e.preventDefault();
                if (i > 0) {
                  clear(i - 1);
                  focus(i - 1);
                }
              } else if (e.key === "ArrowLeft") {
                e.preventDefault();
                focus(i - 1);
              } else if (e.key === "ArrowRight") {
                e.preventDefault();
                focus(i + 1);
              } else if (e.key === "Enter" && cells.every((x) => x !== "")) {
                onComplete?.(cells);
              }
            }}
            className={clsx(
              "rounded-[5px] border bg-field text-center font-mono font-semibold text-ink uppercase caret-saffron-bright outline-none",
              "focus:border-saffron-bright disabled:opacity-50",
              size === "lg" ? "h-12 w-10 text-lg" : "h-[38px] w-[26px] text-sm",
              i === invalid ? "border-fault text-fault" : "border-line-strong",
            )}
          />
        </Fragment>
      ))}
    </div>
  );
}
