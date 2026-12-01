import { forwardRef, useState, useRef, useEffect } from "react";
import type { ThinkingLevel } from "./ChatForm";

const THINKING_LEVELS = {
  LOW: "low",
  MEDIUM: "medium",
  HIGH: "high",
} as const;

const THINKING_LEVEL_LABELS = {
  low: "Low",
  medium: "Medium",
  high: "High",
} as const;

interface ThinkButtonProps {
  mode: "think" | "thinkingLevel";
  isVisible?: boolean;
  isActive?: boolean;
  currentLevel?: ThinkingLevel;
  onToggle?: () => void;
  onLevelChange?: (level: ThinkingLevel) => void;
  onDropdownToggle?: (isOpen: boolean) => void;
}

export const ThinkButton = forwardRef<HTMLButtonElement, ThinkButtonProps>(
  function ThinkButton(
    {
      mode,
      isVisible,
      isActive,
      currentLevel,
      onToggle,
      onLevelChange,
      onDropdownToggle,
    },
    ref,
  ) {
    const [isDropdownOpen, setIsDropdownOpen] = useState(false);
    const dropdownRef = useRef<HTMLDivElement>(null);

    useEffect(() => {
      if (
        ref &&
        typeof ref === "object" &&
        ref.current &&
        mode === "thinkingLevel"
      ) {
        (ref.current as any).closeDropdown = () => setIsDropdownOpen(false);
      }
    }, [ref, mode]);

    useEffect(() => {
      if (mode !== "thinkingLevel" || !isDropdownOpen) return;

      function handleClickOutside(event: MouseEvent) {
        if (
          dropdownRef.current &&
          !dropdownRef.current.contains(event.target as Node)
        ) {
          setIsDropdownOpen(false);
        }
      }

      document.addEventListener("mousedown", handleClickOutside);
      return () =>
        document.removeEventListener("mousedown", handleClickOutside);
    }, [isDropdownOpen, mode]);

    if (!isVisible) return null;

    if (mode === "think") {
      return (
        <button
          ref={ref}
          type="button"
          role="switch"
          aria-checked={!!isActive}
          title={
            isActive
              ? "The model thinks before it answers"
              : "Let the model think before it answers"
          }
          onClick={onToggle}
          className={`flex items-center gap-1.5 rounded-full border px-2.5 py-1 font-mono text-[11px] whitespace-nowrap transition-colors select-none ${
            isActive
              ? "border-saffron-dim bg-card-chosen text-saffron-bright"
              : "border-line text-muted hover:border-line-strong"
          }`}
        >
          Think harder
          <span
            aria-hidden
            className={`h-1.5 w-1.5 rounded-full transition-colors ${
              isActive ? "bg-saffron-bright" : "bg-line-strong"
            }`}
          />
        </button>
      );
    }

    // thinkingLevel mode
    const displayLabel = currentLevel
      ? THINKING_LEVEL_LABELS[currentLevel]
      : "";
    return (
      <div className="relative" ref={dropdownRef}>
        <button
          ref={ref}
          title={`Thinking level: ${displayLabel}`}
          onClick={() => {
            const newState = !isDropdownOpen;
            setIsDropdownOpen(newState);
            onDropdownToggle?.(newState);
          }}
          className="flex items-center gap-1.5 rounded-full border border-saffron-dim bg-card-chosen px-2.5 py-1 whitespace-nowrap text-saffron-bright transition-colors select-none"
        >
          <span className="font-mono text-[11px]">
            Think harder · {displayLabel}
          </span>
          <svg
            className="h-3 w-3"
            fill="none"
            stroke="currentColor"
            viewBox="0 0 24 24"
          >
            <path
              strokeLinecap="round"
              strokeLinejoin="round"
              strokeWidth={2}
              d="M19 9l-7 7-7-7"
            />
          </svg>
        </button>

        {isDropdownOpen && (
          <div className="k-rise absolute bottom-full mb-2 min-w-[140px] overflow-hidden rounded-lg border border-line bg-card py-1 shadow-xl shadow-black/30">
            {Object.entries(THINKING_LEVELS).map(([, level]) => (
              <button
                key={level}
                className={`w-full px-3 py-2 text-left font-serif text-sm transition-colors hover:bg-raised ${
                  currentLevel === level ? "text-ink" : "text-ink-2"
                }`}
                onClick={() => {
                  onLevelChange?.(level);
                  setIsDropdownOpen(false);
                }}
              >
                {THINKING_LEVEL_LABELS[level]}
              </button>
            ))}
          </div>
        )}
      </div>
    );
  },
);
