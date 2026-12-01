import { clsx } from "clsx";
import { XMarkIcon } from "@heroicons/react/20/solid";

const colors = {
  red: "bg-fault-line/80",
  neutral: "bg-card/80",
  amber: "bg-saffron/80",
  blue: "bg-saffron-bright/80",
  green: "bg-ok/80",
  zinc: "bg-card/80",
};

const textColors = {
  red: "text-fault",
  neutral: "text-ink-2",
  amber: "text-saffron-bright",
  blue: "text-saffron-bright",
  green: "text-ok",
  zinc: "text-ink-2",
};

const dismissButtonColors = {
  red: "text-fault hover:bg-fault-line/50 hover:text-fault",
  neutral: "text-faint hover:bg-line/50 hover:text-ink-2",
  amber: "text-saffron-bright hover:bg-saffron/50 hover:text-saffron-bright",
  blue: "text-saffron-bright hover:bg-saffron-bright/50 hover:text-saffron-bright",
  green: "text-ok hover:bg-ok/50 hover:text-ok",
  zinc: "text-faint hover:bg-line/50 hover:text-ink-2",
};

export interface DisplayAction {
  label: string;
  onClick?: () => void;
  href?: string;
  disabled?: boolean;
  loading?: boolean;
  gradientColors?: string;
}

interface DisplayProps {
  message: string;
  variant?: keyof typeof colors;
  onDismiss?: () => void;
  action?: DisplayAction;
  className?: string;
}

export const Display = ({
  message,
  variant = "neutral",
  onDismiss,
  action,
  className,
}: DisplayProps) => {
  const ActionButton = ({ action }: { action: DisplayAction }) => {
    const buttonClass =
      "px-3 py-1.5 text-xs font-medium text-ink bg-window border border-line-strong/90 rounded-full shadow-sm disabled:opacity-50 disabled:cursor-not-allowed cursor-pointer hover:bg-raised";

    const content = (
      <span>{action.loading ? `${action.label}...` : action.label}</span>
    );

    if (action.href) {
      return (
        <a
          href={action.href}
          target="_blank"
          rel="noopener noreferrer"
          className={buttonClass}
        >
          {content}
        </a>
      );
    }

    return (
      <button
        onClick={action.onClick}
        disabled={action.disabled}
        className={buttonClass}
      >
        {content}
      </button>
    );
  };

  return (
    <div
      className={clsx(
        "mx-auto flex w-full max-w-[730px] items-center justify-between rounded-2xl px-4 py-3 text-sm transition-all duration-200 backdrop-blur-sm",
        colors[variant],
        className,
      )}
    >
      <div className="flex items-center space-x-3 select-text">
        <span className={clsx("leading-relaxed", textColors[variant])}>
          {message}
        </span>
      </div>

      <div className="flex items-center space-x-3">
        {action && <ActionButton action={action} />}
        {onDismiss && (
          <button
            onClick={onDismiss}
            className={clsx(
              "rounded-full p-1.5 cursor-pointer",
              dismissButtonColors[variant],
            )}
          >
            <XMarkIcon className="h-3.5 w-3.5" />
          </button>
        )}
      </div>
    </div>
  );
};
