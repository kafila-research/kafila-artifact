import clsx from "clsx";
import type React from "react";

// primary is the one saffron action on a screen; outline is everything
// beside it; quiet sits in a list or a toolbar.
type Variant = "primary" | "outline" | "quiet" | "danger";

const variants: Record<Variant, string> = {
  primary:
    "bg-saffron text-on-saffron font-semibold hover:bg-saffron-bright disabled:bg-line-strong disabled:text-muted",
  outline:
    "border border-line-strong text-ink-2 hover:border-muted hover:text-ink disabled:text-faint disabled:hover:border-line-strong",
  quiet: "text-muted hover:text-ink disabled:text-faint",
  danger:
    "border border-fault-line text-fault hover:bg-fault-line/40 disabled:text-faint",
};

const sizes = {
  sm: "px-3.5 py-2 text-xs rounded-md",
  md: "px-[18px] py-[11px] text-[13px] rounded-md",
  lg: "px-5 py-3.5 text-sm rounded-md",
};

export function Button({
  variant = "outline",
  size = "md",
  className,
  type = "button",
  ...props
}: {
  variant?: Variant;
  size?: keyof typeof sizes;
} & React.ButtonHTMLAttributes<HTMLButtonElement>) {
  return (
    <button
      type={type}
      data-variant={variant}
      className={clsx(
        "inline-flex items-center justify-center gap-2 font-mono transition-colors",
        variants[variant],
        sizes[size],
        className,
      )}
      {...props}
    />
  );
}
