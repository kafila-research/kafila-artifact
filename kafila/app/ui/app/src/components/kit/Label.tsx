import clsx from "clsx";
import type React from "react";

/** The small capitals that head a section: IN THIS GROUP, TODAY. */
export function Label({
  className,
  ...props
}: React.HTMLAttributes<HTMLDivElement>) {
  return (
    <div
      className={clsx(
        "font-mono text-[11px] tracking-[0.12em] text-faint uppercase",
        className,
      )}
      {...props}
    />
  );
}
