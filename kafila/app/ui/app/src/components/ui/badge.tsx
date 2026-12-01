import * as Headless from "@headlessui/react";
import clsx from "clsx";
import React, { forwardRef } from "react";
import { TouchTarget } from "./button";
import { Link } from "./link";

const colors = {
  red: "bg-fault/15 text-fault group-data-hover:bg-fault/25",
  orange: "bg-saffron/15 text-saffron-bright group-data-hover:bg-saffron/25",
  amber: "bg-saffron/20 text-saffron-bright group-data-hover:bg-saffron/30",
  yellow: "bg-saffron/20 text-saffron-bright group-data-hover:bg-saffron/30",
  lime: "bg-lime-400/20 text-lime-700 group-data-hover:bg-lime-400/30",
  green: "bg-ok/15 text-ok group-data-hover:bg-ok/25",
  emerald:
    "bg-emerald-500/15 text-emerald-700 group-data-hover:bg-emerald-500/25",
  teal: "bg-teal-500/15 text-teal-700 group-data-hover:bg-teal-500/25",
  cyan: "bg-cyan-400/20 text-cyan-700 group-data-hover:bg-cyan-400/30",
  sky: "bg-sky-500/15 text-sky-700 group-data-hover:bg-sky-500/25",
  blue: "bg-saffron-bright/15 text-saffron-bright group-data-hover:bg-saffron-bright/25",
  indigo: "bg-indigo-500/15 text-indigo-700 group-data-hover:bg-indigo-500/25",
  violet: "bg-violet-500/15 text-violet-700 group-data-hover:bg-violet-500/25",
  purple: "bg-purple-500/15 text-purple-700 group-data-hover:bg-purple-500/25",
  fuchsia:
    "bg-fuchsia-400/15 text-fuchsia-700 group-data-hover:bg-fuchsia-400/25",
  pink: "bg-pink-400/15 text-pink-700 group-data-hover:bg-pink-400/25",
  rose: "bg-rose-400/15 text-rose-700 group-data-hover:bg-rose-400/25",
  zinc: "bg-line-strong/10 text-ink-2 group-data-hover:bg-line-strong/20",
};

type BadgeProps = { color?: keyof typeof colors };

export function Badge({
  color = "zinc",
  className,
  ...props
}: BadgeProps & React.ComponentPropsWithoutRef<"span">) {
  return (
    <span
      {...props}
      className={clsx(
        className,
        "inline-flex items-center gap-x-1.5 rounded-md px-1.5 py-0.5 text-sm/5 font-medium sm:text-xs/5 forced-colors:outline",
        colors[color],
      )}
    />
  );
}

export const BadgeButton = forwardRef(function BadgeButton(
  {
    color = "zinc",
    className,
    children,
    ...props
  }: BadgeProps & { className?: string; children: React.ReactNode } & (
      | Omit<Headless.ButtonProps, "as" | "className">
      | Omit<React.ComponentPropsWithoutRef<typeof Link>, "className">
    ),
  ref: React.ForwardedRef<HTMLElement>,
) {
  const classes = clsx(
    className,
    "group relative inline-flex rounded-md focus:not-data-focus:outline-hidden data-focus:outline-2 data-focus:outline-offset-2 data-focus:outline-saffron-bright",
  );

  return "href" in props ? (
    <Link
      {...(props as Omit<
        React.ComponentPropsWithoutRef<typeof Link>,
        "className"
      >)}
      className={classes}
      ref={ref as React.ForwardedRef<HTMLAnchorElement>}
    >
      <TouchTarget>
        <Badge color={color}>{children}</Badge>
      </TouchTarget>
    </Link>
  ) : (
    <Headless.Button
      {...(props as Omit<Headless.ButtonProps, "as" | "className">)}
      className={classes}
      ref={ref as React.ForwardedRef<HTMLButtonElement>}
    >
      <TouchTarget>
        <Badge color={color}>{children}</Badge>
      </TouchTarget>
    </Headless.Button>
  );
});
