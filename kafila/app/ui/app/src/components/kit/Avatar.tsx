import clsx from "clsx";
import { initial } from "@/lib/groups";

export type AvatarTone = "self" | "other" | "joining" | "away";

const tones: Record<AvatarTone, string> = {
  self: "bg-saffron text-on-saffron",
  other: "bg-sand text-on-sand",
  joining: "bg-line-strong text-ink-2",
  away: "bg-line text-faint",
};

export function Avatar({
  name,
  tone = "other",
  size = 32,
  className,
}: {
  name: string;
  tone?: AvatarTone;
  size?: number;
  className?: string;
}) {
  return (
    <span
      aria-hidden
      className={clsx(
        "inline-flex shrink-0 items-center justify-center rounded-full font-mono font-semibold select-none",
        tones[tone],
        className,
      )}
      style={{
        width: size,
        height: size,
        fontSize: Math.round(size * 0.4),
      }}
    >
      {initial(name)}
    </span>
  );
}

/** Avatars laid over each other, as a group is shown in a small space. */
export function AvatarStack({
  people,
  size = 22,
}: {
  people: { name: string; tone: AvatarTone }[];
  size?: number;
}) {
  return (
    <span className="inline-flex">
      {people.map((p, i) => (
        <Avatar
          key={i}
          name={p.name}
          tone={p.tone}
          size={size}
          className={clsx(i > 0 && "-ml-1.5", "ring-2 ring-card")}
        />
      ))}
    </span>
  );
}
