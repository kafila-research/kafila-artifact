import clsx from "clsx";

// The mark's blocks, lit one after another. Two sizes, as the brand guide
// draws them: the screen-sized one for a short wait, and a small one that
// sits inline, before a reply's first word.
const sizes = {
  lg: { widths: [48, 32, 26, 16], height: 16, gap: 5, period: 1.6, step: 0.2 },
  // Three blocks, as the guest's waiting screen draws them.
  wait: { widths: [48, 32, 26], height: 16, gap: 5, period: 1.6, step: 0.2 },
  sm: { widths: [12, 8, 6], height: 6, gap: 3, period: 1.2, step: 0.15 },
  xs: { widths: [10, 7, 5], height: 5, gap: 3, period: 1.2, step: 0.15 },
};

export default function CaravanLoader({
  size = "lg",
  className,
}: {
  size?: keyof typeof sizes;
  className?: string;
}) {
  const s = sizes[size];
  return (
    <span
      role="presentation"
      className={clsx("inline-flex items-center", className)}
      style={{ gap: s.gap }}
    >
      {s.widths.map((w, i) => (
        <span
          key={i}
          className="block bg-line-strong"
          style={{
            width: w,
            height: s.height,
            animation: `pass ${s.period}s ease-in-out ${i * s.step}s infinite`,
          }}
        />
      ))}
    </span>
  );
}

/** A short wait with something to say about it, filling the screen. */
export function Loading({ label }: { label: string }) {
  return (
    <div
      role="status"
      className="k-fade flex flex-1 flex-col items-center justify-center gap-5 px-4 py-10"
    >
      <CaravanLoader />
      <span className="font-serif text-[15px] text-muted">{label}</span>
    </div>
  );
}

/** The small loader with a word, inline in a list or a chat. */
export function InlineLoading({
  label,
  note,
  className,
}: {
  label: string;
  note?: string;
  className?: string;
}) {
  return (
    <div
      role="status"
      className={clsx(
        "k-rise flex items-center gap-3.5 rounded-lg border border-line bg-card px-4 py-3",
        className,
      )}
    >
      <CaravanLoader size="sm" />
      <span className="font-serif text-sm text-ink-2">{label}</span>
      {note && (
        <span className="ml-auto font-mono text-[11px] text-faint">{note}</span>
      )}
    </div>
  );
}
