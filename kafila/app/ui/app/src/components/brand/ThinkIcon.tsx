// Kafila's think icon: a thought bubble whose trail is the caravan, smallest
// first. Each size has its own drawing, as the brand guide draws them, and
// while a model thinks the bars inside light in turn.

type Rect = {
  x: number;
  y: number;
  w: number;
  h: number;
  /** trail dots, the bubble and the bars each take their own colour. */
  part: "trail-far" | "trail-near" | "bar-lead" | "bar" | "bar-last";
};

type Drawing = {
  rects: Rect[];
  bubble: { x: number; y: number; w: number; h: number; stroke: number };
};

const LARGE: Drawing = {
  rects: [
    { x: 1.5, y: 19, w: 2.5, h: 2.5, part: "trail-far" },
    { x: 5, y: 14.5, w: 3.5, h: 3.5, part: "trail-near" },
    { x: 11.5, y: 6.5, w: 3.5, h: 2.2, part: "bar-lead" },
    { x: 16, y: 6.5, w: 2.4, h: 2.2, part: "bar" },
    { x: 19.2, y: 6.5, w: 1.4, h: 2.2, part: "bar-last" },
  ],
  bubble: { x: 9, y: 2.5, w: 13.5, h: 10, stroke: 1.5 },
};

const MEDIUM: Drawing = {
  rects: [
    { x: 1.5, y: 19, w: 3, h: 3, part: "trail-far" },
    { x: 5, y: 14, w: 4, h: 4, part: "trail-near" },
    { x: 12, y: 6.5, w: 4, h: 2.5, part: "bar-lead" },
    { x: 17, y: 6.5, w: 3, h: 2.5, part: "bar" },
  ],
  bubble: { x: 9, y: 2, w: 14, h: 11, stroke: 2 },
};

const SMALL: Drawing = {
  rects: [
    { x: 1, y: 18, w: 4, h: 4, part: "trail-far" },
    { x: 12.5, y: 6.5, w: 7, h: 3, part: "bar-lead" },
  ],
  bubble: { x: 9, y: 2, w: 14, h: 12, stroke: 2.5 },
};

export function drawingFor(size: number): Drawing {
  if (size <= 16) return SMALL;
  if (size < 40) return MEDIUM;
  return LARGE;
}

const colour: Record<Rect["part"] | "bubble", string> = {
  "trail-far": "var(--k-muted)",
  "trail-near": "var(--k-sand)",
  bubble: "var(--k-sand)",
  "bar-lead": "var(--k-saffron)",
  bar: "var(--k-sand)",
  "bar-last": "var(--k-muted)",
};

/**
 * state: "idle" in the brand's colours; "thinking" with its bars lighting in
 * turn; "quiet" all in one faint colour, for a thought that is over or a
 * toggle that is off.
 */
export default function ThinkIcon({
  size = 18,
  state = "idle",
  className,
}: {
  size?: number;
  state?: "idle" | "thinking" | "quiet";
  className?: string;
}) {
  const d = drawingFor(size);
  const quiet = "var(--k-faint)";
  let bar = 0;
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      aria-hidden
      className={className}
    >
      <rect
        x={d.bubble.x}
        y={d.bubble.y}
        width={d.bubble.w}
        height={d.bubble.h}
        rx={2.5}
        fill="none"
        stroke={state === "quiet" ? quiet : colour.bubble}
        strokeWidth={d.bubble.stroke}
        className="transition-[stroke] duration-300"
      />
      {d.rects.map((r, i) => {
        const isBar = r.part.startsWith("bar");
        const delay = isBar ? bar++ * 0.18 : 0;
        return (
          <rect
            key={i}
            x={r.x}
            y={r.y}
            width={r.w}
            height={r.h}
            fill={state === "quiet" ? quiet : colour[r.part]}
            className="transition-[fill] duration-300"
            style={
              state === "thinking" && isBar
                ? { animation: `pass-fill 1.4s ease-in-out ${delay}s infinite` }
                : undefined
            }
          />
        );
      })}
    </svg>
  );
}
