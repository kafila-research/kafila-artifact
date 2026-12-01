// Kafila's mark: a caravan of blocks, the first carrying the load. Small
// sizes have their own drawings, which is how the brand guide draws them.

type Block = [x: number, y: number, w: number, h: number];

const LARGE: Block[] = [
  [32, 208, 148, 96],
  [204, 208, 99, 96],
  [327, 208, 80, 96],
  [431, 208, 49, 96],
];
const SMALL: Block[] = [
  [24, 192, 160, 128],
  [216, 192, 108, 128],
  [356, 192, 80, 128],
  [468, 192, 20, 128],
];
const TINY: Block[] = [
  [16, 176, 180, 160],
  [236, 176, 120, 160],
  [396, 176, 100, 160],
];

export function blocksFor(size: number): Block[] {
  if (size <= 16) return TINY;
  if (size <= 32) return SMALL;
  return LARGE;
}

export default function CaravanStrip({
  size = 32,
  className,
}: {
  size?: number;
  className?: string;
}) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 512 512"
      role="img"
      aria-label="Kafila"
      className={className}
    >
      {blocksFor(size).map(([x, y, w, h], i) => (
        <rect
          key={i}
          x={x}
          y={y}
          width={w}
          height={h}
          className={i === 0 ? "fill-saffron" : "fill-sand"}
        />
      ))}
    </svg>
  );
}
