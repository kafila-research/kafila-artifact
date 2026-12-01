import clsx from "clsx";

/** A slider with a few named stops, such as how much to share. */
export function StopSlider<T extends string>({
  stops,
  value,
  onChange,
  label,
}: {
  stops: { value: T; label: string }[];
  value: T;
  onChange: (value: T) => void;
  label: string;
}) {
  const at = Math.max(
    0,
    stops.findIndex((s) => s.value === value),
  );
  const pct = stops.length > 1 ? (at / (stops.length - 1)) * 100 : 0;
  return (
    <div>
      <div className="relative mx-[9px] h-[18px]">
        <div className="absolute top-[6px] right-0 left-0 h-1.5 rounded-full bg-line" />
        <div
          className="absolute top-[6px] left-0 h-1.5 rounded-full bg-saffron"
          style={{ width: `${pct}%` }}
        />
        <input
          type="range"
          min={0}
          max={stops.length - 1}
          step={1}
          value={at}
          aria-label={label}
          aria-valuetext={stops[at]?.label}
          onChange={(e) => onChange(stops[Number(e.target.value)].value)}
          className="absolute inset-0 -mx-[9px] w-[calc(100%+18px)] cursor-pointer opacity-0"
        />
        <div
          className="pointer-events-none absolute top-0 h-[18px] w-[18px] -translate-x-1/2 rounded-full bg-ink shadow"
          style={{ left: `${pct}%` }}
        />
      </div>
      <div className="mt-2.5 flex justify-between font-mono text-[11px] text-faint">
        {stops.map((s, i) => (
          <button
            key={s.value}
            type="button"
            tabIndex={-1}
            onClick={() => onChange(s.value)}
            className={clsx(i === at && "text-ink-2")}
          >
            {s.label}
          </button>
        ))}
      </div>
    </div>
  );
}
