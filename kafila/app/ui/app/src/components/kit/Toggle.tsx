import clsx from "clsx";

export function Toggle({
  checked,
  onChange,
  label,
  disabled,
}: {
  checked: boolean;
  onChange: (checked: boolean) => void;
  label: string;
  disabled?: boolean;
}) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      aria-label={label}
      disabled={disabled}
      onClick={() => onChange(!checked)}
      className={clsx(
        "relative h-[22px] w-10 shrink-0 rounded-[11px] transition-colors disabled:opacity-50",
        checked ? "bg-saffron" : "bg-line-strong",
      )}
    >
      <span
        className={clsx(
          "absolute top-[3px] h-4 w-4 rounded-full transition-all",
          checked ? "left-[21px] bg-on-saffron" : "left-[3px] bg-muted",
        )}
      />
    </button>
  );
}
