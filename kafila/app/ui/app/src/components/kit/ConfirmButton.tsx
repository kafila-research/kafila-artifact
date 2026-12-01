import { useEffect, useState } from "react";
import { Button } from "./Button";

/**
 * A button for something that can't be undone: the first press asks, the
 * second does it. It stops asking after a few seconds.
 */
export function ConfirmButton({
  children,
  confirm,
  onConfirm,
  disabled,
  variant = "quiet",
  size = "sm",
}: {
  children: React.ReactNode;
  confirm: React.ReactNode;
  onConfirm: () => void;
  disabled?: boolean;
  variant?: "quiet" | "outline" | "danger";
  size?: "sm" | "md";
}) {
  const [asking, setAsking] = useState(false);
  useEffect(() => {
    if (!asking) return;
    const t = setTimeout(() => setAsking(false), 4000);
    return () => clearTimeout(t);
  }, [asking]);
  return (
    <Button
      variant={asking ? "danger" : variant}
      size={size}
      disabled={disabled}
      onClick={() => {
        if (asking) {
          setAsking(false);
          onConfirm();
        } else setAsking(true);
      }}
    >
      {asking ? confirm : children}
    </Button>
  );
}
