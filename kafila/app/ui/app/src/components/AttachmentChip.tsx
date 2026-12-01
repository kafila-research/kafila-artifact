import clsx from "clsx";
import { ImageThumbnail } from "./ImageThumbnail";

/** A size people read: 12 KB, 1.4 MB. */
export function formatFileSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${Math.round(bytes / 1024)} KB`;
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

/** The kind of file, as the glyph labels it: PDF, TXT, MD. */
export function fileKind(filename: string): string {
  const ext = filename.includes(".") ? filename.split(".").pop()! : "";
  return ext.slice(0, 4).toUpperCase() || "FILE";
}

/** A page with its kind written at the foot, as the design draws a file. */
function FileGlyph({ filename, fault }: { filename: string; fault?: boolean }) {
  return (
    <span
      aria-hidden
      className={clsx(
        "flex h-7 w-[22px] shrink-0 items-end justify-center rounded-[3px] border-[1.5px] pb-[3px]",
        fault ? "border-fault" : "border-muted",
      )}
    >
      <span
        className={clsx(
          "font-mono text-[6px] leading-none",
          fault ? "text-fault" : "text-muted",
        )}
      >
        {fileKind(filename)}
      </span>
    </span>
  );
}

/** A file waiting to go with a message. */
export function AttachmentChip({
  filename,
  image,
  note,
  fault,
  onRemove,
}: {
  filename: string;
  image?: Uint8Array;
  note?: string;
  fault?: boolean;
  onRemove: () => void;
}) {
  return (
    <div
      className={clsx(
        "k-rise flex max-w-[280px] items-center gap-2.5 rounded-lg border bg-raised px-2.5 py-[7px]",
        fault ? "border-fault-line" : "border-line",
      )}
    >
      {image ? (
        <ImageThumbnail
          image={{ filename, data: image }}
          className="h-7 w-7 shrink-0 rounded-[3px] object-cover"
        />
      ) : (
        <FileGlyph filename={filename} fault={fault} />
      )}
      <span className="flex min-w-0 flex-col gap-px">
        <span className="truncate font-serif text-[13px] text-ink">
          {filename}
        </span>
        {note && (
          <span
            className={clsx(
              "truncate font-mono text-[10px]",
              fault ? "text-fault" : "text-faint",
            )}
          >
            {note}
          </span>
        )}
      </span>
      <button
        type="button"
        onClick={onRemove}
        aria-label={`Remove ${filename}`}
        className="ml-1.5 font-mono text-[11px] text-faint transition-colors hover:text-ink"
      >
        ✕
      </button>
    </div>
  );
}
