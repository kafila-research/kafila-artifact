import clsx from "clsx";
import { useEffect, useRef, useState } from "react";
import { Navigate, useNavigate } from "@tanstack/react-router";
import { InlineLoading, Loading } from "@/components/brand/CaravanLoader";
import { BarButton, Frame } from "@/components/layout/layout";
import { Button } from "@/components/kit/Button";
import { useCatalogue, useGroup, useGroupAction } from "@/hooks/useGroups";
import { useSettings } from "@/hooks/useSettings";
import {
  CONTEXT_LENGTHS,
  formatLength,
  isHost,
  lengthInWords,
  listNames,
  modelChoices,
  shortLabel,
  phaseOf,
  shorterLabel,
  type ModelChoice,
} from "@/lib/groups";
import { GroupFaces } from "./parts";

/**
 * The host picks what the group runs, and how long its conversations can
 * get: one choice for the whole group, since every computer keeps room for
 * the same length. At the start, or while paused.
 */
export default function ModelsScreen({ id }: { id: string }) {
  const navigate = useNavigate();
  const { data: info } = useGroup(id);
  const { data: catalogue } = useCatalogue();
  const action = useGroupAction(id);
  const [picked, setPicked] = useState<string>();
  // A length changed for the person, rather than by them, is said out loud:
  // shortened is set when picking a model brought the length down, and
  // touched once they have chosen a length themselves.
  const [shortened, setShortened] = useState<{
    from: number;
    to: number;
    model: string;
  }>();
  const [touched, setTouched] = useState(false);
  const [starting, setStarting] = useState(false);
  const { settingsData } = useSettings();

  if (!info)
    return (
      <Frame>
        <Loading label="Opening your group" />
      </Frame>
    );
  const phase = phaseOf(info);
  const switching = phase === "paused";
  if (!isHost(info) || (phase !== "lobby" && !switching)) {
    return <Navigate to="/group/$id" params={{ id }} replace />;
  }

  const snapshot = info.snapshot;
  const room = snapshot?.room;
  const members = (snapshot?.members ?? []).filter(
    (m) => !switching || m.present,
  );
  // The runner plans the room for one length; choosing another asks it to
  // plan again, so everything shown is for the length shown. Switching keeps
  // the length the group was planned for.
  const roomLength = room?.context;
  const choices = modelChoices(room?.options, catalogue, members);
  const setLength = (context: number) => {
    if (context !== roomLength) action.mutate({ op: "length", context });
  };
  const runs = (c: ModelChoice) => c.status === "ready" || c.status === "alone";
  const chosen =
    choices.find((c) => c.name === picked && runs(c)) ??
    choices.find((c) => c.best);

  // Starting stays on this screen until the group has left the lobby (or
  // the pause, when switching): then the redirect above moves on, so the
  // lobby never shows again on the way to getting ready.
  const start = () => {
    if (!chosen) return;
    setStarting(true);
    action.mutate(
      {
        op: switching ? "switch" : "load",
        model: chosen.name,
        context: switching ? undefined : roomLength,
      },
      { onError: () => setStarting(false) },
    );
  };

  return (
    <Frame
      left={
        <BarButton
          onClick={() =>
            navigate({ to: "/group/$id", params: { id }, replace: true })
          }
        >
          ← Back to the group
        </BarButton>
      }
    >
      {!switching && <ShowConsidering id={id} model={chosen?.name} />}
      <div className="flex min-h-0 flex-1 flex-col">
        <div className="flex-1 overflow-y-auto px-8 py-10 md:px-14 md:py-11">
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div>
              <h1 className="font-serif text-[26px] font-semibold text-ink">
                Choose a model
              </h1>
              <p className="mt-1.5 font-serif text-[15px] text-muted">
                Bigger models give better answers. Your group decides what fits.
              </p>
            </div>
            <GroupFaces members={members} />
          </div>

          {!switching && roomLength !== undefined && (
            <LengthChooser
              value={roomLength}
              pending={action.isPending}
              onChange={(l) => {
                setTouched(true);
                setShortened(undefined);
                setLength(l);
              }}
            />
          )}

          {!switching && roomLength !== undefined && shortened ? (
            <LengthNotice
              undo={() => {
                setLength(shortened.from);
                setShortened(undefined);
                setPicked(undefined);
              }}
            >
              Conversation length is now {formatLength(shortened.to)}, the
              longest {shortened.model} fits. It was{" "}
              {formatLength(shortened.from)}.
            </LengthNotice>
          ) : !switching &&
            !touched &&
            roomLength !== undefined &&
            (settingsData?.ContextLength ?? 0) > roomLength ? (
            <LengthNotice>
              Your Settings ask for conversations up to{" "}
              {formatLength(settingsData!.ContextLength)}. Nothing fits that on
              these computers, so the group starts at {formatLength(roomLength)}
              .
            </LengthNotice>
          ) : null}

          <div
            role="radiogroup"
            aria-label="Models"
            className="mt-8 grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3"
          >
            {choices.map((c, i) => (
              <ModelCard
                key={c.name}
                index={i}
                choice={c}
                chosen={c === chosen}
                onPick={() => {
                  setPicked(c.name);
                  // A model that fits only shorter conversations can still
                  // be chosen: the length comes down to what it holds.
                  if (c.status === "shorter" && roomLength !== undefined) {
                    setShortened({
                      from: roomLength,
                      to: c.maxContext,
                      model: c.title,
                    });
                    setLength(c.maxContext);
                  }
                }}
              />
            ))}
          </div>
          {choices.length === 0 && (
            <InlineLoading
              className="mt-8 max-w-sm"
              label="Working out what your group can run"
            />
          )}
        </div>
        <footer className="flex flex-wrap items-center justify-between gap-4 border-t border-line-soft px-8 py-5 md:px-14">
          <p className="font-serif text-sm text-muted">
            {action.error ? (
              <span role="alert" className="text-fault">
                {action.error.message}
              </span>
            ) : (
              "Each computer downloads only its part."
            )}
          </p>
          <Button
            variant="primary"
            size="lg"
            disabled={!chosen || action.isPending || starting}
            onClick={start}
          >
            {starting
              ? "Starting…"
              : chosen
                ? `${switching ? "Switch to" : "Start with"} ${chosen.title}`
                : "Choose a model"}
          </Button>
        </footer>
      </div>
    </Frame>
  );
}

/** Says the conversation length changed without being chosen, and why. */
function LengthNotice({
  children,
  undo,
}: React.PropsWithChildren<{ undo?: () => void }>) {
  return (
    <div
      role="status"
      className="k-rise mt-4 flex max-w-3xl items-center gap-4 rounded-lg border border-line bg-card px-4 py-3"
    >
      <span
        aria-hidden
        className="h-1.5 w-1.5 shrink-0 rounded-full bg-saffron-bright"
      />
      <p className="flex-1 font-serif text-sm text-ink-2">{children}</p>
      {undo && (
        <button
          type="button"
          onClick={undo}
          className="shrink-0 font-mono text-[11px] text-muted transition-colors hover:text-saffron-bright"
        >
          Undo
        </button>
      )}
    </div>
  );
}

/**
 * How long a conversation can get, for the whole group. Every computer
 * keeps memory aside for it, so a longer one leaves room for smaller models.
 */
function LengthChooser({
  value,
  pending,
  onChange,
}: {
  value: number;
  pending?: boolean;
  onChange: (length: number) => void;
}) {
  return (
    <div className="mt-7 flex flex-wrap items-center gap-x-4 gap-y-2.5">
      <span className="font-serif text-[15px] text-ink">
        Conversation length
      </span>
      <div
        role="radiogroup"
        aria-label="Conversation length"
        className="flex flex-wrap gap-1.5"
      >
        {CONTEXT_LENGTHS.map((l) => (
          <button
            key={l}
            type="button"
            role="radio"
            aria-checked={l === value}
            disabled={pending}
            onClick={() => onChange(l)}
            className={clsx(
              "rounded-full border px-2.5 py-1 font-mono text-[11px] transition-colors",
              l === value
                ? "border-saffron-dim bg-card-chosen text-saffron-bright"
                : "border-line text-muted hover:border-line-strong hover:text-ink-2",
            )}
          >
            {formatLength(l)}
          </button>
        ))}
      </div>
      <span className="font-serif text-[13px] text-faint">
        Up to {lengthInWords(value)} per conversation. Longer needs more memory
        on every computer.
      </span>
    </div>
  );
}

export function ModelCard({
  choice,
  chosen,
  onPick,
  index = 0,
}: {
  choice: ModelChoice;
  chosen: boolean;
  onPick: () => void;
  index?: number;
}) {
  const short = choice.status === "short";
  const shorter = choice.status === "shorter";
  return (
    <button
      type="button"
      role="radio"
      aria-checked={chosen}
      disabled={short}
      onClick={onPick}
      style={{ animationDelay: `${index * 40}ms` }}
      className={clsx(
        "k-rise flex flex-col rounded-[10px] border p-5 text-left transition-[background-color,border-color] duration-200",
        chosen
          ? "border-[1.5px] border-saffron bg-card-chosen"
          : "border-line bg-card enabled:hover:bg-card-hover",
      )}
    >
      <div className="flex items-start justify-between gap-2">
        <span className="font-serif text-lg font-semibold text-ink">
          {choice.title}
        </span>
        {choice.best && (
          <span className="shrink-0 rounded-[3px] bg-saffron px-[7px] py-[3px] font-mono text-[10px] font-semibold text-on-saffron">
            BEST FOR YOU
          </span>
        )}
      </div>
      {choice.blurb && (
        <p className="mt-2 font-serif text-sm leading-[1.55] text-ink-2">
          {choice.blurb}
        </p>
      )}
      {choice.suggestedBy.length > 0 && (
        <p className="mt-3 font-mono text-[11px] text-saffron-bright">
          {listNames(choice.suggestedBy)}{" "}
          {choice.suggestedBy.length === 1 && choice.suggestedBy[0] !== "You"
            ? "suggests this"
            : "suggest this"}
        </p>
      )}
      <p
        className={clsx(
          "mt-4 font-mono text-xs",
          short || shorter ? "text-muted" : "text-ok",
        )}
      >
        {short
          ? shortLabel(choice.shortBytes)
          : shorter
            ? shorterLabel(choice.maxContext)
            : choice.status === "alone"
              ? "Runs on this computer alone"
              : choice.fastest
                ? "Ready · fastest"
                : "Ready for your group"}
      </p>
    </button>
  );
}

/**
 * Tells the group which model the host is looking at, each time it changes,
 * so the members see the choice being made rather than only that it is.
 */
function ShowConsidering({ id, model }: { id: string; model?: string }) {
  const consider = useGroupAction(id);
  const shown = useRef<string>(undefined);
  const { mutate } = consider;
  useEffect(() => {
    if (!model || model === shown.current) return;
    shown.current = model;
    mutate({ op: "consider", model });
  }, [model, mutate]);
  return null;
}
