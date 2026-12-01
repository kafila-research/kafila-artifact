import clsx from "clsx";
import { useState } from "react";
import { Link, useNavigate } from "@tanstack/react-router";
import CaravanStrip from "@/components/brand/CaravanStrip";
import CaravanLoader from "@/components/brand/CaravanLoader";
import { AppNav } from "@/components/layout/AppNav";
import { Frame } from "@/components/layout/layout";
import { Button } from "@/components/kit/Button";
import { CodeBoxes } from "@/components/kit/CodeBoxes";
import type { Machine } from "@/gotypes";
import { useJoinGroup, useMachine, useStartGroup } from "@/hooks/useGroups";
import { ProblemError } from "@/lib/groups-api";
import { codeCells, codeComplete, invalidCell } from "@/lib/groups";

/**
 * The first screen: start a group or join one. A computer that can't take
 * part is told why, and can still chat on its own.
 */
export default function Welcome({ code }: { code?: string }) {
  const { data, isLoading } = useMachine();
  const machine = data?.machine;
  const deviceName = data?.deviceName;
  return (
    <Frame right={<AppNav />}>
      <WelcomeView
        machine={machine}
        deviceName={deviceName}
        checking={isLoading}
        code={code}
      />
    </Frame>
  );
}

export function WelcomeView({
  machine,
  deviceName,
  checking,
  code,
}: {
  machine?: Machine;
  deviceName?: string;
  checking?: boolean;
  code?: string;
}) {
  const unsupported = !!machine && !machine.can_hold;
  const blocked = checking || unsupported;
  return (
    <div className="k-rise flex flex-1 flex-col items-center justify-center overflow-y-auto px-4 py-10">
      <CaravanStrip size={72} />
      <h1 className="mt-6 font-serif text-[30px] font-semibold text-ink">
        Run AI together
      </h1>
      <p className="mt-2 max-w-lg text-center font-serif text-base text-muted">
        Team up with people you trust. Your computers share the work.
      </p>

      {unsupported && <Unsupported machine={machine} />}

      <div className="mt-10 flex flex-wrap justify-center gap-5">
        {/* A join link makes joining the one thing this screen is for. */}
        <StartCard disabled={blocked} highlight={!code} />
        <JoinCard disabled={blocked} initial={code} />
      </div>

      {unsupported && (
        <Link
          to="/c/$chatId"
          params={{ chatId: "new" }}
          className="mt-8 font-mono text-[13px] text-ink-2 underline decoration-line-strong underline-offset-4 hover:text-ink"
        >
          Chat on this computer only
        </Link>
      )}

      <div className="mt-10 flex h-4 items-center gap-3 font-mono text-xs text-faint">
        {checking ? (
          <>
            <CaravanLoader size="sm" />
            Checking what this computer can do
          </>
        ) : (
          [deviceName, machine?.device].filter(Boolean).join(" · ")
        )}
      </div>
    </div>
  );
}

function Unsupported({ machine }: { machine: Machine }) {
  return (
    <div
      role="alert"
      className="mt-8 max-w-[620px] rounded-[10px] border border-fault-line bg-card px-6 py-4"
    >
      <p className="font-serif text-[15px] text-ink">{machine.reason}</p>
      {machine.detail && (
        <p className="mt-1 font-serif text-sm text-muted">{machine.detail}</p>
      )}
    </div>
  );
}

function Card({
  highlight,
  disabled,
  children,
}: React.PropsWithChildren<{ highlight?: boolean; disabled?: boolean }>) {
  return (
    <section
      aria-disabled={disabled || undefined}
      className={clsx(
        "flex w-[300px] flex-col rounded-[10px] border bg-card p-6 transition-[border-color,opacity] duration-200",
        highlight ? "border-saffron" : "border-line",
        disabled && "opacity-50",
      )}
    >
      {children}
    </section>
  );
}

function StartCard({
  disabled,
  highlight,
}: {
  disabled?: boolean;
  highlight?: boolean;
}) {
  const navigate = useNavigate();
  const start = useStartGroup();
  const [naming, setNaming] = useState(false);
  const [name, setName] = useState("");

  const submit = (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = name.trim();
    if (!trimmed) return;
    start.mutate(trimmed, {
      onSuccess: (info) =>
        navigate({ to: "/group/$id", params: { id: info.session.id } }),
      onError: (err) => {
        if (
          err instanceof ProblemError &&
          err.code === "live_session_exists" &&
          err.problem.sessionId
        ) {
          navigate({ to: "/group/$id", params: { id: err.problem.sessionId } });
        }
      },
    });
  };

  return (
    <Card highlight={highlight && !disabled} disabled={disabled}>
      <h2 className="font-serif text-[19px] font-semibold text-ink">
        Start a group
      </h2>
      <p className="mt-2 font-serif text-sm leading-[1.55] text-muted">
        You get a code to send to friends or family.
      </p>
      {naming ? (
        <form onSubmit={submit} className="mt-5 flex flex-col gap-3">
          <input
            autoFocus
            value={name}
            onChange={(e) => setName(e.target.value)}
            maxLength={60}
            placeholder="Family group"
            aria-label="Group name"
            className="rounded-md border border-line-strong bg-field px-3 py-2 font-serif text-[15px] text-ink placeholder:text-faint focus:border-saffron-bright focus:outline-none"
          />
          <Button
            type="submit"
            variant="primary"
            disabled={!name.trim() || start.isPending}
          >
            {start.isPending ? "Starting…" : "Start group"}
          </Button>
          {start.error && (
            <p role="alert" className="font-serif text-[13px] text-fault">
              {start.error.message}
            </p>
          )}
        </form>
      ) : (
        <button
          type="button"
          disabled={disabled}
          onClick={() => setNaming(true)}
          className="mt-5 self-start font-mono text-[13px] text-saffron-bright hover:underline disabled:text-faint disabled:no-underline"
        >
          Start →
        </button>
      )}
    </Card>
  );
}

function JoinCard({
  disabled,
  initial,
}: {
  disabled?: boolean;
  initial?: string;
}) {
  const navigate = useNavigate();
  const join = useJoinGroup();
  const [cells, setCells] = useState(() => codeCells(initial ?? ""));
  const [serverAt, setServerAt] = useState(-1);

  const typedBad = invalidCell(cells);
  const invalid = typedBad !== -1 ? typedBad : serverAt;

  const submit = (next: string[]) => {
    if (!codeComplete(next) || join.isPending) return;
    setServerAt(-1);
    join.mutate(next.join(""), {
      onSuccess: (info) =>
        navigate({ to: "/group/$id", params: { id: info.session.id } }),
      onError: (err) => {
        if (!(err instanceof ProblemError)) return;
        if (err.code === "invalid_code" && err.problem.at !== undefined)
          setServerAt(err.problem.at);
        if (err.code === "live_session_exists" && err.problem.sessionId)
          navigate({ to: "/group/$id", params: { id: err.problem.sessionId } });
      },
    });
  };

  return (
    <Card disabled={disabled}>
      <h2 className="font-serif text-[19px] font-semibold text-ink">
        Join a group
      </h2>
      <p className="mt-2 font-serif text-sm leading-[1.55] text-muted">
        Enter the code someone sent you.
      </p>
      <div className="mt-5">
        <CodeBoxes
          cells={cells}
          onChange={(c) => {
            setCells(c);
            setServerAt(-1);
            join.reset();
          }}
          onComplete={submit}
          invalid={invalid}
          disabled={disabled || join.isPending}
          autoFocus={!!initial}
        />
      </div>
      {invalid !== -1 ? (
        <p role="alert" className="mt-3 font-serif text-[13px] text-fault">
          Codes use the letters A to Z and the numbers 2 to 7.
        </p>
      ) : join.error ? (
        <p role="alert" className="mt-3 font-serif text-[13px] text-fault">
          {join.error.message}
        </p>
      ) : null}
      {initial && codeComplete(cells) && !join.isPending && (
        <Button
          variant="primary"
          className="mt-4 self-start"
          disabled={disabled}
          onClick={() => submit(cells)}
        >
          Join →
        </Button>
      )}
      {join.isPending && (
        <p className="mt-4 flex items-center gap-3 font-mono text-xs text-muted">
          <CaravanLoader size="sm" />
          Joining
        </p>
      )}
    </Card>
  );
}
