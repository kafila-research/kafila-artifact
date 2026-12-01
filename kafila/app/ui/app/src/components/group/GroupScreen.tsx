import { useEffect, useState } from "react";
import { Link, useNavigate } from "@tanstack/react-router";
import type { CatalogueModel, SessionInfo } from "@/gotypes";
import clsx from "clsx";
import { Loading } from "@/components/brand/CaravanLoader";
import { Avatar } from "@/components/kit/Avatar";
import { AppNav } from "@/components/layout/AppNav";
import { BackButton, Frame } from "@/components/layout/layout";
import { Button } from "@/components/kit/Button";
import { ConfirmButton } from "@/components/kit/ConfirmButton";
import { Ellipsis } from "@/components/kit/Ellipsis";
import { Label } from "@/components/kit/Label";
import {
  useCatalogue,
  useDeleteGroup,
  useGroup,
  useGroupAction,
} from "@/hooks/useGroups";
import {
  failureText,
  formatCode,
  groupPower,
  hostOf,
  isHost,
  keptMembers,
  modelChoices,
  memberName,
  memberTone,
  modelTitle,
  phaseOf,
  setupProgress,
  timeLeft,
  type GroupPhase,
} from "@/lib/groups";
import { GroupCode, MemberList, PowerBar } from "./parts";
import { PausedCard } from "./PausedCard";
import { GuestWaiting } from "./GuestWaiting";

/** A group, shown as whatever it is doing now. */
export default function GroupScreen({ id }: { id: string }) {
  const navigate = useNavigate();
  const { data: info, error } = useGroup(id);
  const { data: catalogue } = useCatalogue();
  const phase = info ? phaseOf(info) : undefined;

  // Once the group is ready, the next thing anyone wants is to chat. Only
  // on the way in: coming back to a running group's page stays here.
  // Arriving at running from getting ready, the ready screen stays until
  // the chat opens, rather than the running group's screen showing for a
  // moment on the way.
  const [seen, setSeen] = useState<{ phase?: GroupPhase; arriving: boolean }>({
    arriving: false,
  });
  if (phase !== seen.phase) {
    setSeen({
      phase,
      arriving: phase === "running" && seen.phase === "getting-ready",
    });
  }
  const arriving = seen.arriving && phase === "running";
  useEffect(() => {
    if (!arriving) return;
    navigate({
      to: "/c/$chatId",
      params: { chatId: "new" },
      search: { group: id },
      replace: true,
    });
  }, [arriving, id, navigate]);

  return (
    <Frame
      left={phase && !inFunnel(phase) ? <BackButton /> : undefined}
      right={<Bar info={info} phase={phase} />}
    >
      {error ? (
        <Centered>
          <p className="font-serif text-[15px] text-muted">
            This group isn't here any more.
          </p>
          <Link
            to="/"
            className="mt-4 font-mono text-[13px] text-ink-2 underline"
          >
            Back to start
          </Link>
        </Centered>
      ) : !info ? (
        <Loading label="Opening your group" />
      ) : (
        <GroupBody
          info={info}
          phase={arriving ? "getting-ready" : phase!}
          catalogue={catalogue}
        />
      )}
    </Frame>
  );
}

/**
 * The steps into a group, from starting it to its model being ready. Along
 * them there is one way out, ending or leaving the group; chats and Settings
 * wait until it runs.
 */
function inFunnel(phase: GroupPhase): boolean {
  return (
    phase === "starting" ||
    phase === "lobby" ||
    phase === "planning" ||
    phase === "getting-ready"
  );
}

function Bar({ info, phase }: { info?: SessionInfo; phase?: GroupPhase }) {
  const action = useGroupAction(info?.session.id ?? "");
  // A guest waiting in the lobby leaves from the screen itself.
  const guestWaiting = !!info && !isHost(info) && phase === "lobby";
  return (
    <>
      {info?.live && !guestWaiting && (
        <span onMouseDown={(e) => e.stopPropagation()}>
          <ConfirmButton
            confirm={isHost(info) ? "End for everyone?" : "Leave this group?"}
            onConfirm={() => action.mutate({ op: "end" })}
          >
            {isHost(info) ? "End group" : "Leave group"}
          </ConfirmButton>
        </span>
      )}
      <AppNav />
    </>
  );
}

function Centered({ children }: React.PropsWithChildren) {
  return (
    <div className="flex flex-1 flex-col items-center justify-center px-4 py-10 text-center">
      {children}
    </div>
  );
}

export function GroupBody({
  info,
  phase,
  catalogue,
}: {
  info: SessionInfo;
  phase: GroupPhase;
  catalogue?: CatalogueModel[];
}) {
  switch (phase) {
    case "starting":
      return <Starting info={info} />;
    case "lobby":
      if (!isHost(info)) {
        return <GuestWaiting info={info} catalogue={catalogue} />;
      }
      return <Lobby info={info} catalogue={catalogue} />;
    // Planning is the first step of getting ready, and is shown as one.
    case "planning":
    case "getting-ready":
      return <GettingReady info={info} catalogue={catalogue} />;
    case "running":
      return <Running info={info} catalogue={catalogue} />;
    case "paused":
      return (
        <Centered>
          <PausedCard info={info} catalogue={catalogue} />
        </Centered>
      );
    default:
      return <Ended info={info} catalogue={catalogue} />;
  }
}

function Starting({ info }: { info: SessionInfo }) {
  return (
    <Loading
      label={
        isHost(info)
          ? "Setting up your group"
          : `Connecting to ${formatCode(info.session.code)}`
      }
    />
  );
}

/** The two halves of the lobby and the setup screens. */
function Split({
  left,
  right,
}: {
  left: React.ReactNode;
  right: React.ReactNode;
}) {
  return (
    <div className="flex min-h-0 flex-1 flex-col md:flex-row">
      <div className="k-rise flex-1 overflow-y-auto px-8 py-10 md:px-14 md:py-12">
        {left}
      </div>
      <aside className="k-fade flex flex-col border-line-soft bg-sunken px-8 py-10 md:w-[380px] md:border-l md:px-9 md:py-12">
        {right}
      </aside>
    </div>
  );
}

function GroupTitle({ info }: { info: SessionInfo }) {
  return (
    <h1 className="font-serif text-[26px] font-semibold text-ink">
      {info.snapshot?.group || info.session.name || "Your group"}
    </h1>
  );
}

function Lobby({
  info,
  catalogue,
}: {
  info: SessionInfo;
  catalogue?: CatalogueModel[];
}) {
  const snapshot = info.snapshot;
  const members = snapshot?.members ?? [];
  const host = isHost(info);
  // What the group can run at the length it would start with: the host's
  // own, or the longest anything fits.
  const room = snapshot?.room;
  const choices = modelChoices(room?.options, catalogue, members);
  const power = groupPower(choices);
  const canChoose =
    host &&
    (snapshot?.actions ?? []).includes("load") &&
    choices.some((c) => c.status === "ready" || c.status === "alone");
  const code = snapshot?.code || info.session.code;

  return (
    <Split
      left={
        <div className="max-w-[560px]">
          <GroupTitle info={info} />
          <p className="mt-1.5 font-serif text-[15px] text-muted">
            {host
              ? "Send this code to anyone you want to add."
              : "Anyone else with this code can join too."}
          </p>
          {code && (
            <div className="mt-6">
              <GroupCode code={code} />
            </div>
          )}
          <div className="mt-10">
            <MemberList members={members} />
          </div>
        </div>
      }
      right={
        <>
          <Label>Group power</Label>
          <div className="mt-4">
            <PowerBar members={members} />
          </div>
          <p className="mt-6 font-serif text-[17px] leading-[1.5] text-ink">
            {power.headline}
          </p>
          <p className="mt-2 font-serif text-sm text-muted">{power.hint}</p>
          <div className="flex-1" />
          {host ? (
            <Link
              to="/group/$id/models"
              params={{ id: info.session.id }}
              disabled={!canChoose}
              className="mt-8"
            >
              <Button
                variant="primary"
                size="lg"
                className="w-full"
                disabled={!canChoose}
                tabIndex={-1}
              >
                Choose a model
              </Button>
            </Link>
          ) : (
            <p className="mt-8 font-serif text-[15px] text-ink-2">
              Waiting for {hostOf(snapshot)?.name || "the host"} to choose a
              model
              <Ellipsis />
            </p>
          )}
        </>
      }
    />
  );
}

function GettingReady({
  info,
  catalogue,
}: {
  info: SessionInfo;
  catalogue?: CatalogueModel[];
}) {
  const snapshot = info.snapshot;
  const members = snapshot?.members ?? [];
  const model = modelTitle(snapshot?.model, catalogue) || "the model";
  const planning =
    phaseOf(info) === "planning" || members.every((m) => !m.setup);
  const allReady =
    members.length > 0 && members.every((m) => m.setup?.stage === "ready");
  const left = timeLeft(snapshot);
  return (
    <div className="flex-1 overflow-y-auto">
      <div className="k-rise mx-auto flex max-w-[760px] flex-col gap-7 px-8 py-11 md:px-[52px]">
        <div className="flex flex-col gap-2">
          <h1 className="font-serif text-2xl font-semibold text-ink">
            {allReady ? `${model} is ready` : `Getting ${model} ready`}
          </h1>
          <p className="font-serif text-[15px] text-muted">
            {allReady
              ? "Everyone in the group can start chatting."
              : planning
                ? "Working out which part each computer runs."
                : `${left ? `${left} ` : ""}Each computer is getting its own part.`}
          </p>
        </div>
        <div className="flex h-[22px] gap-1">
          {members.map((m) => {
            const { fill, working } = setupProgress(m, snapshot);
            const tone = memberTone(m);
            return (
              <div
                key={m.peer_id}
                className="relative overflow-hidden bg-line"
                style={{ flex: `${Math.max(m.working_set_bytes, 1)} 1 0` }}
              >
                <div
                  className={clsx(
                    "absolute inset-y-0 left-0 transition-[width] duration-700 ease-out",
                    tone === "self" ? "bg-saffron" : "bg-sand",
                  )}
                  style={{ width: `${fill}%` }}
                />
                {working && (
                  <div
                    aria-hidden
                    className="absolute top-0 h-full w-[18%] animate-[hop_1.8s_ease-in-out_infinite] bg-gradient-to-r from-transparent via-white/25 to-transparent"
                  />
                )}
              </div>
            );
          })}
        </div>
        <ul className="flex flex-col gap-2.5">
          {members.map((m) => (
            <li key={m.peer_id} className="flex items-center gap-3.5">
              <Avatar name={m.name} tone={memberTone(m)} size={26} />
              <span className="w-[140px] truncate font-serif text-[15px] text-ink">
                {memberName(m)}
              </span>
              <span
                className={clsx(
                  "font-mono text-xs",
                  m.setup?.stage === "ready" ? "text-ok" : "text-muted",
                )}
              >
                {setupProgress(m, snapshot).status}
              </span>
            </li>
          ))}
        </ul>
        <p className="font-mono text-[11px] text-faint">
          You can close this window. Kafila keeps going in the background.
        </p>
      </div>
    </div>
  );
}

function Running({
  info,
  catalogue,
}: {
  info: SessionInfo;
  catalogue?: CatalogueModel[];
}) {
  const snapshot = info.snapshot;
  return (
    <Split
      left={
        <div className="max-w-[560px]">
          <GroupTitle info={info} />
          <p className="mt-1.5 font-serif text-[15px] text-muted">
            Running {modelTitle(snapshot?.model, catalogue)} on{" "}
            {snapshot?.members?.length === 1
              ? "this computer"
              : `${snapshot?.members?.length ?? 0} computers`}
            . Everyone in the group can chat.
          </p>
          <div className="mt-10">
            <MemberList members={snapshot?.members ?? []} />
          </div>
        </div>
      }
      right={
        <>
          <Label>Ready</Label>
          <p className="mt-4 font-serif text-[17px] leading-[1.5] text-ink">
            Your chats are private to you. We do not have access to them.
          </p>
          <div className="flex-1" />
          <Link
            to="/c/$chatId"
            params={{ chatId: "new" }}
            search={{ group: info.session.id }}
            className="mt-8"
          >
            <Button
              variant="primary"
              size="lg"
              className="w-full"
              tabIndex={-1}
            >
              Start a chat
            </Button>
          </Link>
        </>
      }
    />
  );
}

function Ended({
  info,
  catalogue,
}: {
  info: SessionInfo;
  catalogue?: CatalogueModel[];
}) {
  const navigate = useNavigate();
  const remove = useDeleteGroup();
  const failed = info.session.state === "failed";
  const code = info.snapshot?.error?.code || info.session.error_code;
  const model = modelTitle(info.session.model, catalogue);
  return (
    <div className="flex-1 overflow-y-auto px-8 py-10 md:px-14 md:py-12">
      <div className="max-w-[560px]">
        <GroupTitle info={info} />
        <p className="mt-1.5 font-serif text-[15px] text-muted">
          {failed || code
            ? failureText(code, hostOf(info.snapshot)?.name)
            : info.session.state === "interrupted"
              ? "This group stopped when Kafila closed."
              : model
                ? `This group ran ${model}. It has ended.`
                : "This group has ended."}
        </p>
        <div className="mt-8 flex gap-2.5">
          <Button variant="primary" onClick={() => navigate({ to: "/" })}>
            Start or join a group
          </Button>
          <ConfirmButton
            size="md"
            variant="outline"
            confirm="Delete it and its chats?"
            onConfirm={() =>
              remove.mutate(info.session.id, {
                onSuccess: () => navigate({ to: "/" }),
              })
            }
          >
            Delete group
          </ConfirmButton>
        </div>
        {keptMembers(info).length > 0 && (
          <div className="mt-10">
            <MemberList
              label="Who was in it"
              members={keptMembers(info)}
              ended
            />
          </div>
        )}
      </div>
    </div>
  );
}
