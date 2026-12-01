import clsx from "clsx";
import { useState } from "react";
import type { CatalogueModel, Member, SessionInfo } from "@/gotypes";
import CaravanLoader from "@/components/brand/CaravanLoader";
import { Avatar } from "@/components/kit/Avatar";
import { ConfirmButton } from "@/components/kit/ConfirmButton";
import { Label } from "@/components/kit/Label";
import { Toggle } from "@/components/kit/Toggle";
import { useGroupAction } from "@/hooks/useGroups";
import { useSettings } from "@/hooks/useSettings";
import { isWindowsPlatform } from "@/lib/platform";
import {
  hostOf,
  memberName,
  memberStatus,
  memberTone,
  modelChoices,
  modelTitle,
} from "@/lib/groups";

/**
 * Screen 03b: what a guest sees while the host chooses a model. Who is here,
 * a way to say which model they would like, and what to do with the wait.
 */
export function GuestWaiting({
  info,
  catalogue,
}: {
  info: SessionInfo;
  catalogue?: CatalogueModel[];
}) {
  const snapshot = info.snapshot;
  const members = snapshot?.members ?? [];
  const host = hostOf(snapshot);
  const hostName = host?.name || "The host";
  const action = useGroupAction(info.session.id);
  const [suggesting, setSuggesting] = useState(false);
  const suggested = snapshot?.suggested;
  const canSuggest = (snapshot?.actions ?? []).includes("suggest");

  return (
    <div className="flex min-h-0 flex-1 flex-col md:flex-row">
      <div className="k-rise flex flex-1 flex-col items-center justify-center gap-9 overflow-y-auto px-8 py-12 text-center">
        <CaravanLoader size="wait" />
        <div className="flex flex-col items-center gap-2.5">
          <h1 className="font-serif text-[26px] font-semibold text-ink">
            {host?.name
              ? `You're in ${host.name}'s group`
              : `You're in ${snapshot?.group || info.session.name || "the group"}`}
          </h1>
          <p className="max-w-lg font-serif text-base text-muted">
            {snapshot?.considering ? (
              <>
                {hostName} is looking at{" "}
                <span className="text-ink">
                  {modelTitle(snapshot.considering, catalogue)}
                </span>
                . You'll be able to chat as soon as it's ready.
              </>
            ) : (
              <>
                {hostName} is choosing a model. You'll be able to chat as soon
                as it's ready.
              </>
            )}
          </p>
        </div>

        <ul className="flex flex-wrap justify-center gap-3">
          {members.map((m) => (
            <MemberPill key={m.peer_id} member={m} isHost={m === host} />
          ))}
        </ul>

        <div className="flex flex-col items-center gap-3">
          <div className="flex items-center gap-3">
            {canSuggest && (
              <button
                type="button"
                aria-expanded={suggesting}
                onClick={() => setSuggesting((s) => !s)}
                className="rounded-md border border-line-strong px-4 py-[9px] font-mono text-xs text-ink-2 transition-colors hover:border-saffron hover:text-saffron-bright"
              >
                {suggested ? "Change suggestion" : "Suggest a model"}
              </button>
            )}
            <ConfirmButton
              variant="quiet"
              size="md"
              confirm="Leave this group?"
              onConfirm={() => action.mutate({ op: "end" })}
            >
              Leave group
            </ConfirmButton>
          </div>
          {suggested && !suggesting && (
            <p className="font-mono text-[11px] text-saffron-bright">
              You suggested {modelTitle(suggested, catalogue)}. {hostName} can
              see it.
            </p>
          )}
          {suggesting && (
            <SuggestList
              info={info}
              catalogue={catalogue}
              current={suggested}
              onPick={(model) => {
                action.mutate({ op: "suggest", model });
                setSuggesting(false);
              }}
            />
          )}
          {action.error && (
            <p role="alert" className="font-serif text-[13px] text-fault">
              {action.error.message}
            </p>
          )}
        </div>
      </div>
      <WhileYouWait />
    </div>
  );
}

function MemberPill({ member, isHost }: { member: Member; isHost: boolean }) {
  const status = memberStatus(member);
  return (
    <li
      className={clsx(
        "k-rise flex items-center gap-2.5 rounded-full border bg-card py-[7px] pr-3.5 pl-[7px]",
        member.self ? "border-saffron-dim" : "border-line",
      )}
    >
      <Avatar name={member.name} tone={memberTone(member)} size={26} />
      <span className="font-serif text-sm text-ink">{memberName(member)}</span>
      <span
        className={clsx(
          "font-mono text-[11px]",
          isHost
            ? "text-muted"
            : status === "ready"
              ? "text-ok"
              : status === "away"
                ? "text-fault"
                : "text-muted",
        )}
      >
        {isHost
          ? "choosing"
          : status === "ready"
            ? "ready"
            : status === "away"
              ? "offline"
              : "joining"}
      </span>
    </li>
  );
}

/** The models the group can run, for a guest to say which they would like. */
function SuggestList({
  info,
  catalogue,
  current,
  onPick,
}: {
  info: SessionInfo;
  catalogue?: CatalogueModel[];
  current?: string;
  onPick: (model: string) => void;
}) {
  const room = info.snapshot?.room;
  const choices = modelChoices(
    room?.options,
    catalogue,
    info.snapshot?.members,
  ).filter((c) => c.status === "ready" || c.status === "alone");
  if (choices.length === 0) {
    return (
      <p className="font-serif text-sm text-muted">
        Nothing fits this group yet. More computers would help.
      </p>
    );
  }
  return (
    <ul
      aria-label="Models the group can run"
      className="k-rise mt-1 flex w-full max-w-md flex-col overflow-hidden rounded-lg border border-line bg-card text-left"
    >
      {choices.map((c) => (
        <li key={c.name} className="border-b border-line-soft last:border-b-0">
          <button
            type="button"
            onClick={() => onPick(c.name)}
            className="flex w-full items-center justify-between gap-3 px-4 py-3 transition-colors hover:bg-card-hover"
          >
            <span className="font-serif text-[15px] text-ink">{c.title}</span>
            <span className="font-mono text-[11px] text-faint">
              {c.name === current
                ? "your suggestion"
                : c.best
                  ? "best fit"
                  : ""}
            </span>
          </button>
        </li>
      ))}
    </ul>
  );
}

/** The right-hand panel: this computer is ready, and how to spend the wait. */
function WhileYouWait() {
  const { settingsData, setSettings } = useSettings();
  return (
    <aside className="k-fade flex flex-col gap-[18px] border-line-soft bg-sunken px-8 py-11 md:w-[340px] md:border-l">
      <Label>While you wait</Label>
      <div className="flex flex-col gap-1 border-b border-line-soft pb-4">
        <span className="font-serif text-[15px] text-ink">
          Your computer is ready to help
        </span>
        <span className="font-serif text-[13px] leading-[1.55] text-muted">
          Once a model is chosen, it will download its part. Keep Kafila open.
        </span>
      </div>
      <SettingRow
        title="Keep awake"
        description="So replies aren't paused."
        checked={settingsData?.KeepAwake ?? true}
        onChange={(v) => void setSettings({ KeepAwake: v })}
      />
      {!isWindowsPlatform() && (
        <SettingRow
          title="Notify me when ready"
          description="Go do something else."
          checked={settingsData?.NotifyReady ?? true}
          onChange={(v) => void setSettings({ NotifyReady: v })}
        />
      )}
    </aside>
  );
}

function SettingRow({
  title,
  description,
  checked,
  onChange,
}: {
  title: string;
  description: string;
  checked: boolean;
  onChange: (checked: boolean) => void;
}) {
  return (
    <div className="flex items-center justify-between gap-4">
      <div className="flex flex-col gap-[3px]">
        <span className="font-serif text-sm text-ink">{title}</span>
        <span className="font-serif text-xs text-muted">{description}</span>
      </div>
      <Toggle label={title} checked={checked} onChange={onChange} />
    </div>
  );
}
