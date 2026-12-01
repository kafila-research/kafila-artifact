// The pieces the group screens share: who is in a group, its code, and
// how much it can run.

import clsx from "clsx";
import { useState } from "react";
import type { Member } from "@/gotypes";
import { Avatar, AvatarStack } from "@/components/kit/Avatar";
import { Button } from "@/components/kit/Button";
import { Ellipsis } from "@/components/kit/Ellipsis";
import { Label } from "@/components/kit/Label";
import {
  computersLabel,
  formatCode,
  inviteLink,
  memberName,
  memberStatus,
  memberTone,
  modelTitle,
} from "@/lib/groups";
import { useCatalogue } from "@/hooks/useGroups";

export function MemberRow({
  member,
  status = memberStatus(member),
}: {
  member: Member;
  status?: ReturnType<typeof memberStatus> | "gone";
}) {
  const joining = status === "joining";
  const { data: catalogue } = useCatalogue();
  return (
    <li
      className={clsx(
        "k-rise flex items-center gap-3.5 rounded-lg border bg-card px-4 py-3 transition-[border-color] duration-300",
        joining ? "border-dashed border-line-strong" : "border-line",
      )}
    >
      <Avatar name={member.name} tone={memberTone(member)} />
      <div className="min-w-0 flex-1">
        <div className="truncate font-serif text-[15px] text-ink">
          {memberName(member)}
        </div>
        {member.device && (
          <div className="truncate font-mono text-[11px] text-faint">
            {member.device}
          </div>
        )}
        {member.suggests && !member.self && (
          <div className="truncate font-mono text-[11px] text-saffron-bright">
            Suggests {modelTitle(member.suggests, catalogue)}
          </div>
        )}
      </div>
      <span
        className={clsx(
          "font-mono text-xs",
          status === "ready" && "text-ok",
          status === "joining" && "text-muted",
          status === "away" && "text-fault",
          status === "gone" && "text-faint",
        )}
      >
        {status === "ready" && "Ready"}
        {status === "joining" && (
          <>
            Joining
            <Ellipsis />
          </>
        )}
        {status === "away" && "Offline"}
      </span>
    </li>
  );
}

export function MemberList({
  members,
  label = "In this group",
  ended,
}: {
  members: Member[];
  label?: string;
  ended?: boolean;
}) {
  return (
    <div>
      <Label className="mb-3">{label}</Label>
      <ul className="flex flex-col gap-2">
        {members.map((m) => (
          <MemberRow
            key={m.peer_id}
            member={m}
            status={ended ? "gone" : undefined}
          />
        ))}
      </ul>
    </div>
  );
}

/** Copy something, and say so for a moment. */
function CopyButton({ text, label }: { text: string; label: string }) {
  const [copied, setCopied] = useState(false);
  return (
    <Button
      size="sm"
      onClick={async () => {
        try {
          await navigator.clipboard.writeText(text);
          setCopied(true);
          setTimeout(() => setCopied(false), 1500);
        } catch {
          // The clipboard can be refused; the code is on screen to type.
        }
      }}
    >
      {copied ? "Copied" : label}
    </Button>
  );
}

export function GroupCode({ code }: { code: string }) {
  return (
    <div>
      <div
        className="font-mono text-[40px] font-semibold tracking-[0.08em] text-saffron-bright select-all"
        aria-label={`Code ${code.split("").join(" ")}`}
      >
        {formatCode(code)}
      </div>
      <div className="mt-3 flex gap-2">
        <CopyButton text={formatCode(code)} label="Copy" />
        <CopyButton text={inviteLink(code)} label="Copy invite link" />
      </div>
      <p className="mt-3 font-serif text-[13px] text-faint">
        Anyone with this code can join until the group starts.
      </p>
    </div>
  );
}

/** Each computer's share of what the group can hold. */
export function PowerBar({ members }: { members: Member[] }) {
  const anyJoining = members.some((m) => memberStatus(m) === "joining");
  return (
    <div className="relative flex h-[22px] gap-[3px] overflow-hidden rounded-[3px]">
      {members.map((m) => {
        const tone = memberTone(m);
        return (
          <div
            key={m.peer_id}
            title={memberName(m)}
            className={clsx(
              "h-full rounded-[2px] transition-[flex-grow,background-color] duration-500 ease-out",
              tone === "self" && "bg-saffron",
              tone === "other" && "bg-sand",
              (tone === "joining" || tone === "away") && "bg-line-strong",
            )}
            style={{ flex: `${Math.max(m.working_set_bytes, 1)} 1 0` }}
          />
        );
      })}
      {anyJoining && (
        <div
          aria-hidden
          className="absolute top-0 h-full w-[14%] animate-[hop_2.4s_ease-in-out_infinite] bg-gradient-to-r from-transparent via-white/20 to-transparent"
        />
      )}
    </div>
  );
}

export function GroupFaces({ members }: { members: Member[] }) {
  return (
    <div className="flex items-center gap-2.5">
      <AvatarStack
        size={24}
        people={members.map((m) => ({ name: m.name, tone: memberTone(m) }))}
      />
      <span className="font-mono text-xs text-muted">
        {computersLabel(members.length)}
      </span>
    </div>
  );
}
