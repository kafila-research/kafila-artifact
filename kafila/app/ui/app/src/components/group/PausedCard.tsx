import type { CatalogueModel, SessionInfo } from "@/gotypes";
import { Avatar } from "@/components/kit/Avatar";
import { Button } from "@/components/kit/Button";
import { ConfirmButton } from "@/components/kit/ConfirmButton";
import { useGroupAction } from "@/hooks/useGroups";
import {
  hostOf,
  isHost,
  listNames,
  memberTone,
  modelTitle,
  offlineMembers,
  switchCandidate,
} from "@/lib/groups";

/**
 * What a group shows while someone is offline: who, what that means for
 * replies, and what the host can do about it.
 */
export function PausedCard({
  info,
  catalogue,
}: {
  info: SessionInfo;
  catalogue?: CatalogueModel[];
}) {
  const action = useGroupAction(info.session.id);
  const snapshot = info.snapshot;
  const gone = offlineMembers(snapshot);
  const names = gone.map((m) => m.name || "Someone");
  const model = modelTitle(snapshot?.model, catalogue);
  const all = snapshot?.members?.length ?? 0;
  const actions = new Set(snapshot?.actions ?? []);
  const host = isHost(info);
  const candidate = switchCandidate(snapshot, catalogue);
  const canSwitch = host && actions.has("switch") && candidate;
  const same = candidate?.name === snapshot?.model;
  const canWait = host && actions.has("wait") && !snapshot?.waiting;
  const who = listNames(names) || "A computer";
  const one = gone.length <= 1;

  return (
    <section
      role="status"
      className="w-full max-w-[520px] k-rise rounded-xl border border-line bg-card p-7 text-left"
    >
      <div className="flex gap-1.5">
        {gone.map((m) => (
          <Avatar
            key={m.peer_id}
            name={m.name}
            tone={memberTone(m)}
            size={36}
          />
        ))}
      </div>
      <h2 className="mt-4 font-serif text-[19px] font-semibold text-ink">
        {one && names[0] ? `${names[0]}'s computer` : who} went offline
      </h2>
      <p className="mt-2 font-serif text-[15px] leading-[1.6] text-ink-2">
        {model} needs {all === 2 ? "both" : `all ${all}`} computers, so replies
        are paused. Your chat is saved and will pick up where it left off.
      </p>

      {host ? (
        <div className="mt-5 flex flex-wrap gap-2.5">
          {canWait && (
            <Button
              variant="primary"
              disabled={action.isPending}
              onClick={() => action.mutate({ op: "wait" })}
            >
              Keep waiting
            </Button>
          )}
          {canSwitch && (
            <Button
              variant={canWait ? "outline" : "primary"}
              disabled={action.isPending}
              onClick={() =>
                action.mutate({ op: "switch", model: candidate.name })
              }
            >
              {same
                ? `Carry on without ${one ? names[0] || "them" : "them"}`
                : `Switch to ${candidate.title} for now`}
            </Button>
          )}
          <ConfirmButton
            confirm="End for everyone?"
            onConfirm={() => action.mutate({ op: "end" })}
            disabled={action.isPending}
            size="md"
          >
            End group
          </ConfirmButton>
        </div>
      ) : (
        <p className="mt-5 font-serif text-sm text-muted">
          {hostOf(snapshot)?.name || "The host"} can wait, or switch to a model
          that fits the computers still here.
        </p>
      )}

      {action.error && (
        <p role="alert" className="mt-3 font-serif text-[13px] text-fault">
          {action.error.message}
        </p>
      )}
      <p className="mt-4 font-mono text-[11px] text-faint">
        {snapshot?.waiting
          ? `Replies start again when ${one ? names[0] || "it" : "they"} ${one ? "is" : "are"} back.`
          : `If ${one ? names[0] || "it" : "they"} come${one ? "s" : ""} back, the group can carry on.`}
      </p>
    </section>
  );
}
