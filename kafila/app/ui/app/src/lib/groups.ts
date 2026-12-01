// What the app shows of a group, worked out from what the app's server
// reports: plain functions, so that every rule a screen follows is one place
// and testable without a screen.
//
// People see "groups"; the server and the runner call them sessions.

import type {
  CatalogueModel,
  Member,
  Option,
  SessionInfo,
  Snapshot,
} from "@/gotypes";

/** Where a group is, as a screen needs to know it. */
export type GroupPhase =
  | "starting" // measuring this computer, reaching the rendezvous
  | "lobby" // open for people to join, or waiting for the host to choose
  | "planning"
  | "getting-ready" // downloading and loading its parts
  | "running"
  | "paused" // someone went offline
  | "ended"
  | "failed";

export function phaseOf(info: SessionInfo): GroupPhase {
  const state = info.live
    ? (info.snapshot?.state ?? info.session.state)
    : info.session.state;
  switch (state) {
    case "probing":
    case "joining":
      return "starting";
    case "open":
    case "joined":
      return "lobby";
    case "planning":
      return "planning";
    case "fetching":
    case "loading":
      return "getting-ready";
    case "serving":
      return "running";
    case "degraded":
      return "paused";
    case "failed":
      return "failed";
    default:
      return "ended";
  }
}

export const isHost = (info: SessionInfo) => info.session.role === "host";

/** The group this computer is in now, if any. */
export function liveGroup(groups: SessionInfo[]): SessionInfo | undefined {
  return groups.find((g) => g.live);
}

export type MemberStatus = "ready" | "joining" | "away";

export function memberStatus(m: Member): MemberStatus {
  if (!m.present) return "away";
  return m.ready ? "ready" : "joining";
}

/** A person's initial, for their avatar. */
export function initial(name: string | undefined): string {
  const letter = (name ?? "").match(/\p{L}|\p{N}/u);
  return letter ? letter[0].toUpperCase() : "?";
}

/** What a member is called: "You" for this computer. */
export function memberName(m: Member): string {
  return m.self ? "You" : m.name || "Someone";
}

/**
 * The host, as a member sees the lobby: whoever opened it is first in the
 * list the host sends.
 */
export function hostOf(snapshot: Snapshot | undefined): Member | undefined {
  return snapshot?.members?.[0];
}

// A model a group could run, as the Choose a model screen shows it.
export interface ModelChoice {
  name: string;
  title: string;
  blurb: string;
  bytes: number;
  /**
   * ready: the group can run it; alone: this computer can on its own;
   * shorter: it fits, but only shorter conversations than the room's length;
   * short: it needs more memory than the group has.
   */
  status: "ready" | "alone" | "shorter" | "short";
  /**
   * How much more memory the group would need, in bytes: what the computers
   * that could not hold their share are short of. Said in memory rather than
   * computers, since how many computers that takes depends on theirs.
   */
  shortBytes: number;
  /** The longest conversation it fits, in tokens; zero if none. */
  maxContext: number;
  estTokS?: number;
  best: boolean;
  fastest: boolean;
  /** Who in the group would like it. */
  suggestedBy: string[];
}

/** The speed a reply has to reach to be pleasant to read as it arrives. */
export const COMFORTABLE_TOKENS_PER_SECOND = 5;

/** The conversation lengths a group can be planned for, in tokens. */
export const CONTEXT_LENGTHS = [
  4096, 8192, 16384, 32768, 65536, 131072, 262144,
];

/** A length as people read it: 8k, 128k. */
export function formatLength(tokens: number): string {
  return `${Math.round(tokens / 1024)}k`;
}

/** Roughly how many words a length holds, for people who don't count tokens. */
export function lengthInWords(tokens: number): string {
  const words = Math.round((tokens * 0.75) / 1000) * 1000;
  return `about ${words.toLocaleString()} words`;
}

export function modelChoices(
  options: Option[] | undefined,
  catalogue: CatalogueModel[] | undefined,
  members: Member[] | undefined,
): ModelChoice[] {
  const byName = new Map((catalogue ?? []).map((m) => [m.name, m]));
  const alone = (members?.length ?? 1) <= 1;
  const choices: ModelChoice[] = (options ?? []).map((o) => {
    const entry = byName.get(o.model);
    const maxContext = o.max_context ?? 0;
    // The runner plans the room for one length; a model short at it may
    // still fit a shorter one.
    const fits = o.verdict !== "short";
    const status: ModelChoice["status"] = fits
      ? o.verdict === "local" || alone
        ? "alone"
        : "ready"
      : maxContext > 0
        ? "shorter"
        : "short";
    return {
      name: o.model,
      title: entry?.title || o.model,
      blurb: entry?.blurb || "",
      bytes: o.bytes,
      status,
      shortBytes: status === "short" ? (o.short_bytes ?? 0) : 0,
      maxContext,
      estTokS: o.est_tok_s || undefined,
      best: false,
      fastest: false,
      suggestedBy: (members ?? [])
        .filter((m) => m.suggests === o.model)
        .map(memberName),
    };
  });

  const runnable = choices.filter(
    (c) => c.status === "ready" || c.status === "alone",
  );
  // Best: the largest the group runs at a pace that reads comfortably, or
  // the largest at all where no pace is known.
  const comfortable = runnable.filter(
    (c) =>
      c.estTokS === undefined || c.estTokS >= COMFORTABLE_TOKENS_PER_SECOND,
  );
  const best = [...(comfortable.length ? comfortable : runnable)].sort(
    (a, b) => b.bytes - a.bytes,
  )[0];
  if (best) best.best = true;

  const fastest = [...runnable]
    .filter((c) => c.estTokS !== undefined && c !== best)
    .sort((a, b) => (b.estTokS ?? 0) - (a.estTokS ?? 0))[0];
  if (fastest) fastest.fastest = true;

  return [
    ...runnable.sort((a, b) => b.bytes - a.bytes),
    ...choices
      .filter((c) => c.status === "shorter")
      .sort((a, b) => b.maxContext - a.maxContext || b.bytes - a.bytes),
    ...choices
      .filter((c) => c.status === "short")
      .sort((a, b) => a.shortBytes - b.shortBytes || a.bytes - b.bytes),
  ];
}

/** "Fits conversations up to 32k", for a model that fits a shorter length. */
export function shorterLabel(maxContext: number): string {
  return `Fits conversations up to ${formatLength(maxContext)}`;
}

/** "Needs about 12 GB more memory", for a model too big for the group. */
export function shortLabel(bytes: number): string {
  return bytes > 0
    ? `Needs about ${formatBytes(bytes)} more memory`
    : "Needs more memory than the group has";
}

export function computersLabel(n: number): string {
  return `${n} ${n === 1 ? "computer" : "computers"}`;
}

/** What the group power panel says. */
export function groupPower(choices: ModelChoice[]): {
  headline: string;
  hint: string;
} {
  const runnable = choices.filter(
    (c) => c.status === "ready" || c.status === "alone",
  ).length;
  // The cheapest way to more: a shorter conversation length, before more
  // computers.
  const shorter = choices.find((c) => c.status === "shorter");
  const next = choices.find((c) => c.status === "short");
  const headline =
    runnable === 0
      ? "Your group can't run a model yet."
      : `Your group can already run ${runnable} of ${choices.length} models.`;
  const hint = shorter
    ? `${shorter.title} fits too, with conversations up to ${formatLength(shorter.maxContext)}. You can choose the length with the model.`
    : next
      ? `${next.title} needs about ${formatBytes(next.shortBytes)} more memory. Another computer could bring it.`
      : choices.length > 0
        ? "Your group can run every model."
        : "Waiting to hear what this group can run.";
  return { headline, hint };
}

/** Who went offline, from what the host said of the ring. */
export function offlineMembers(snapshot: Snapshot | undefined): Member[] {
  const gone = new Set(snapshot?.health?.unreachable ?? []);
  return (snapshot?.members ?? []).filter(
    (m) => gone.has(m.peer_id) || !m.present,
  );
}

/**
 * The model to offer switching to while a group is paused: the largest the
 * machines still here can run that is no bigger than the one it was
 * running. That can be the same model, carried on without whoever left.
 */
export function switchCandidate(
  snapshot: Snapshot | undefined,
  catalogue: CatalogueModel[] | undefined,
): ModelChoice | undefined {
  const choices = modelChoices(
    snapshot?.room?.options,
    catalogue,
    snapshot?.members?.filter((m) => m.present),
  );
  const current = choices.find((c) => c.name === snapshot?.model);
  return choices
    .filter((c) => c.status === "ready" || c.status === "alone")
    .filter((c) => !current || c.bytes <= current.bytes)
    .sort((a, b) => b.bytes - a.bytes)[0];
}

/** How a list of names is said: "Sana", "Sana and Anders", "Sana, Anders and Mo". */
export function listNames(names: string[]): string {
  if (names.length <= 1) return names[0] ?? "";
  return `${names.slice(0, -1).join(", ")} and ${names[names.length - 1]}`;
}

/** "Sana's laptop" for a member whose device is a laptop, and so on. */
export function possessiveComputer(m: Member): string {
  const name = m.name || "Someone";
  return `${name}'s computer`;
}

// Chats in the sidebar are grouped by when they were last touched.
export type DateBucket = "Today" | "Yesterday" | "This week" | "Earlier";

export function dateBucket(d: Date, now: Date = new Date()): DateBucket {
  const startOfDay = new Date(now.getFullYear(), now.getMonth(), now.getDate());
  const day = 24 * 60 * 60 * 1000;
  const t = d.getTime();
  if (t >= startOfDay.getTime()) return "Today";
  if (t >= startOfDay.getTime() - day) return "Yesterday";
  if (t >= startOfDay.getTime() - 6 * day) return "This week";
  return "Earlier";
}

// Codes. A code is 8 characters of a to z and 2 to 7, shown as AB3K-7XQ2
// and typed one character to a box.
export const CODE_LENGTH = 8;
const CODE_CHAR = /^[a-z2-7]$/;

/** The boxes typed or pasted text fills, leaving out spaces and dashes. */
export function codeCells(text: string): string[] {
  const chars = [...text.toLowerCase()].filter((c) => c !== " " && c !== "-");
  return Array.from({ length: CODE_LENGTH }, (_, i) => chars[i] ?? "");
}

/** The first box holding a character a code cannot have, or -1. */
export function invalidCell(cells: string[]): number {
  return cells.findIndex((c) => c !== "" && !CODE_CHAR.test(c));
}

export const codeComplete = (cells: string[]) =>
  cells.every((c) => c !== "") && invalidCell(cells) === -1;

/** A code as people read it: AB3K-7XQ2. */
export function formatCode(code: string | undefined): string {
  const c = (code ?? "").toUpperCase();
  return c.length === CODE_LENGTH ? `${c.slice(0, 4)}-${c.slice(4)}` : c;
}

export const inviteLink = (code: string) => `kafila://join/${code}`;

/** What went wrong with a group, said to the person it happened to. */
export function failureText(code: string | undefined, host?: string): string {
  const them = host || "The host";
  switch (code) {
    case "rendezvous_unreachable":
      return "Kafila couldn't reach the meeting point. Check your internet connection, or the address in Settings.";
    case "no_such_code":
      return "No group has that code. Check it with the person who sent it.";
    case "refused_started":
      return "This group has already started, so it can't take anyone new. Ask for a fresh code.";
    case "host_gone":
      return `${them} left, so the group has ended.`;
    case "mlx_unavailable":
      return "This computer can't run its part of a model.";
    case "nothing_fits":
      return "No model fits on the computers in this group yet.";
    case "fetch_failed":
      return "A computer couldn't download its part of the model.";
    case "load_failed":
      return "A computer couldn't load its part of the model.";
    case "ring_failed":
      return "The computers couldn't link up with each other.";
    case "member_lost":
      return "A computer left, and the group couldn't carry on without it.";
    default:
      return "Something went wrong, and the group had to stop.";
  }
}

/** A size people read: 12 GB, 800 MB. */
export function formatBytes(n: number): string {
  if (n >= 2 ** 30) {
    const gb = n / 2 ** 30;
    return `${gb >= 10 ? Math.round(gb) : gb.toFixed(1).replace(/\.0$/, "")} GB`;
  }
  return `${Math.max(1, Math.round(n / 2 ** 20))} MB`;
}

/** How a member's avatar is drawn. */
export function memberTone(m: Member): "self" | "other" | "joining" | "away" {
  if (m.self) return "self";
  if (!m.present) return "away";
  return m.ready ? "other" : "joining";
}

/** The members of a group that has ended, as the app kept them. */
export function keptMembers(info: SessionInfo): Member[] {
  if (info.snapshot?.members?.length) return info.snapshot.members;
  return (info.session.members ?? []).map(
    (m) =>
      ({
        peer_id: m.peer_id,
        name: m.name,
        device: m.device,
        backend: m.backend,
        working_set_bytes: m.working_set_bytes,
        head: m.head,
        self: m.self,
        present: false,
        ready: false,
      }) as Member,
  );
}

/** The catalogue's name for a model, or the model's own. */
export function modelTitle(
  name: string | undefined,
  catalogue: CatalogueModel[] | undefined,
): string {
  if (!name) return "";
  return catalogue?.find((m) => m.name === name)?.title || name;
}

/** How far a member has got with its part, for the Getting ready screen. */
export function setupProgress(
  m: Member,
  snapshot?: Snapshot,
): {
  /** How much of its bar to fill, 0 to 100: the percentage it shows. */
  fill: number;
  /** Whether the bar is full but still working, as while setting up. */
  working: boolean;
  status: string;
} {
  // This computer's own download is in the snapshot as it happens; what
  // the host passes round is as of the last roll-call.
  const s =
    m.self && m.setup?.stage === "fetching" && snapshot?.fetch
      ? { ...m.setup, bytes: snapshot.fetch.bytes, want: snapshot.fetch.want }
      : m.setup;
  if (!s)
    return {
      fill: 0,
      working: false,
      status: m.present ? "Waiting to start" : "Offline",
    };
  switch (s.stage) {
    case "fetching": {
      const pct = s.want ? Math.floor(((s.bytes ?? 0) / s.want) * 100) : 0;
      // The bar shows the percentage it says, so 100% is a full bar.
      return {
        fill: pct,
        working: false,
        status: `Downloading its part · ${pct}%`,
      };
    }
    case "loading":
      // Downloaded; setting up has no percentage, so the full bar works.
      return { fill: 100, working: true, status: "Setting up" };
    case "loaded":
      // Holds its part; the group starts once every computer does.
      return {
        fill: 100,
        working: false,
        status: "Ready, waiting for the others",
      };
    default:
      return { fill: 100, working: false, status: "Ready" };
  }
}

/**
 * About how long until every computer has its part, from how fast this one
 * is downloading: "About 3 minutes left." Nothing before there is a rate to
 * go on, or once the downloads are done.
 */
export function timeLeft(snapshot: Snapshot | undefined): string | undefined {
  const fetch = snapshot?.fetch;
  const rate = fetch?.bytes_per_sec ?? 0;
  // The first moments of a download are no guide to the rest.
  if (!fetch || fetch.want <= 0 || fetch.bytes < fetch.want * 0.03) {
    return undefined;
  }
  const remaining = Math.max(
    0,
    ...(snapshot?.members ?? []).map((m) =>
      m.setup?.stage === "fetching" && m.setup.want
        ? m.setup.want - (m.setup.bytes ?? 0)
        : 0,
    ),
  );
  if (rate <= 0 || remaining <= 0) return undefined;
  const minutes = Math.max(1, Math.ceil(remaining / rate / 60));
  if (minutes > 90) {
    const hours = Math.round(minutes / 60);
    return `About ${hours} hours left.`;
  }
  return `About ${minutes} ${minutes === 1 ? "minute" : "minutes"} left.`;
}

/**
 * Whether chats and Settings are open to this computer yet: once it has
 * started or joined a group, or from the start on a computer that can't take
 * part in groups, for which chatting alone is all there is.
 */
export function appUnlocked(
  groups: SessionInfo[] | undefined,
  machine: { can_hold: boolean } | undefined,
): boolean {
  if ((groups?.length ?? 0) > 0) return true;
  return !!machine && !machine.can_hold;
}
