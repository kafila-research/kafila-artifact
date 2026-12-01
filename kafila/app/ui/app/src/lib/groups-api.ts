// The app server's calls for groups, this computer and the model catalogue.

import {
  CatalogueModel,
  CatalogueResponse,
  Event as GroupEvent,
  MachineResponse,
  Problem,
  SessionInfo,
  SessionsResponse,
  Snapshot,
} from "@/gotypes";
import { API_BASE } from "./config";

/** A refusal from the app server, with what it said. */
export class ProblemError extends Error {
  readonly status: number;
  readonly problem: Problem;

  constructor(status: number, problem: Problem) {
    super(problem.error || `request failed (${status})`);
    this.name = "ProblemError";
    this.status = status;
    this.problem = problem;
  }

  get code() {
    return this.problem.code;
  }
}

async function call<T>(
  path: string,
  init: RequestInit | undefined,
  make: (data: unknown) => T,
): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers:
      init?.body !== undefined
        ? { "Content-Type": "application/json", ...init?.headers }
        : init?.headers,
  });
  if (!response.ok) {
    let problem: Problem;
    try {
      problem = new Problem(await response.json());
    } catch {
      problem = new Problem({ error: response.statusText });
    }
    throw new ProblemError(response.status, problem);
  }
  // A command the server accepts (202) or a delete (204) has no body to
  // read; parsing one anyway is what WebKit reports as "The string did not
  // match the expected pattern".
  const body = await response.text();
  return make(body.trim() === "" ? undefined : JSON.parse(body));
}

const post = (body?: unknown): RequestInit => ({
  method: "POST",
  body: body === undefined ? undefined : JSON.stringify(body),
});

export const getMachine = () =>
  call("/api/v1/machine", undefined, (d) => new MachineResponse(d));

export const refreshMachine = () =>
  call("/api/v1/machine/refresh", post(), (d) => new MachineResponse(d));

export const getGroups = () =>
  call(
    "/api/v1/sessions",
    undefined,
    (d) => new SessionsResponse(d).sessions ?? [],
  );

export const getGroup = (id: string) =>
  call(`/api/v1/sessions/${id}`, undefined, (d) => new SessionInfo(d));

export const startGroup = (name: string) =>
  call(
    "/api/v1/sessions",
    post({ role: "host", name }),
    (d) => new SessionInfo(d),
  );

export const joinGroup = (code: string) =>
  call(
    "/api/v1/sessions",
    post({ role: "member", code }),
    (d) => new SessionInfo(d),
  );

export type GroupOp =
  | "load"
  | "wait"
  | "switch"
  | "suggest"
  | "consider"
  | "length"
  | "end";

export const groupAction = (
  id: string,
  op: GroupOp,
  model?: string,
  context?: number,
) =>
  call(
    `/api/v1/sessions/${id}/actions`,
    post({ op, model, context }),
    () => undefined,
  );

export const deleteGroup = (id: string) =>
  call(`/api/v1/sessions/${id}`, { method: "DELETE" }, () => undefined);

export const checkRendezvous = (address: string) =>
  call(
    "/api/v1/rendezvous/check",
    post({ address }),
    (d) => d as { ok: boolean; error?: string },
  );

export const getCatalogue = () =>
  call(
    "/api/v1/models",
    undefined,
    (d) => new CatalogueResponse(d).models ?? [],
  );

export const pullModel = (name: string) =>
  call(
    `/api/v1/models/${encodeURIComponent(name)}/pull`,
    post(),
    () => undefined,
  );

export const cancelPull = (name: string) =>
  call(
    `/api/v1/models/${encodeURIComponent(name)}/pull`,
    { method: "DELETE" },
    () => undefined,
  );

export const deleteModel = (name: string) =>
  call(
    `/api/v1/models/${encodeURIComponent(name)}`,
    { method: "DELETE" },
    () => undefined,
  );

export interface GroupStream {
  onSnapshot: (s: Snapshot) => void;
  onEvent: (e: GroupEvent) => void;
  onEnded: () => void;
}

/**
 * Follows a live group as it changes. The browser reconnects a dropped
 * stream by itself; the returned function stops following.
 */
export function followGroup(id: string, on: GroupStream): () => void {
  const source = new EventSource(`${API_BASE}/api/v1/sessions/${id}/events`);
  source.addEventListener("snapshot", (e) =>
    on.onSnapshot(new Snapshot(JSON.parse((e as MessageEvent).data))),
  );
  source.addEventListener("event", (e) =>
    on.onEvent(new GroupEvent(JSON.parse((e as MessageEvent).data))),
  );
  source.addEventListener("ended", () => {
    source.close();
    on.onEnded();
  });
  return () => source.close();
}

export type { CatalogueModel };
