import { describe, expect, it } from "vitest";
import {
  CatalogueModel,
  Member,
  Option,
  SessionInfo,
  Snapshot,
} from "@/gotypes";
import {
  appUnlocked,
  codeCells,
  codeComplete,
  dateBucket,
  formatCode,
  formatLength,
  lengthInWords,
  shortLabel,
  shorterLabel,
  groupPower,
  invalidCell,
  modelChoices,
  phaseOf,
  setupProgress,
  switchCandidate,
  timeLeft,
} from "./groups";

const GiB = 2 ** 30;

const member = (m: Partial<Member>) =>
  new Member({
    peer_id: "p",
    name: "Sana",
    present: true,
    ready: true,
    working_set_bytes: 16 * GiB,
    ...m,
  });

const option = (o: Partial<Option>) =>
  new Option({ model: "m", verdict: "split", bytes: GiB, ...o });

const info = (state: string, live = true, snapshot?: Partial<Snapshot>) =>
  new SessionInfo({
    session: { id: "s", role: "host", state },
    live,
    snapshot: snapshot
      ? {
          state,
          actions: [],
          all_direct: false,
          seq: 1,
          role: "host",
          ...snapshot,
        }
      : undefined,
  });

describe("phaseOf", () => {
  it("says where a group is, from the runner's state", () => {
    expect(phaseOf(info("probing", true, {}))).toBe("starting");
    expect(phaseOf(info("open", true, {}))).toBe("lobby");
    expect(phaseOf(info("fetching", true, {}))).toBe("getting-ready");
    expect(phaseOf(info("serving", true, {}))).toBe("running");
    expect(phaseOf(info("degraded", true, {}))).toBe("paused");
    expect(phaseOf(info("interrupted", false))).toBe("ended");
  });
});

describe("modelChoices", () => {
  const catalogue = [
    new CatalogueModel({ name: "small", title: "Small" }),
    new CatalogueModel({ name: "big", title: "Big" }),
  ];

  it("picks the largest that runs at a readable pace, and the fastest", () => {
    const choices = modelChoices(
      [
        option({ model: "small", bytes: 1 * GiB, est_tok_s: 40 }),
        option({ model: "mid", bytes: 8 * GiB, est_tok_s: 12 }),
        option({ model: "big", bytes: 30 * GiB, est_tok_s: 2 }),
      ],
      catalogue,
      [member({})],
    );
    expect(choices.find((c) => c.best)?.name).toBe("mid");
    expect(choices.find((c) => c.fastest)?.name).toBe("small");
    expect(choices[0].name).toBe("big");
    expect(choices.find((c) => c.name === "small")?.title).toBe("Small");
  });

  it("says how much memory a model is short of, not how many computers", () => {
    const [short] = modelChoices(
      [
        option({
          model: "big",
          verdict: "short",
          bytes: 80 * GiB,
          short_bytes: 20 * GiB,
        }),
      ],
      catalogue,
      [
        member({ working_set_bytes: 12 * GiB }),
        member({ working_set_bytes: 16 * GiB }),
      ],
    );
    expect(short.status).toBe("short");
    // How many computers 20 GiB takes depends on theirs, so it is said in
    // memory.
    expect(short.shortBytes).toBe(20 * GiB);
    expect(shortLabel(short.shortBytes)).toBe("Needs about 20 GB more memory");
  });

  it("says what the group can run", () => {
    const power = groupPower(
      modelChoices(
        [
          option({ model: "small" }),
          option({ model: "big", verdict: "short", short_bytes: GiB }),
        ],
        catalogue,
        [member({})],
      ),
    );
    expect(power.headline).toBe("Your group can already run 1 of 2 models.");
    expect(power.hint).toBe(
      "Big needs about 1 GB more memory. Another computer could bring it.",
    );
  });
});

describe("switchCandidate", () => {
  it("offers nothing bigger than what was running", () => {
    const snapshot = new Snapshot({
      model: "mid",
      members: [member({})],
      room: {
        pooled_bytes: 0,
        options: [
          option({ model: "small", bytes: GiB }),
          option({ model: "mid", bytes: 8 * GiB }),
          option({ model: "big", bytes: 12 * GiB }),
        ],
      },
    });
    expect(switchCandidate(snapshot, [])?.name).toBe("mid");
  });
});

describe("codes", () => {
  it("fills the boxes from typing or pasting, dash or not", () => {
    expect(codeCells("AB3K-7XQ2")).toEqual([
      "a",
      "b",
      "3",
      "k",
      "7",
      "x",
      "q",
      "2",
    ]);
    expect(codeCells("ab")).toEqual(["a", "b", "", "", "", "", "", ""]);
    expect(codeComplete(codeCells("ab3k 7xq2"))).toBe(true);
  });

  it("finds the box with a character a code can't have", () => {
    expect(invalidCell(codeCells("ab1k7xq2"))).toBe(2);
    expect(invalidCell(codeCells("ab3k7xq2"))).toBe(-1);
  });

  it("shows a code four and four", () => {
    expect(formatCode("ab3k7xq2")).toBe("AB3K-7XQ2");
  });
});

describe("dateBucket", () => {
  const now = new Date(2026, 8, 30, 14);
  it("groups chats by when they were last touched", () => {
    expect(dateBucket(new Date(2026, 8, 30, 9), now)).toBe("Today");
    expect(dateBucket(new Date(2026, 8, 29, 23), now)).toBe("Yesterday");
    expect(dateBucket(new Date(2026, 8, 26), now)).toBe("This week");
    expect(dateBucket(new Date(2026, 7, 1), now)).toBe("Earlier");
  });
});

describe("getting ready", () => {
  it("reads each computer's setup, and this one's as it happens", () => {
    const self = member({
      self: true,
      setup: { stage: "fetching", bytes: 10, want: 100 },
    });
    const snapshot = new Snapshot({
      fetch: { bytes: 50, want: 100, bytes_per_sec: 1 },
    });
    expect(setupProgress(self, snapshot).status).toBe(
      "Downloading its part · 50%",
    );
    expect(setupProgress(member({ setup: { stage: "loading" } })).status).toBe(
      "Setting up",
    );
    expect(setupProgress(member({ setup: { stage: "ready" } })).fill).toBe(100);
    // Loaded and waiting for the rest of the group is ready, not working.
    expect(setupProgress(member({ setup: { stage: "loaded" } }))).toMatchObject(
      { fill: 100, working: false, status: "Ready, waiting for the others" },
    );
    // A bar says what its text says: all downloaded is a full bar.
    const done = member({
      setup: { stage: "fetching", bytes: 100, want: 100 },
    });
    expect(setupProgress(done).fill).toBe(100);
    expect(
      setupProgress(member({ setup: { stage: "loading" } })),
    ).toMatchObject({
      fill: 100,
      working: true,
    });
  });

  it("waits for a real rate before saying how long", () => {
    const early = new Snapshot({
      fetch: { bytes: 1, want: 1000, bytes_per_sec: 1 },
      members: [member({ setup: { stage: "fetching", bytes: 1, want: 1000 } })],
    });
    expect(timeLeft(early)).toBeUndefined();
    const later = new Snapshot({
      fetch: {
        bytes: 500 * 2 ** 20,
        want: 1000 * 2 ** 20,
        bytes_per_sec: 2 ** 20,
      },
      members: [
        member({
          setup: {
            stage: "fetching",
            bytes: 500 * 2 ** 20,
            want: 1000 * 2 ** 20,
          },
        }),
      ],
    });
    expect(timeLeft(later)).toBe("About 9 minutes left.");
  });
});

describe("appUnlocked", () => {
  const group = [info("ended", false)];
  it("keeps chats and Settings for after the first group", () => {
    expect(appUnlocked([], { can_hold: true })).toBe(false);
    expect(appUnlocked(undefined, undefined)).toBe(false);
    expect(appUnlocked(group, { can_hold: true })).toBe(true);
  });

  it("opens them from the start on a computer that can't join a group", () => {
    expect(appUnlocked([], { can_hold: false })).toBe(true);
  });
});

describe("conversation length", () => {
  it("shows a model too big for the room's length as fitting a shorter one", () => {
    const choices = modelChoices(
      [
        option({ model: "small", bytes: 1 * GiB, max_context: 131072 }),
        option({
          model: "mid",
          verdict: "short",
          bytes: 8 * GiB,
          short_bytes: GiB,
          max_context: 16384,
        }),
        option({
          model: "big",
          verdict: "short",
          bytes: 80 * GiB,
          short_bytes: 30 * GiB,
        }),
      ],
      [],
      [member({}), member({ peer_id: "q" })],
    );
    const status = Object.fromEntries(choices.map((c) => [c.name, c.status]));
    expect(status).toEqual({ small: "ready", mid: "shorter", big: "short" });
    expect(choices.find((c) => c.name === "mid")?.maxContext).toBe(16384);
    expect(shorterLabel(16384)).toBe("Fits conversations up to 16k");
  });

  it("says a length in words people use", () => {
    expect(formatLength(8192)).toBe("8k");
    expect(lengthInWords(8192)).toBe("about 6,000 words");
  });
});

describe("suggestions", () => {
  it("names who would like each model", () => {
    const [choice] = modelChoices(
      [option({ model: "mid", max_context: 8192 })],
      [],
      [
        member({ name: "Sana", suggests: "mid" }),
        member({ self: true, suggests: "mid" }),
        member({ name: "Mo" }),
      ],
    );
    expect(choice.suggestedBy).toEqual(["Sana", "You"]);
  });
});
