import { afterEach, describe, expect, it, vi } from "vitest";
import { groupAction, ProblemError } from "./groups-api";

describe("group actions", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("take an accepted reply with no body as done", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => new Response(null, { status: 202 })),
    );
    await expect(
      groupAction("s", "length", undefined, 8192),
    ).resolves.toBeUndefined();
  });

  it("say what the server refused", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(
        async () =>
          new Response(
            JSON.stringify({
              error: "The group cannot do that right now.",
              code: "not_offered",
            }),
            { status: 409 },
          ),
      ),
    );
    const err = await groupAction("s", "load", "qwen3-8b").catch((e) => e);
    expect(err).toBeInstanceOf(ProblemError);
    expect((err as ProblemError).code).toBe("not_offered");
  });
});
