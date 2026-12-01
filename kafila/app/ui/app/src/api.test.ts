import { afterEach, describe, expect, it, vi } from "vitest";
const { listModels } = vi.hoisted(() => ({ listModels: vi.fn() }));
vi.mock("./lib/ollama-client", () => ({
  ollamaClient: { list: listModels },
}));

import { Model } from "@/gotypes";
import { getModels, sendMessage } from "./api";

function streamOf(lines: object[]): Response {
  return new Response(lines.map((l) => JSON.stringify(l)).join("\n") + "\n", {
    status: 200,
  });
}

describe("sendMessage", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  async function sentBody(think?: boolean | string) {
    const fetch = vi.fn().mockResolvedValue(streamOf([{ eventName: "done" }]));
    vi.stubGlobal("fetch", fetch);
    const events = [];
    for await (const event of sendMessage(
      "new",
      "hello",
      new Model({ model: "qwen3-8b" }),
      undefined,
      undefined,
      undefined,
      think,
    )) {
      events.push(event);
    }
    expect(events.map((e) => e.eventName)).toEqual(["done"]);
    return JSON.parse(fetch.mock.calls[0][1].body);
  }

  it("sends only the prompt, the model and what was chosen", async () => {
    const body = await sentBody();
    expect(body).toEqual({ model: "qwen3-8b", prompt: "hello" });
  });

  it("sends an explicit think choice, on or off", async () => {
    expect((await sentBody(true)).think).toBe(true);
    expect((await sentBody(false)).think).toBe(false);
    expect((await sentBody("high")).think).toBe("high");
  });

  it("leaves an empty think level to the model", async () => {
    expect((await sentBody("")).think).toBeUndefined();
  });
});

describe("getModels", () => {
  afterEach(() => {
    listModels.mockReset();
  });

  it("lists local models, drops embedding-only ones and filters by prefix", async () => {
    listModels.mockResolvedValue({
      models: [
        {
          name: "qwen3-8b:latest",
          digest: "a",
          details: { families: ["qwen3"] },
        },
        { name: "qwen3-4b", digest: "b", details: { families: ["qwen3"] } },
        {
          name: "nomic-embed",
          digest: "c",
          details: { families: ["nomic-bert"] },
        },
      ],
    });

    expect((await getModels()).map((m) => m.model)).toEqual([
      "qwen3-8b",
      "qwen3-4b",
    ]);
    expect((await getModels("QWEN3-8")).map((m) => m.model)).toEqual([
      "qwen3-8b",
    ]);
  });
});

describe("isGroupModelName", () => {
  it("hides the parts and aliases groups leave on this computer", async () => {
    const { isGroupModelName } = await import("./api");
    expect(isGroupModelName("qwen3-0.6b:0-10-head")).toBe(true);
    expect(isGroupModelName("qwen3-0.6b:10-28-tail")).toBe(true);
    expect(isGroupModelName("qwen3-8b:4-20")).toBe(true);
    expect(isGroupModelName("kafila/qwen3-0.6b:s-1234abcd")).toBe(true);
    expect(isGroupModelName("qwen3-0.6b")).toBe(false);
    expect(isGroupModelName("qwen3-0.6b:latest")).toBe(false);
  });
});
