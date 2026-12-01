import { describe, expect, it } from "vitest";
import { Message } from "@/gotypes";
import { chatAsMarkdown } from "./chatExport";

describe("chatAsMarkdown", () => {
  it("keeps who said what and leaves out the thinking", () => {
    const md = chatAsMarkdown(
      "Arithmetic",
      [
        new Message({ role: "user", content: "What is 6 times 7?" }),
        new Message({ role: "assistant", content: "42", thinking: "6*7" }),
        new Message({ role: "assistant", content: "  " }),
      ],
      "Qwen3 0.6B",
    );
    expect(md).toBe(
      "# Arithmetic\n\n---\n\n**You:**\n\nWhat is 6 times 7?\n\n---\n\n**Qwen3 0.6B:**\n\n42\n",
    );
    expect(md).not.toContain("6*7");
  });
});
