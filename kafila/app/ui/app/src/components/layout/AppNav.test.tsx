import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { AppNavView } from "./AppNav";

describe("AppNav", () => {
  it("offers Chats and Settings once the app is unlocked", () => {
    const html = renderToStaticMarkup(<AppNavView unlocked />);
    expect(html).toContain("Chats");
    expect(html).toContain("Settings");
  });

  it("does not offer the screen a person is on", () => {
    const html = renderToStaticMarkup(<AppNavView unlocked here="chats" />);
    expect(html).not.toContain("Chats");
    expect(html).toContain("Settings");
  });

  it("offers nothing before the first group", () => {
    expect(renderToStaticMarkup(<AppNavView unlocked={false} />)).toBe("");
  });
});
