import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import { Frame, SidebarLayout } from "./layout";

describe("Frame", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("leaves room for a Mac's window buttons", () => {
    vi.stubGlobal("window", { KAFILA_PLATFORM: "darwin" });
    expect(renderToStaticMarkup(<Frame />)).toContain("pl-[78px]");
  });

  it("starts at the edge where nothing sits over it", () => {
    vi.stubGlobal("window", { KAFILA_PLATFORM: "windows" });
    expect(renderToStaticMarkup(<Frame />)).not.toContain("pl-[78px]");
    vi.stubGlobal("window", {});
    expect(renderToStaticMarkup(<Frame />)).not.toContain("pl-[78px]");
  });

  it("keeps its controls out of the title bar, in a row beneath it", () => {
    const html = renderToStaticMarkup(
      <Frame left={<button>Back</button>} right={<button>Settings</button>} />,
    );
    const titleBar = html.slice(0, html.indexOf("</div>"));
    expect(titleBar).not.toContain("Back");
    expect(html).toMatch(/<nav[^>]*>.*Back.*Settings.*<\/nav>/);
  });

  it("has no row beneath the title bar when a screen has no controls", () => {
    expect(renderToStaticMarkup(<Frame />)).not.toContain("<nav");
  });

  it("names the window in the middle", () => {
    expect(renderToStaticMarkup(<Frame title="Settings" />)).toContain(
      "Settings",
    );
  });
});

describe("SidebarLayout", () => {
  it("shows the sidebar and the header", () => {
    const html = renderToStaticMarkup(
      <SidebarLayout header={<span>Qwen3 8B</span>} sidebar={<nav>chats</nav>}>
        <div />
      </SidebarLayout>,
    );
    expect(html).toContain("chats");
    expect(html).toContain("Qwen3 8B");
    expect(html).toContain("w-[250px]");
  });
});
