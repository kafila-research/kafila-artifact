import { describe, expect, it } from "vitest";
import { Settings as SettingsType } from "@/gotypes";
import { defaultSettings } from "./settingsDefaults";

describe("defaultSettings", () => {
  it("restores the models directory and keeps chat choices", () => {
    const current = new SettingsType({
      Models: "/custom/models",
      ContextLength: 65_536,
      ThinkEnabled: true,
      ThinkLevel: "high",
      SelectedModel: "qwen3-8b",
      SidebarOpen: true,
    });

    expect(defaultSettings(current)).toMatchObject({
      Models: "",
      ContextLength: 65_536,
      ThinkEnabled: true,
      ThinkLevel: "high",
      SelectedModel: "qwen3-8b",
      SidebarOpen: true,
    });
  });
});
