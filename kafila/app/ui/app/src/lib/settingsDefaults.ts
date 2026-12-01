import { Settings } from "@/gotypes";

// defaultSettings is what "Reset to defaults" restores: models go back to the
// app's own directory, and choices made while chatting (the model, think,
// the sidebar) and the context length are kept.
export function defaultSettings(current: Settings): Settings {
  return new Settings({ ...current, Models: "" });
}
