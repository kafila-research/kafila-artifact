export function isWindowsPlatform(): boolean {
  if (typeof window !== "undefined" && window.KAFILA_PLATFORM) {
    return window.KAFILA_PLATFORM === "windows";
  }

  return (
    typeof navigator !== "undefined" &&
    navigator.platform.toLowerCase().includes("win")
  );
}

// Whether the window's own buttons sit over the page's top left, as they do
// in the Mac app. In a browser, and on Windows and Linux, nothing does.
export function hasInsetWindowButtons(): boolean {
  return typeof window !== "undefined" && window.KAFILA_PLATFORM === "darwin";
}
