import { act, create, type ReactTestInstance } from "react-test-renderer";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { Settings as SettingsType } from "@/gotypes";
import { Badge } from "./ui/badge";
import Settings from "./Settings";

const mocks = vi.hoisted(() => ({
  updateSettings: vi.fn(),
  queryClient: {
    invalidateQueries: vi.fn(),
  },
  settings: null as SettingsType | null,
}));

vi.mock("@tanstack/react-query", () => ({
  useQueryClient: () => mocks.queryClient,
  useQuery: ({ queryKey }: { queryKey: string[] }) => {
    if (queryKey[0] === "settings") {
      return {
        data: { settings: mocks.settings },
        isLoading: false,
        error: null,
      };
    }
    return { data: { defaultContextLength: 65_536 } };
  },
  useMutation: ({
    mutationFn,
    onMutate,
    onSuccess,
    onError,
    onSettled,
  }: {
    mutationFn: (value: unknown) => Promise<unknown>;
    onMutate?: (value: unknown) => Promise<unknown>;
    onSuccess?: (result: unknown, value: unknown, context: unknown) => void;
    onError?: (error: unknown, value: unknown, context: unknown) => void;
    onSettled?: (
      result: unknown,
      error: unknown,
      value: unknown,
      context: unknown,
    ) => void;
  }) => {
    const run = async (
      value: unknown,
      callbacks?: { onSuccess?: () => void },
    ) => {
      const context = await onMutate?.(value);
      try {
        const result = await mutationFn(value);
        onSuccess?.(result, value, context);
        callbacks?.onSuccess?.();
        onSettled?.(result, null, value, context);
        return result;
      } catch (error) {
        onError?.(error, value, context);
        onSettled?.(undefined, error, value, context);
        throw error;
      }
    };

    return {
      mutate: (value: unknown, callbacks?: { onSuccess?: () => void }) => {
        void run(value, callbacks);
      },
      mutateAsync: (value: unknown) => run(value),
    };
  },
}));

vi.mock("@/api", () => ({
  getSettings: vi.fn(),
  getInferenceCompute: vi.fn(),
  updateSettings: mocks.updateSettings,
}));

function textContent(node: ReactTestInstance): string {
  return node.children
    .map((child) => (typeof child === "string" ? child : textContent(child)))
    .join("");
}

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((resolvePromise) => {
    resolve = resolvePromise;
  });
  return { promise, resolve };
}

describe("Settings reset interactions", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mocks.settings = new SettingsType({
      Models: "/custom/models",
      ContextLength: 65_536,
    });

    vi.stubGlobal("window", {
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
      setTimeout: globalThis.setTimeout.bind(globalThis),
      clearTimeout: globalThis.clearTimeout.bind(globalThis),
    });
    vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  });

  it("locks every control while resetting and shows Saved after", async () => {
    const pendingUpdate = deferred<{ settings: SettingsType }>();
    mocks.updateSettings.mockImplementation(() => pendingUpdate.promise);

    let renderer;
    try {
      await act(async () => {
        renderer = create(<Settings />);
        await Promise.resolve();
      });

      const resetButton = renderer!.root
        .findAllByType("button")
        .find((button) => textContent(button).includes("Reset to defaults"));
      if (!resetButton) throw new Error("Reset button not found");

      await act(async () => {
        resetButton.props.onClick();
        await Promise.resolve();
      });

      const settingsFieldset = renderer!.root.findByType("fieldset");
      expect(settingsFieldset.props.disabled).toBe(true);
      expect(settingsFieldset.props["aria-busy"]).toBe(true);
      expect(textContent(resetButton)).toContain("Resetting…");
      expect(renderer!.root.findAllByType(Badge)).toHaveLength(0);
      expect(mocks.updateSettings.mock.calls[0][0]).toMatchObject({
        Models: "",
        ContextLength: 65_536,
      });

      await act(async () => {
        pendingUpdate.resolve({ settings: mocks.settings! });
        await pendingUpdate.promise;
        await Promise.resolve();
        await Promise.resolve();
      });

      expect(renderer!.root.findByType("fieldset").props.disabled).toBe(false);
      expect(renderer!.root.findAllByType(Badge)).toHaveLength(1);
    } finally {
      await act(async () => {
        renderer?.unmount();
        await Promise.resolve();
      });
      vi.unstubAllGlobals();
    }
  });

  it("says so when the reset fails", async () => {
    mocks.updateSettings.mockRejectedValue(new Error("server down"));

    let renderer;
    try {
      await act(async () => {
        renderer = create(<Settings />);
        await Promise.resolve();
      });

      const resetButton = renderer!.root
        .findAllByType("button")
        .find((button) => textContent(button).includes("Reset to defaults"));
      if (!resetButton) throw new Error("Reset button not found");

      await act(async () => {
        resetButton.props.onClick();
        await vi.waitFor(() => expect(mocks.updateSettings).toHaveBeenCalled());
        await Promise.resolve();
      });

      expect(renderer!.root.findAllByProps({ role: "alert" })).toHaveLength(1);
      expect(renderer!.root.findAllByType(Badge)).toHaveLength(0);
    } finally {
      await act(async () => {
        renderer?.unmount();
        await Promise.resolve();
      });
      vi.unstubAllGlobals();
    }
  });
});
