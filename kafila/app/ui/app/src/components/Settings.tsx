import clsx from "clsx";
import { useEffect, useState, useCallback, useRef } from "react";
import { Badge } from "@/components/ui/badge";
import { Loading } from "@/components/brand/CaravanLoader";
import { isWindowsPlatform } from "@/lib/platform";
import { Settings as SettingsType, type SessionInfo } from "@/gotypes";
import { settingsMutationScope } from "@/lib/settingsMutationScope";
import { defaultSettings } from "@/lib/settingsDefaults";
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { getSettings, updateSettings, getInferenceCompute } from "@/api";
import { Button } from "@/components/kit/Button";
import { ConfirmButton } from "@/components/kit/ConfirmButton";
import { StopSlider } from "@/components/kit/StopSlider";
import { Toggle } from "@/components/kit/Toggle";
import {
  useCatalogue,
  useDeleteGroup,
  useGroups,
  useModelActions,
} from "@/hooks/useGroups";
import { checkRendezvous } from "@/lib/groups-api";
import { formatBytes, formatCode, phaseOf } from "@/lib/groups";

const savedConfirmationDuration = 3000;

export type SettingsTab = "sharing" | "groups" | "models" | "computer";

const tabs: { id: SettingsTab; label: string }[] = [
  { id: "sharing", label: "Sharing" },
  { id: "groups", label: "Groups" },
  { id: "models", label: "Models" },
  { id: "computer", label: "This computer" },
];

const shareStops = [
  { value: "light", label: "Light" },
  { value: "balanced", label: "Balanced" },
  { value: "all", label: "Everything I can" },
];

const contextStops = [4096, 8192, 16384, 32768, 65536, 131072, 262144].map(
  (n) => ({ value: String(n), label: `${n / 1024}k` }),
);

export default function Settings({
  initialTab = "sharing",
  onOpenGroup,
}: {
  initialTab?: SettingsTab;
  onOpenGroup?: (id: string) => void;
}) {
  const queryClient = useQueryClient();
  const [tab, setTab] = useState<SettingsTab>(initialTab);
  const [showSaved, setShowSaved] = useState(false);
  const [resettingToDefaults, setResettingToDefaults] = useState(false);
  const [resetError, setResetError] = useState<string | null>(null);
  const savedConfirmationTimeoutRef = useRef<number | null>(null);

  const showSavedConfirmation = useCallback(() => {
    if (savedConfirmationTimeoutRef.current !== null) {
      window.clearTimeout(savedConfirmationTimeoutRef.current);
    }
    setShowSaved(true);
    savedConfirmationTimeoutRef.current = window.setTimeout(() => {
      setShowSaved(false);
      savedConfirmationTimeoutRef.current = null;
    }, savedConfirmationDuration);
  }, []);

  useEffect(
    () => () => {
      if (savedConfirmationTimeoutRef.current !== null) {
        window.clearTimeout(savedConfirmationTimeoutRef.current);
      }
    },
    [],
  );

  const {
    data: settingsData,
    isLoading: loading,
    error,
  } = useQuery({
    queryKey: ["settings"],
    queryFn: getSettings,
  });
  const settings = settingsData?.settings || null;

  const { data: inferenceComputeResponse } = useQuery({
    queryKey: ["inferenceCompute"],
    queryFn: getInferenceCompute,
  });
  const defaultContextLength = inferenceComputeResponse?.defaultContextLength;

  const updateSettingsMutation = useMutation({
    scope: settingsMutationScope,
    mutationFn: updateSettings,
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["settings"] });
    },
  });

  const handleChange = useCallback(
    (field: keyof SettingsType, value: boolean | string | number) => {
      if (!settings) return;
      updateSettingsMutation.mutate(
        new SettingsType({ ...settings, [field]: value }),
        { onSuccess: showSavedConfirmation },
      );
    },
    [settings, showSavedConfirmation, updateSettingsMutation],
  );

  const handleResetToDefaults = async () => {
    if (!settings || resettingToDefaults) return;

    setResettingToDefaults(true);
    setShowSaved(false);
    setResetError(null);
    try {
      await updateSettingsMutation.mutateAsync(defaultSettings(settings));
      showSavedConfirmation();
    } catch (error) {
      console.error("Failed to reset settings:", error);
      setResetError("Settings could not be reset. Try again.");
    } finally {
      setResettingToDefaults(false);
    }
  };

  if (loading) {
    return <Loading label="Opening settings" />;
  }

  if (error || !settings) {
    return (
      <div className="flex flex-1 items-center justify-center">
        <div className="font-serif text-fault">
          Couldn't load your settings.
        </div>
      </div>
    );
  }

  return (
    <div className="flex min-h-0 w-full flex-1 select-none">
      <nav
        aria-label="Settings"
        className="flex w-[220px] flex-none flex-col gap-0.5 border-r border-line-soft bg-sunken px-3.5 py-6"
      >
        {tabs.map((t) => (
          <button
            key={t.id}
            type="button"
            aria-current={tab === t.id ? "page" : undefined}
            onClick={() => setTab(t.id)}
            className={clsx(
              "rounded-md px-3 py-2 text-left font-serif text-sm",
              tab === t.id
                ? "bg-raised text-ink"
                : "text-ink-2 hover:bg-raised hover:text-ink",
            )}
          >
            {t.label}
          </button>
        ))}
      </nav>
      <main className="min-w-0 flex-1 overflow-y-auto overscroll-contain px-8 py-10 md:px-14">
        <fieldset
          key={tab}
          disabled={resettingToDefaults}
          aria-busy={resettingToDefaults}
          className="k-rise max-w-[680px]"
        >
          {tab === "sharing" && (
            <Sharing settings={settings} onChange={handleChange} />
          )}
          {tab === "groups" && (
            <Groups
              settings={settings}
              onChange={handleChange}
              onOpenGroup={onOpenGroup}
            />
          )}
          {tab === "models" && (
            <Models
              settings={settings}
              onChange={handleChange}
              defaultContextLength={defaultContextLength}
            />
          )}
          {tab === "computer" && (
            <Computer settings={settings} onChange={handleChange} />
          )}

          <div className="mt-10 flex items-center justify-between gap-4">
            {resetError ? (
              <p role="alert" className="font-serif text-[13px] text-fault">
                {resetError}
              </p>
            ) : (
              <span />
            )}
            <Button
              size="sm"
              disabled={resettingToDefaults}
              onClick={() => void handleResetToDefaults()}
            >
              {resettingToDefaults ? "Resetting…" : "Reset to defaults"}
            </Button>
          </div>
        </fieldset>

        {showSaved && (
          <div className="fixed bottom-4 left-1/2 z-50 -translate-x-1/2">
            <Badge className="!bg-raised font-mono !text-ok">Saved</Badge>
          </div>
        )}
      </main>
    </div>
  );
}

type Change = (
  field: keyof SettingsType,
  value: boolean | string | number,
) => void;

function Heading({ title, blurb }: { title: string; blurb: string }) {
  return (
    <header className="mb-6">
      <h1 className="font-serif text-2xl font-semibold text-ink">{title}</h1>
      <p className="mt-1.5 font-serif text-[15px] text-muted">{blurb}</p>
    </header>
  );
}

function Row({
  title,
  description,
  value,
  control,
  children,
}: React.PropsWithChildren<{
  title: string;
  description?: React.ReactNode;
  value?: React.ReactNode;
  control?: React.ReactNode;
}>) {
  return (
    <div className="border-b border-line-soft py-4">
      <div className="flex items-start justify-between gap-6">
        <div className="min-w-0">
          <div className="font-serif text-[15px] text-ink">{title}</div>
          {description && (
            <div className="mt-0.5 font-serif text-[13px] text-muted">
              {description}
            </div>
          )}
        </div>
        {value && (
          <span className="shrink-0 font-mono text-xs text-saffron-bright">
            {value}
          </span>
        )}
        {control}
      </div>
      {children && <div className="mt-4">{children}</div>}
    </div>
  );
}

function Sharing({
  settings,
  onChange,
}: {
  settings: SettingsType;
  onChange: Change;
}) {
  const level = settings.ShareLevel || "balanced";
  return (
    <>
      <Heading
        title="Sharing this computer"
        blurb="Decide when your computer helps your groups."
      />
      <Row
        title="How much to share"
        description="How much of this computer's memory a group can use. It takes effect in the next group you start or join."
        value={shareStops.find((s) => s.value === level)?.label}
      >
        <StopSlider
          label="How much to share"
          stops={shareStops}
          value={level}
          onChange={(v) => onChange("ShareLevel", v)}
        />
      </Row>
      <Row
        title="Keep awake"
        description="Stop this computer sleeping while it's in a group, so the group doesn't pause."
        control={
          <Toggle
            label="Keep awake"
            checked={settings.KeepAwake}
            onChange={(v) => onChange("KeepAwake", v)}
          />
        }
      />
      {!isWindowsPlatform() && (
        <Row
          title="Notify me when a group is ready"
          description="Getting a model ready can take a while. Kafila tells you when everyone can chat."
          control={
            <Toggle
              label="Notify me when a group is ready"
              checked={settings.NotifyReady}
              onChange={(v) => onChange("NotifyReady", v)}
            />
          }
        />
      )}
    </>
  );
}

function groupWhen(info: SessionInfo): string {
  const at = new Date(String(info.session.created_at));
  return isNaN(at.getTime())
    ? ""
    : at.toLocaleDateString(undefined, { day: "numeric", month: "short" });
}

function Groups({
  settings,
  onChange,
  onOpenGroup,
}: {
  settings: SettingsType;
  onChange: Change;
  onOpenGroup?: (id: string) => void;
}) {
  const { data: groups = [] } = useGroups();
  const remove = useDeleteGroup();
  return (
    <>
      <Heading
        title="Your groups"
        blurb="Groups you've started or joined, with their chats."
      />
      {groups.length === 0 ? (
        <p className="border-b border-line-soft py-4 font-serif text-sm text-muted">
          You haven't been in a group yet.
        </p>
      ) : (
        <ul>
          {groups.map((g) => (
            <li
              key={g.session.id}
              className="flex items-center justify-between gap-4 border-b border-line-soft py-3.5"
            >
              <button
                type="button"
                onClick={() => onOpenGroup?.(g.session.id)}
                className="min-w-0 text-left"
              >
                <div className="truncate font-serif text-[15px] text-ink hover:underline">
                  {g.session.name || formatCode(g.session.code)}
                </div>
                <div className="font-mono text-[11px] text-faint">
                  {[
                    groupWhen(g),
                    g.session.role === "host" ? "started by you" : "joined",
                    g.session.model,
                    g.live ? phaseOf(g) : undefined,
                  ]
                    .filter(Boolean)
                    .join(" · ")}
                </div>
              </button>
              {!g.live && (
                <ConfirmButton
                  confirm="Delete it and its chats?"
                  onConfirm={() => remove.mutate(g.session.id)}
                >
                  Delete
                </ConfirmButton>
              )}
            </li>
          ))}
        </ul>
      )}

      <div className="mt-10">
        <MeetingPoint
          key={settings.Rendezvous}
          saved={settings.Rendezvous}
          onChange={onChange}
        />
      </div>
    </>
  );
}

function MeetingPoint({
  saved,
  onChange,
}: {
  saved: string;
  onChange: Change;
}) {
  const [address, setAddress] = useState(saved);
  const [check, setCheck] = useState<{ ok: boolean; error?: string }>();
  const [checking, setChecking] = useState(false);

  const test = async () => {
    setChecking(true);
    setCheck(undefined);
    try {
      setCheck(await checkRendezvous(address));
    } catch (err) {
      setCheck({ ok: false, error: (err as Error).message });
    } finally {
      setChecking(false);
    }
  };

  return (
    <Row
      title="Meeting point"
      description="Where computers find each other. Chats never pass through it unencrypted. Leave it empty for Kafila's own."
    >
      <div className="flex gap-2">
        <input
          value={address}
          onChange={(e) => {
            setAddress(e.target.value);
            setCheck(undefined);
          }}
          onBlur={() => {
            if (address !== saved) onChange("Rendezvous", address.trim());
          }}
          placeholder="34.129.114.53:19400"
          aria-label="Meeting point address"
          spellCheck={false}
          className="min-w-0 flex-1 rounded-md border border-line-strong bg-field px-3 py-2 font-mono text-[13px] text-ink placeholder:text-faint focus:border-saffron-bright focus:outline-none"
        />
        <Button size="sm" onClick={() => void test()} disabled={checking}>
          {checking ? "Testing…" : "Test"}
        </Button>
      </div>
      {check && (
        <p
          role={check.ok ? "status" : "alert"}
          className={clsx(
            "mt-2 font-serif text-[13px]",
            check.ok ? "text-ok" : "text-fault",
          )}
        >
          {check.ok
            ? "Reached it."
            : `Couldn't reach it${check.error ? `: ${check.error}` : "."}`}
        </p>
      )}
    </Row>
  );
}

function Models({
  settings,
  onChange,
  defaultContextLength,
}: {
  settings: SettingsType;
  onChange: Change;
  defaultContextLength?: number;
}) {
  const { data: catalogue = [] } = useCatalogue();
  const { pull, cancel, remove } = useModelActions();

  const chooseModelsDirectory = async () => {
    if (!window.webview?.selectModelsDirectory) return;
    try {
      const directory = await window.webview.selectModelsDirectory();
      if (directory) onChange("Models", directory);
    } catch (error) {
      console.error("Error selecting models directory:", error);
    }
  };

  const context = String(settings.ContextLength || defaultContextLength || 0);

  return (
    <>
      <Heading
        title="Models"
        blurb="Models on this computer, for chatting without a group."
      />
      <ul>
        {catalogue.map((m) => {
          const pulling = m.pull && !m.pull.error;
          const pct =
            m.pull && m.pull.want > 0
              ? Math.round((m.pull.bytes / m.pull.want) * 100)
              : 0;
          return (
            <li key={m.name} className="border-b border-line-soft py-3.5">
              <div className="flex items-center justify-between gap-4">
                <div className="min-w-0">
                  <div className="font-serif text-[15px] text-ink">
                    {m.title || m.name}
                  </div>
                  <div className="font-mono text-[11px] text-faint">
                    {formatBytes(m.bytes)}
                    {m.downloaded
                      ? " · on this computer"
                      : !m.fits_here
                        ? " · too big for this computer alone"
                        : ""}
                  </div>
                </div>
                {pulling ? (
                  <Button size="sm" onClick={() => cancel.mutate(m.name)}>
                    Cancel
                  </Button>
                ) : m.downloaded ? (
                  <ConfirmButton
                    confirm="Delete it?"
                    onConfirm={() => remove.mutate(m.name)}
                  >
                    Delete
                  </ConfirmButton>
                ) : (
                  <Button
                    size="sm"
                    disabled={!m.fits_here}
                    onClick={() => pull.mutate(m.name)}
                  >
                    Download
                  </Button>
                )}
              </div>
              {pulling && (
                <div className="mt-2.5 flex items-center gap-3">
                  <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-line">
                    <div
                      className="h-full rounded-full bg-sand"
                      style={{ width: `${pct}%` }}
                    />
                  </div>
                  <span className="font-mono text-[11px] text-faint">
                    {pct}%
                  </span>
                </div>
              )}
              {m.pull?.error && (
                <p
                  role="alert"
                  className="mt-2 font-serif text-[13px] text-fault"
                >
                  The download failed: {m.pull.error}
                </p>
              )}
            </li>
          );
        })}
      </ul>

      <div className="mt-10">
        <Row
          title="Where models are kept"
          description={
            <span className="font-mono text-xs break-all">
              {settings.Models || "Kafila's own folder"}
            </span>
          }
          control={
            <Button size="sm" onClick={() => void chooseModelsDirectory()}>
              Choose…
            </Button>
          }
        />
        <Row
          title="Context length"
          description="How much of a conversation a model can remember. Groups you start begin at this length, and you can change it when you choose their model."
          value={contextStops.find((s) => s.value === context)?.label}
        >
          {defaultContextLength ? (
            <StopSlider
              label="Context length"
              stops={contextStops}
              value={context}
              onChange={(v) => onChange("ContextLength", Number(v))}
            />
          ) : null}
        </Row>
      </div>
    </>
  );
}

function Computer({
  settings,
  onChange,
}: {
  settings: SettingsType;
  onChange: Change;
}) {
  const theme = settings.Theme || "system";
  return (
    <>
      <Heading
        title="This computer"
        blurb="How this computer shows up, to you and to your groups."
      />
      <Row
        title="Name"
        description="What others in your groups see this computer as."
      >
        <input
          key={settings.DeviceName}
          defaultValue={settings.DeviceName}
          maxLength={40}
          onBlur={(e) => {
            const name = e.currentTarget.value.trim();
            if (name !== settings.DeviceName) onChange("DeviceName", name);
          }}
          aria-label="Computer name"
          className="w-full max-w-sm rounded-md border border-line-strong bg-field px-3 py-2 font-serif text-[15px] text-ink focus:border-saffron-bright focus:outline-none"
        />
      </Row>
      <Row
        title="Appearance"
        control={
          <div
            role="radiogroup"
            aria-label="Appearance"
            className="flex rounded-md border border-line-strong p-0.5"
          >
            {(["system", "dark", "light"] as const).map((t) => (
              <button
                key={t}
                type="button"
                role="radio"
                aria-checked={theme === t}
                onClick={() => onChange("Theme", t)}
                className={clsx(
                  "rounded px-3 py-1 font-mono text-xs capitalize",
                  theme === t
                    ? "bg-raised text-ink"
                    : "text-muted hover:text-ink",
                )}
              >
                {t}
              </button>
            ))}
          </div>
        }
      />
    </>
  );
}
