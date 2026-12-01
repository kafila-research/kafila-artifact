import { useEffect, useMemo, useRef } from "react";
import { useModels } from "./useModels";
import { useChat } from "./useChats";
import { useSettings } from "./useSettings.ts";
import { Model } from "@/gotypes";
import { isGroupModelName } from "@/api";

// useSelectedModel is the model new messages go to: the one last chosen,
// the one a chat last used when that chat is opened, or, with nothing chosen
// yet, the first model on this machine.
export function useSelectedModel(currentChatId?: string, searchQuery?: string) {
  const { settings, setSettings } = useSettings();
  const { data: models = [], isLoading } = useModels(searchQuery || "");
  const { data: chatData, isLoading: isChatLoading } = useChat(
    currentChatId && currentChatId !== "new" ? currentChatId : "",
  );

  // Track which chat we've already restored the model for
  const restoredChatRef = useRef<string | null>(null);

  // A saved choice that names a group's part is no choice at all.
  const chosen = isGroupModelName(settings.selectedModel)
    ? ""
    : settings.selectedModel;

  const selectedModel: Model | null = useMemo(
    () =>
      models.find((m) => m.model === chosen) ||
      (chosen ? new Model({ model: chosen }) : null),
    [models, chosen],
  );

  // Set model from chat history when chat data loads
  useEffect(() => {
    if (!currentChatId || currentChatId === "new") {
      return;
    }

    // A group's chat runs the group's model, which is not this computer's
    // to pick.
    if (chatData?.chat?.session_id) {
      return;
    }

    if (
      chatData?.chat?.messages &&
      !isChatLoading &&
      !isLoading &&
      restoredChatRef.current !== currentChatId
    ) {
      // Find the most recent model used in this chat
      const lastUsed = [...chatData.chat.messages]
        .reverse()
        .find((message) => message.model);
      // Only a model on this computer can be picked again.
      if (
        lastUsed &&
        lastUsed.model !== settings.selectedModel &&
        models.some((m) => m.model === lastUsed.model)
      ) {
        setSettings({ SelectedModel: lastUsed.model });
      }
      restoredChatRef.current = currentChatId;
    }
  }, [
    currentChatId,
    chatData,
    isChatLoading,
    isLoading,
    models,
    settings.selectedModel,
    setSettings,
  ]);

  // With nothing chosen yet, start with the first model on this machine.
  useEffect(() => {
    if (isLoading || models.length === 0 || chosen) {
      return;
    }
    setSettings({ SelectedModel: models[0].model });
  }, [isLoading, models, chosen, setSettings]);

  // Add the selected model to the models list if it's not already there
  const allModels = useMemo(() => {
    if (!selectedModel || models.find((m) => m.model === selectedModel.model)) {
      return models;
    }
    return [...models, selectedModel];
  }, [models, selectedModel]);

  return {
    selectedModel,
    setSettings,
    models: allModels,
    loading: isLoading,
  };
}
