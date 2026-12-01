import type { Message } from "@/gotypes";

/**
 * A chat as Markdown, to paste into notes or send on: who said what, in
 * order. Thinking is left out; it is the model's working, not its answer.
 */
export function chatAsMarkdown(
  title: string | undefined,
  messages: Message[],
  model: string,
): string {
  const parts: string[] = [];
  if (title) parts.push(`# ${title}`);
  for (const m of messages) {
    const text = m.content?.trim();
    if (!text) continue;
    if (m.role === "user") parts.push(`**You:**\n\n${text}`);
    else if (m.role === "assistant") parts.push(`**${model}:**\n\n${text}`);
  }
  return parts.join("\n\n---\n\n") + "\n";
}
