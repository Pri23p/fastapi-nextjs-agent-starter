"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import type { AgentSSEEvent, ChatItem, ToolTrace } from "@/lib/sse";

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";
const STORAGE_KEY = "fastapi-nextjs-agent-starter:messages:v1";

function isValidToolTrace(item: unknown): item is ToolTrace {
  if (!item || typeof item !== "object") return false;
  const candidate = item as Record<string, unknown>;
  return (
    typeof candidate.id === "string" &&
    typeof candidate.name === "string" &&
    (candidate.status === "running" || candidate.status === "done") &&
    (candidate.output === undefined || typeof candidate.output === "string")
  );
}

function isValidChatItem(item: unknown): item is ChatItem {
  if (!item || typeof item !== "object") return false;
  const candidate = item as Record<string, unknown>;
  return (
    typeof candidate.id === "string" &&
    (candidate.role === "user" || candidate.role === "assistant") &&
    typeof candidate.content === "string" &&
    candidate.content.length > 0 &&
    (candidate.tools === undefined ||
      (Array.isArray(candidate.tools) && candidate.tools.every(isValidToolTrace)))
  );
}

export function parseSSEBlock(block: string): AgentSSEEvent | null {
  let event = "message";
  let dataLine = "";
  for (const line of block.split(/\r?\n/)) {
    if (line.startsWith("event:")) event = line.slice(6).trim();
    else if (line.startsWith("data:")) dataLine += line.slice(5).trim();
  }
  if (!dataLine) return null;
  try {
    return { event, data: JSON.parse(dataLine) } as AgentSSEEvent;
  } catch {
    return null;
  }
}

export function useAgentStream() {
  const [messages, setMessages] = useState<ChatItem[]>([]);
  const [isStreaming, setIsStreaming] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const hasHydratedRef = useRef(false);

  useEffect(() => {
    try {
      const raw = window.localStorage.getItem(STORAGE_KEY);
      if (raw) {
        const parsed: unknown = JSON.parse(raw);
        if (Array.isArray(parsed)) {
          const valid = parsed.filter(isValidChatItem);
          if (valid.length > 0) {
            setMessages(valid);
          }
        }
      }
    } catch {
      // Ignore malformed or inaccessible localStorage.
    } finally {
      hasHydratedRef.current = true;
    }
  }, []);

  useEffect(() => {
    if (!hasHydratedRef.current || isStreaming) return;
    try {
      const persistable = messages.filter((m) => m.content.length > 0);
      if (persistable.length === 0) {
        window.localStorage.removeItem(STORAGE_KEY);
      } else {
        window.localStorage.setItem(STORAGE_KEY, JSON.stringify(persistable));
      }
    } catch {
      // Ignore storage quota or access errors.
    }
  }, [messages, isStreaming]);

  useEffect(() => {
    const onStorage = (event: StorageEvent) => {
      if (event.key !== STORAGE_KEY) return;
      if (event.newValue === null) {
        abortRef.current?.abort();
        abortRef.current = null;
        setIsStreaming(false);
        setMessages([]);
        setError(null);
        return;
      }
      try {
        const parsed: unknown = JSON.parse(event.newValue);
        if (Array.isArray(parsed)) {
          setMessages(parsed.filter(isValidChatItem));
        }
      } catch {
        // Ignore malformed cross-tab storage updates.
      }
    };

    window.addEventListener("storage", onStorage);
    return () => window.removeEventListener("storage", onStorage);
  }, []);

  const stop = useCallback(() => {
    abortRef.current?.abort();
    abortRef.current = null;
    setIsStreaming(false);
  }, []);

  const clear = useCallback(() => {
    abortRef.current?.abort();
    abortRef.current = null;
    setIsStreaming(false);
    setMessages([]);
    setError(null);
    try {
      window.localStorage.removeItem(STORAGE_KEY);
    } catch {
      // Ignore storage access errors.
    }
  }, []);

  const send = useCallback(
    async (prompt: string) => {
      const trimmed = prompt.trim();
      if (!trimmed || isStreaming) return;

      setError(null);
      const userMsg: ChatItem = { id: crypto.randomUUID(), role: "user", content: trimmed };
      const assistantId = crypto.randomUUID();
      const nextHistory = [...messages, userMsg];

      setMessages([...nextHistory, { id: assistantId, role: "assistant", content: "", tools: [] }]);
      setIsStreaming(true);

      const controller = new AbortController();
      abortRef.current = controller;

      try {
        const res = await fetch(`${API_BASE}/api/chat/stream`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            messages: nextHistory.map(({ role, content }) => ({ role, content })),
          }),
          signal: controller.signal,
        });

        if (!res.ok || !res.body) {
          throw new Error(`Request failed (${res.status})`);
        }

        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";

        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });

          const blocks = buffer.split(/\r?\n\r?\n/);
          buffer = blocks.pop() ?? "";

          for (const block of blocks) {
            const parsed = parseSSEBlock(block);
            if (!parsed) continue;

            if (parsed.event === "token") {
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantId ? { ...m, content: m.content + parsed.data.text } : m,
                ),
              );
            } else if (parsed.event === "tool_call") {
              const trace: ToolTrace = {
                id: parsed.data.id,
                name: parsed.data.name,
                status: "running",
              };
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantId ? { ...m, tools: [...(m.tools ?? []), trace] } : m,
                ),
              );
            } else if (parsed.event === "tool_result") {
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantId
                    ? {
                        ...m,
                        tools: (m.tools ?? []).map((t) =>
                          t.id === parsed.data.id
                            ? { ...t, status: "done", output: parsed.data.output }
                            : t,
                        ),
                      }
                    : m,
                ),
              );
            } else if (parsed.event === "error") {
              setError(parsed.data.message);
            }
          }
        }
      } catch (err) {
        if ((err as Error).name !== "AbortError") {
          setError(err instanceof Error ? err.message : "Streaming error");
        }
      } finally {
        abortRef.current = null;
        setIsStreaming(false);
      }
    },
    [isStreaming, messages],
  );

  return { messages, isStreaming, error, send, stop, clear };
}
