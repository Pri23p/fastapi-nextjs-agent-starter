"use client";

import { useEffect, useRef, useState, type FormEvent } from "react";
import { useAgentStream } from "@/hooks/use-agent-stream";

export default function HomePage() {
  const [input, setInput] = useState("");
  const [canCopy, setCanCopy] = useState(false);
  const [copyFeedback, setCopyFeedback] = useState<{ messageId: string; text: string } | null>(null);
  const feedbackTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const { messages, isStreaming, error, send, stop, clear } = useAgentStream();

  useEffect(() => {
    setCanCopy(typeof navigator !== "undefined" && typeof navigator.clipboard?.writeText === "function");
    return () => {
      if (feedbackTimer.current !== null) clearTimeout(feedbackTimer.current);
    };
  }, []);

  const copyMessage = async (messageId: string, content: string) => {
    try {
      await navigator.clipboard.writeText(content);
      setCopyFeedback({ messageId, text: "Copied!" });
    } catch {
      setCopyFeedback({ messageId, text: "Unable to copy." });
    }

    if (feedbackTimer.current !== null) clearTimeout(feedbackTimer.current);
    feedbackTimer.current = setTimeout(() => {
      setCopyFeedback((current) => current?.messageId === messageId ? null : current);
    }, 1500);
  };

  const onSubmit = (e: FormEvent) => {
    e.preventDefault();
    if (!input.trim()) return;
    void send(input);
    setInput("");
  };

  const onClear = () => {
    clear();
    setInput("");
  };

  return (
    <main>
      <header>
        <h1 style={{ margin: 0, fontSize: 22 }}>FastAPI + Next.js Agent Starter</h1>
        <p style={{ margin: "4px 0 0", color: "var(--muted)", fontSize: 14 }}>
          Typed SSE streaming with tool traces, rate limiting, and security headers.
        </p>
      </header>

      <section className="messages">
        {messages.map((m) => (
          <article key={m.id} className={`bubble ${m.role}`}>
            {m.tools?.map((t) => (
              <span key={t.id} className="tool-pill">
                {t.name}: {t.status === "done" ? t.output : "running..."}
              </span>
            ))}
            <div>{m.content || (isStreaming && m.role === "assistant" ? "..." : "")}</div>
            {canCopy
              && m.role === "assistant"
              && m.content.trim().length > 0
              && !(isStreaming && messages[messages.length - 1]?.id === m.id)
              && (
                <>
                  <button
                    type="button"
                    className="copy-button"
                    aria-label="Copy assistant message"
                    onClick={() => void copyMessage(m.id, m.content)}
                  >
                    <svg aria-hidden="true" viewBox="0 0 24 24" width="16" height="16" fill="none">
                      <rect x="8" y="8" width="12" height="12" rx="2" stroke="currentColor" strokeWidth="2" />
                      <path d="M16 8V5a2 2 0 0 0-2-2H5a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h3" stroke="currentColor" strokeWidth="2" />
                    </svg>
                  </button>
                  {copyFeedback?.messageId === m.id && (
                    <span className="copy-status" role="status" aria-live="polite">
                      {copyFeedback.text}
                    </span>
                  )}
                </>
              )}
          </article>
        ))}
      </section>

      {error && <p className="error">{error}</p>}

      <form onSubmit={onSubmit}>
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Ask the agent anything..."
          disabled={isStreaming}
        />
        {isStreaming ? (
          <button type="button" className="stop" onClick={stop}>
            Stop
          </button>
        ) : (
          <button type="submit">Send</button>
        )}
        <button
          type="button"
          className="clear"
          onClick={onClear}
          disabled={isStreaming || messages.length === 0}
        >
          Clear
        </button>
      </form>
    </main>
  );
}
