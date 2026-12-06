"use client";

import { useState, type FormEvent } from "react";
import { useAgentStream } from "@/hooks/use-agent-stream";

export default function HomePage() {
  const [input, setInput] = useState("");
  const { messages, isStreaming, error, send, stop, clear } = useAgentStream();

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
