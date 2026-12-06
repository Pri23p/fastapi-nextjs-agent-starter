import { act, renderHook, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { parseSSEBlock, useAgentStream } from "./use-agent-stream";

function createSSEStream(chunks: string[]): ReadableStream<Uint8Array> {
  const encoder = new TextEncoder();
  return new ReadableStream({
    start(controller) {
      for (const chunk of chunks) {
        controller.enqueue(encoder.encode(chunk));
      }
      controller.close();
    },
  });
}

describe("parseSSEBlock", () => {
  it("parses token events", () => {
    const parsed = parseSSEBlock('event: token\ndata: {"text":"hello"}');
    expect(parsed).toEqual({ event: "token", data: { text: "hello" } });
  });

  it("parses tool_call events", () => {
    const parsed = parseSSEBlock(
      'event: tool_call\ndata: {"id":"tc-1","name":"search","arguments":{"q":"vitest"}}',
    );
    expect(parsed).toEqual({
      event: "tool_call",
      data: { id: "tc-1", name: "search", arguments: { q: "vitest" } },
    });
  });

  it("parses tool_result events", () => {
    const parsed = parseSSEBlock(
      'event: tool_result\ndata: {"id":"tc-1","name":"search","output":"3 results"}',
    );
    expect(parsed).toEqual({
      event: "tool_result",
      data: { id: "tc-1", name: "search", output: "3 results" },
    });
  });

  it("parses done events", () => {
    const parsed = parseSSEBlock('event: done\ndata: {"mode":"mock"}');
    expect(parsed).toEqual({ event: "done", data: { mode: "mock" } });
  });

  it("parses error events", () => {
    const parsed = parseSSEBlock('event: error\ndata: {"message":"rate limit"}');
    expect(parsed).toEqual({ event: "error", data: { message: "rate limit" } });
  });

  it("handles CRLF line endings and multi-line data", () => {
    const parsed = parseSSEBlock('event: token\r\ndata: {"text":\r\ndata: "world"}');
    expect(parsed).toEqual({ event: "token", data: { text: "world" } });
  });

  it("returns null for empty or data-less blocks", () => {
    expect(parseSSEBlock("")).toBeNull();
    expect(parseSSEBlock("   \n  ")).toBeNull();
    expect(parseSSEBlock("event: token")).toBeNull();
    expect(parseSSEBlock(": keep-alive")).toBeNull();
  });

  it("returns null for malformed JSON payloads", () => {
    expect(parseSSEBlock("event: token\ndata: {not-json")).toBeNull();
    expect(parseSSEBlock("event: error\ndata: undefined")).toBeNull();
  });
});

const STORAGE_KEY = "fastapi-nextjs-agent-starter:messages:v1";

describe("useAgentStream", () => {
  beforeEach(() => {
    window.localStorage.clear();
    vi.restoreAllMocks();
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("streams token, tool_call, tool_result, and done events into messages", async () => {
    const stream = createSSEStream([
      'event: tool_call\ndata: {"id":"t1","name":"lookup"}\n\n',
      'event: tool_result\ndata: {"id":"t1","name":"lookup","output":"ok"}\n\n',
      'event: token\ndata: {"text":"Hi "}\n\n',
      'event: token\ndata: {"text":"there"}\n\n',
      'event: done\ndata: {"mode":"mock"}\n\n',
    ]);

    const fetchMock = vi.fn().mockResolvedValue(new Response(stream, { status: 200 }));
    vi.stubGlobal("fetch", fetchMock);

    const { result } = renderHook(() => useAgentStream());

    await act(async () => {
      await result.current.send("hello");
    });

    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(result.current.isStreaming).toBe(false);
    expect(result.current.error).toBeNull();
    expect(result.current.messages).toHaveLength(2);
    expect(result.current.messages[0]).toMatchObject({ role: "user", content: "hello" });
    expect(result.current.messages[1]).toMatchObject({
      role: "assistant",
      content: "Hi there",
      tools: [{ id: "t1", name: "lookup", status: "done", output: "ok" }],
    });
  });

  it("sets error when an SSE error event is received", async () => {
    const stream = createSSEStream(['event: error\ndata: {"message":"upstream failed"}\n\n']);
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(stream, { status: 200 })));

    const { result } = renderHook(() => useAgentStream());

    await act(async () => {
      await result.current.send("trigger error");
    });

    expect(result.current.error).toBe("upstream failed");
    expect(result.current.isStreaming).toBe(false);
  });

  it("aborts the active stream via AbortController without setting an error", async () => {
    let capturedSignal: AbortSignal | undefined;
    let releaseRead: (() => void) | undefined;

    const pendingStream = new ReadableStream<Uint8Array>({
      pull(controller) {
        return new Promise<void>((resolve, reject) => {
          releaseRead = () => {
            const abortErr = new DOMException("Aborted", "AbortError");
            controller.error(abortErr);
            reject(abortErr);
          };
          capturedSignal?.addEventListener("abort", () => {
            const abortErr = new DOMException("Aborted", "AbortError");
            reject(abortErr);
          });
          void resolve;
        });
      },
    });

    const fetchMock = vi.fn().mockImplementation((_url: string, init?: RequestInit) => {
      capturedSignal = init?.signal ?? undefined;
      return Promise.resolve(new Response(pendingStream, { status: 200 }));
    });
    vi.stubGlobal("fetch", fetchMock);

    const { result } = renderHook(() => useAgentStream());

    let sendPromise!: Promise<void>;
    act(() => {
      sendPromise = result.current.send("long request");
    });

    await waitFor(() => {
      expect(result.current.isStreaming).toBe(true);
      expect(capturedSignal).toBeDefined();
    });

    expect(capturedSignal?.aborted).toBe(false);

    act(() => {
      result.current.stop();
    });

    expect(capturedSignal?.aborted).toBe(true);
    expect(result.current.isStreaming).toBe(false);

    if (releaseRead) releaseRead();
    await act(async () => {
      await sendPromise;
    });

    expect(result.current.error).toBeNull();
    expect(result.current.isStreaming).toBe(false);
  });

  it("hydrates valid persisted messages from localStorage and ignores malformed entries", () => {
    window.localStorage.setItem(
      STORAGE_KEY,
      JSON.stringify([
        { id: "m1", role: "user", content: "Saved question" },
        {
          id: "m2",
          role: "assistant",
          content: "Saved answer",
          tools: [{ id: "t1", name: "lookup", status: "done", output: "ok" }],
        },
        { id: "m3", role: "assistant", content: "" },
        { id: "m4", role: "assistant", content: "Bad tools", tools: "not-an-array" },
        {
          id: "m5",
          role: "assistant",
          content: "Bad tool item",
          tools: [{ id: "t2", name: "lookup", status: "invalid" }],
        },
        { id: 123, role: "invalid", content: null },
      ]),
    );

    const { result } = renderHook(() => useAgentStream());

    expect(result.current.messages).toEqual([
      { id: "m1", role: "user", content: "Saved question" },
      {
        id: "m2",
        role: "assistant",
        content: "Saved answer",
        tools: [{ id: "t1", name: "lookup", status: "done", output: "ok" }],
      },
    ]);
  });

  it("persists completed non-streaming messages and resets state + storage on clear()", async () => {
    const stream = createSSEStream([
      'event: token\ndata: {"text":"Persisted reply"}\n\n',
      'event: done\ndata: {"mode":"mock"}\n\n',
    ]);
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(stream, { status: 200 })));

    const { result } = renderHook(() => useAgentStream());

    await act(async () => {
      await result.current.send("Keep me");
    });

    const stored = JSON.parse(window.localStorage.getItem(STORAGE_KEY) ?? "[]");
    expect(stored).toHaveLength(2);
    expect(stored[0]).toMatchObject({ role: "user", content: "Keep me" });
    expect(stored[1]).toMatchObject({ role: "assistant", content: "Persisted reply" });

    act(() => {
      result.current.clear();
    });

    expect(result.current.messages).toEqual([]);
    expect(result.current.error).toBeNull();
    expect(window.localStorage.getItem(STORAGE_KEY)).toBeNull();
  });

  it("does not persist messages while streaming is in progress", async () => {
    let releaseRead: (() => void) | undefined;
    const pendingStream = new ReadableStream<Uint8Array>({
      pull(controller) {
        return new Promise<void>((resolve) => {
          releaseRead = () => {
            controller.close();
            resolve();
          };
        });
      },
    });

    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(new Response(pendingStream, { status: 200 })),
    );

    const { result } = renderHook(() => useAgentStream());

    let sendPromise!: Promise<void>;
    act(() => {
      sendPromise = result.current.send("In flight");
    });

    await waitFor(() => {
      expect(result.current.isStreaming).toBe(true);
    });

    expect(window.localStorage.getItem(STORAGE_KEY)).toBeNull();

    act(() => {
      result.current.stop();
    });
    if (releaseRead) releaseRead();
    await act(async () => {
      await sendPromise;
    });
  });

  it("omits empty-content assistant placeholders from localStorage after a failed stream", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(null, { status: 500 })));

    const { result } = renderHook(() => useAgentStream());

    await act(async () => {
      await result.current.send("Will fail");
    });

    const stored = JSON.parse(window.localStorage.getItem(STORAGE_KEY) ?? "[]");
    expect(stored).toHaveLength(1);
    expect(stored[0]).toMatchObject({ role: "user", content: "Will fail" });
  });

  it("clears messages when another tab removes the storage key", () => {
    window.localStorage.setItem(
      STORAGE_KEY,
      JSON.stringify([{ id: "m1", role: "user", content: "From tab 1" }]),
    );

    const { result } = renderHook(() => useAgentStream());
    expect(result.current.messages).toHaveLength(1);

    act(() => {
      window.dispatchEvent(
        new StorageEvent("storage", {
          key: STORAGE_KEY,
          newValue: null,
        }),
      );
    });

    expect(result.current.messages).toEqual([]);
    expect(result.current.error).toBeNull();
  });
});
