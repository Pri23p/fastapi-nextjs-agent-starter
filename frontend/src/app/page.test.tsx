import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { createElement } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { ChatItem } from "@/lib/sse";
import { useAgentStream } from "@/hooks/use-agent-stream";
import HomePage from "./page";

vi.mock("@/hooks/use-agent-stream", () => ({
  useAgentStream: vi.fn(),
}));

const mockedUseAgentStream = vi.mocked(useAgentStream);
const writeText = vi.fn<() => Promise<void>>();

function mockMessages(messages: ChatItem[], isStreaming = false) {
  mockedUseAgentStream.mockReturnValue({
    messages,
    isStreaming,
    error: null,
    send: vi.fn().mockResolvedValue(undefined),
    stop: vi.fn(),
    clear: vi.fn(),
  });
}

describe("assistant message copy button", () => {
  beforeEach(() => {
    writeText.mockReset().mockResolvedValue(undefined);
    Object.defineProperty(navigator, "clipboard", {
      configurable: true,
      value: { writeText },
    });
  });

  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
  });

  it("copies non-empty assistant messages and announces success", async () => {
    mockMessages([
      { id: "user-1", role: "user", content: "Question" },
      { id: "assistant-1", role: "assistant", content: "Answer" },
      { id: "assistant-empty", role: "assistant", content: "" },
      { id: "assistant-whitespace", role: "assistant", content: " \n " },
    ]);

    render(createElement(HomePage));
    const buttons = await screen.findAllByRole("button", { name: "Copy assistant message" });
    expect(buttons).toHaveLength(1);

    fireEvent.click(buttons[0]!);

    expect(writeText).toHaveBeenCalledWith("Answer");
    expect((await screen.findByRole("status")).textContent).toBe("Copied!");
  });

  it("hides copy for the streaming message but keeps completed messages copyable", async () => {
    mockMessages(
      [
        { id: "assistant-done", role: "assistant", content: "Completed answer" },
        { id: "user-2", role: "user", content: "Next question" },
        { id: "assistant-streaming", role: "assistant", content: "Partial answer" },
      ],
      true,
    );

    render(createElement(HomePage));

    expect(await screen.findAllByRole("button", { name: "Copy assistant message" })).toHaveLength(1);
  });

  it("does not render a copy button when the clipboard API is unavailable", async () => {
    Object.defineProperty(navigator, "clipboard", { configurable: true, value: undefined });
    mockMessages([{ id: "assistant-1", role: "assistant", content: "Answer" }]);

    render(createElement(HomePage));

    expect(screen.queryByRole("button", { name: "Copy assistant message" })).toBeNull();
  });
});
