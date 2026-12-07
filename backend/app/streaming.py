"""Typed SSE event helpers and agent streaming engine (mock + OpenAI-compatible)."""

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any, Literal
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, Field

from .config import Settings


class ChatMessage(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str = Field(..., min_length=1, max_length=16_000)


class ChatStreamRequest(BaseModel):
    messages: list[ChatMessage] = Field(..., min_length=1)
    model: str | None = None
    system_prompt: str | None = Field(default=None, max_length=10_000)


def format_sse(event: str, data: dict[str, Any]) -> str:
    """Serialize a typed event into the standard text/event-stream wire format."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def stream_mock_agent(
    prompt: str,
    system_prompt: str | None = None,
) -> AsyncIterator[str]:
    """Zero-config local agent stream so the starter works immediately without API keys."""
    yield format_sse(
        "tool_call",
        {"id": "call_1", "name": "analyze_prompt", "arguments": {"chars": len(prompt)}},
    )
    await asyncio.sleep(0.05)
    yield format_sse(
        "tool_result",
        {"id": "call_1", "name": "analyze_prompt", "output": f"Received {len(prompt)} chars"},
    )

    reply = (
        f"Echo agent ready. You asked: \"{prompt}\". "
        f"{f'System prompt: {system_prompt}. ' if system_prompt else ''}"
        "Set LLM_API_KEY in backend/.env to connect any OpenAI-compatible model "
        "(OpenAI, OpenRouter, Ollama, vLLM, or Gemini)."
    )
    for word in reply.split(" "):
        yield format_sse("token", {"text": f"{word} "})
        await asyncio.sleep(0.015)

    yield format_sse("done", {"mode": "mock"})


async def stream_openai_compatible(
    messages: list[ChatMessage],
    settings: Settings,
    model_override: str | None = None,
    system_prompt: str | None = None,
) -> AsyncIterator[str]:
    """Stream tokens from any OpenAI-compatible /chat/completions endpoint."""
    base_url = settings.llm_base_url.rstrip("/")

    try:
        parsed_url = urlsplit(base_url)
        hostname = parsed_url.hostname
        _ = parsed_url.port  # raises ValueError if the port is invalid
    except ValueError:
        yield format_sse(
            "error",
            {"message": "Invalid provider URL configuration."},
        )
        return

    is_ollama_marker = settings.llm_api_key.strip().lower() == "ollama"

    local_ollama_hosts = {
        "localhost",
        "127.0.0.1",
        "::1",
        "ollama",
    }

    is_credential_free_local_ollama = (
        is_ollama_marker
        and parsed_url.scheme == "http"
        and hostname in local_ollama_hosts
    )

    if (
        not hostname
        or parsed_url.scheme not in {"http", "https"}
        or parsed_url.query
        or parsed_url.fragment
        or (
            parsed_url.scheme != "https"
            and not is_credential_free_local_ollama
        )
    ):
        yield format_sse(
            "error",
            {"message": "Provider URL must use HTTPS when sending API credentials."},
        )
        return

    url = f"{base_url}/chat/completions"
    prepared_messages = [m.model_dump() for m in messages]

    if system_prompt is not None:
        prepared_messages.insert(
            0,
            {
                "role": "system",
                "content": system_prompt,
            },
        )

    payload = {
        "model": model_override or settings.llm_model,
        "messages": prepared_messages,
        "stream": True,
    }
    headers = {

        "Content-Type": "application/json",
    }

    if not is_ollama_marker:
        headers["Authorization"] = f"Bearer {settings.llm_api_key}"

    async with (
        httpx.AsyncClient(timeout=60.0) as client,
        client.stream("POST", url, json=payload, headers=headers) as response,
    ):
        if response.status_code >= 400:
            detail = (await response.aread()).decode("utf-8", errors="replace")[:300]
            yield format_sse(
                "error",
                {"message": f"Upstream provider error ({response.status_code}): {detail}"},
            )
            return

        async for line in response.aiter_lines():
            if not line.startswith("data: "):
                continue
            raw = line[6:].strip()
            if raw == "[DONE]":
                yield format_sse("done", {"mode": "live"})
                return
            try:
                chunk = json.loads(raw)
            except json.JSONDecodeError:
                continue
            delta = (chunk.get("choices") or [{}])[0].get("delta") or {}
            if text := delta.get("content"):
                yield format_sse("token", {"text": text})

    yield format_sse("done", {"mode": "live"})


async def stream_agent_response(
    request: ChatStreamRequest,
    settings: Settings,
) -> AsyncIterator[str]:
    """Route to a live OpenAI-compatible provider when LLM_API_KEY is set, else mock."""
    if not settings.llm_api_key:
        last_user = next(
            (m.content for m in reversed(request.messages) if m.role == "user"),
            request.messages[-1].content,
        )
        async for chunk in stream_mock_agent(last_user, request.system_prompt):
            yield chunk
        return

    try:
        async for chunk in stream_openai_compatible(
            request.messages,
            settings,
            request.model,
            request.system_prompt,
        ):
            yield chunk
    except httpx.HTTPError as exc:
        yield format_sse("error", {"message": f"Provider request failed: {exc}"}
    )