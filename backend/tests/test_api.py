import json

import httpx
import pytest

from app.config import Settings
from app.main import create_app


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.mark.anyio
async def test_health_and_security_headers() -> None:
    app = create_app(Settings())
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        res = await client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["mode"] == "mock"
    assert res.headers["x-content-type-options"] == "nosniff"
    assert res.headers["x-frame-options"] == "DENY"
    assert res.headers["referrer-policy"] == "no-referrer"
    assert res.headers["x-request-id"]


@pytest.mark.anyio
async def test_chat_stream_emits_typed_sse_events() -> None:
    app = create_app(Settings())
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        res = await client.post(
            "/api/chat/stream",
            json={"messages": [{"role": "user", "content": "hello agent"}]},
        )
    assert res.status_code == 200
    assert res.headers["content-type"].startswith("text/event-stream")

    events: list[tuple[str, dict]] = []
    for block in res.text.strip().split("\n\n"):
        lines = block.splitlines()
        event_name = lines[0].removeprefix("event: ").strip()
        payload = json.loads(lines[1].removeprefix("data: ").strip())
        events.append((event_name, payload))

    names = [name for name, _ in events]
    assert "tool_call" in names
    assert "tool_result" in names
    assert "token" in names
    assert names[-1] == "done"


@pytest.mark.anyio
async def test_rate_limit_enforced_with_security_headers() -> None:
    app = create_app(Settings(rate_limit_requests=2, rate_limit_window_seconds=60))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        payload = {"messages": [{"role": "user", "content": "ping"}]}
        assert (await client.post("/api/chat/stream", json=payload)).status_code == 200
        assert (await client.post("/api/chat/stream", json=payload)).status_code == 200
        limited = await client.post("/api/chat/stream", json=payload)
    assert limited.status_code == 429
    assert limited.headers["x-content-type-options"] == "nosniff"
    assert limited.headers["x-frame-options"] == "DENY"
    assert limited.headers["referrer-policy"] == "no-referrer"

@pytest.mark.anyio
async def test_get_config_mock_mode_and_security_headers() -> None:
    app = create_app(Settings(llm_api_key="", llm_model="gpt-4o-mini"))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        res = await client.get("/api/config")
    assert res.status_code == 200
    assert res.json() == {"mode": "mock", "model": "gpt-4o-mini"}
    assert "llm_api_key" not in res.text
    assert res.headers["x-content-type-options"] == "nosniff"
    assert res.headers["x-frame-options"] == "DENY"
    assert res.headers["referrer-policy"] == "no-referrer"


@pytest.mark.anyio
async def test_get_config_live_mode_hides_api_key() -> None:
    secret_key = "sk-test-secret-do-not-expose"
    app = create_app(Settings(llm_api_key=secret_key, llm_model="gpt-4o"))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        res = await client.get("/api/config")
    assert res.status_code == 200
    body = res.json()
    assert body == {"mode": "live", "model": "gpt-4o"}
    assert "llm_api_key" not in body
    assert secret_key not in res.text
