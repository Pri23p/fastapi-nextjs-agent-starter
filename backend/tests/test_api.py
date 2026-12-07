import json
from unittest.mock import patch

import httpx
import pytest

from app.config import Settings
from app.main import create_app
from app.streaming import ChatMessage, ChatStreamRequest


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
async def test_chat_stream_rejects_http_provider_with_real_api_key() -> None:
    from app import streaming

    settings = Settings(
        llm_api_key="real-secret-key",
        llm_base_url="http://localhost:11434/v1",
    )
    app = create_app(settings)

    async def fail_if_called(*args, **kwargs):
        raise AssertionError("Upstream provider must not be called over HTTP")

    with patch.object(streaming, "httpx") as mocked_httpx:
        mocked_httpx.AsyncClient = fail_if_called

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:
            res = await client.post(
                "/api/chat/stream",
                json={"messages": [{"role": "user", "content": "hello"}]},
            )

    assert res.status_code == 200
    assert "Provider URL must use HTTPS" in res.text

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

def test_system_prompt_is_optional() -> None:
    request = ChatStreamRequest(
        messages=[{"role": "user", "content": "Hello"}]
    )
    assert request.system_prompt is None


def test_system_prompt_is_accepted() -> None:
    request = ChatStreamRequest(
        messages=[{"role": "user", "content": "Hello"}],
        system_prompt="You are a Python tutor",
    )
    assert request.system_prompt == "You are a Python tutor"


def test_system_prompt_max_length_validation() -> None:
    with pytest.raises(ValueError):
        ChatStreamRequest(
            messages=[{"role": "user", "content": "Hello"}],
            system_prompt="x" * 10_001,
        )



@pytest.mark.anyio
async def test_chat_stream_mentions_system_prompt() -> None:
    app = create_app(Settings())
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as client:
        res = await client.post(
            "/api/chat/stream",
            json={
                "messages": [
                    {"role": "user", "content": "Hello"}
                ],
                "system_prompt": "You are a Python tutor",
            },
        )

    assert res.status_code == 200
    events = [
        json.loads(line.removeprefix("data: "))
        for line in res.text.splitlines()
        if line.startswith("data: ")
    ]

    streamed_text = "".join(
        event["text"]
        for event in events
        if "text" in event
    )
    assert "System prompt: You are a Python tutor." in streamed_text


@pytest.mark.anyio
async def test_system_prompt_prepended_without_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app import streaming

    captured: dict = {}

    class MockResponse:
        status_code = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def aiter_lines(self):
            yield "data: [DONE]"

    class MockClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        def stream(self, method, url, **kwargs):
            captured.update(kwargs["json"])
            return MockResponse()

    monkeypatch.setattr(streaming.httpx, "AsyncClient", MockClient)

    messages = [
        ChatMessage(role="user", content="Hello")
    ]
    original_messages = [message.model_dump() for message in messages]

    settings = Settings(llm_api_key="test-key")

    async for _ in streaming.stream_openai_compatible(
        messages,
        settings,
        system_prompt="You are a helpful assistant",
    ):
        pass

    assert captured["messages"][0] == {
        "role": "system",
        "content": "You are a helpful assistant",
    }

    assert captured["messages"][1] == {
        "role": "user",
        "content": "Hello",
    }

    assert [message.model_dump() for message in messages] == original_messages


@pytest.mark.anyio
async def test_unhandled_500_preserves_security_headers() -> None:
    app = create_app(Settings())

    @app.get("/_test-boom")
    async def _boom() -> None:
        raise RuntimeError("boom")

    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        res = await client.get("/_test-boom")

    assert res.status_code == 500
    assert res.headers["x-content-type-options"] == "nosniff"
    assert res.headers["x-frame-options"] == "DENY"
    assert res.headers["referrer-policy"] == "no-referrer"



@pytest.mark.anyio
async def test_readiness_mock_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_call(*args, **kwargs):
        raise AssertionError("Mock mode must not call upstream")

    monkeypatch.setattr("app.main.AsyncClient", unexpected_call)

    app = create_app(Settings())
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as client:
        response = await client.get("/health/ready")

    assert response.status_code == 200
    assert response.json() == {"status": "ready", "mode": "mock"}


@pytest.mark.anyio
async def test_readiness_openai_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class MockResponse:
        status_code = 200
        is_success = True

    class MockClient:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def get(self, url, headers):
            assert url == "https://api.openai.com/v1/models"
            assert headers["Authorization"] == "Bearer test-key"
            return MockResponse()

    monkeypatch.setattr("app.main.AsyncClient", MockClient)

    app = create_app(Settings(llm_api_key="test-key"))
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as client:
        response = await client.get("/health/ready")

    assert response.status_code == 200
    assert response.json() == {"status": "ready", "mode": "live"}


@pytest.mark.anyio
async def test_readiness_ollama_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class MockResponse:
        status_code = 200
        is_success = True

    class MockClient:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def get(self, url, headers):
            assert url == "http://localhost:11434/api/tags"
            assert headers == {}
            return MockResponse()

    monkeypatch.setattr("app.main.AsyncClient", MockClient)

    settings = Settings(
        llm_api_key="ollama",
        llm_base_url="http://localhost:11434/v1",
        llm_model="llama3.2",
    )

    app = create_app(settings)
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as client:
        response = await client.get("/health/ready")

    assert response.status_code == 200
    assert response.json() == {"status": "ready", "mode": "live"}


@pytest.mark.anyio
async def test_readiness_provider_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class MockResponse:
        status_code = 503
        is_success = False

    class MockClient:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def get(self, url, headers):
            return MockResponse()

    monkeypatch.setattr("app.main.AsyncClient", MockClient)

    app = create_app(Settings(llm_api_key="test-key"))
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as client:
        response = await client.get("/health/ready")

    assert response.status_code == 503
    assert response.json() == {
        "status": "not_ready",
        "reason": "provider_unavailable",
    }

@pytest.mark.anyio
@pytest.mark.parametrize("status_code", [401, 403])
async def test_readiness_authentication_failure(
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
) -> None:
    class MockResponse:
        is_success = False

        def __init__(self, status_code):
            self.status_code = status_code

    class MockClient:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def get(self, url, headers):
            return MockResponse(status_code)

    monkeypatch.setattr("app.main.AsyncClient", MockClient)

    secret = "test-secret-key"
    app = create_app(Settings(llm_api_key=secret))
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as client:
        response = await client.get("/health/ready")

    assert response.status_code == 503
    assert response.json() == {
        "status": "not_ready",
        "reason": "provider_authentication_failed",
    }
    assert secret not in response.text

@pytest.mark.anyio
async def test_readiness_provider_unreachable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class MockClient:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def get(self, url, headers):
            raise httpx.ConnectError("Connection failed")

    monkeypatch.setattr("app.main.AsyncClient", MockClient)

    app = create_app(Settings(llm_api_key="test-key"))
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as client:
        response = await client.get("/health/ready")

    assert response.status_code == 503
    assert response.json()["reason"] == "provider_unreachable"
    assert "test-key" not in response.text


@pytest.mark.anyio
async def test_readiness_invalid_provider_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_call(*args, **kwargs):
        raise AssertionError("Invalid URL must not call upstream")

    monkeypatch.setattr("app.main.AsyncClient", unexpected_call)

    app = create_app(
        Settings(
            llm_api_key="test-key",
            llm_base_url="ftp://invalid-provider.com",
        )
    )
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as client:
        response = await client.get("/health/ready")

    assert response.status_code == 503
    assert response.json()["reason"] == "invalid_provider_configuration"

@pytest.mark.anyio
async def test_health_does_not_call_upstream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_call(*args, **kwargs):
        raise AssertionError("Liveness must not call upstream")

    monkeypatch.setattr("app.main.AsyncClient", unexpected_call)

    app = create_app(Settings(llm_api_key="test-key"))
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as client:
        response = await client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
