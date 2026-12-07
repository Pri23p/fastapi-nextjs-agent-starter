"""FastAPI application factory for the FastAPI + Next.js Agent Starter."""

from datetime import UTC, datetime
from urllib.parse import urlsplit

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from httpx import AsyncClient, HTTPError, Timeout, TimeoutException

from .config import Settings
from .middleware import (
    SECURITY_HEADERS,
    RateLimitMiddleware,
    RequestIDMiddleware,
    SecurityHeadersMiddleware,
)
from .streaming import ChatStreamRequest, stream_agent_response


def create_app(settings: Settings | None = None) -> FastAPI:
    runtime = settings or Settings()
    app = FastAPI(title=runtime.app_name, version=runtime.app_version)
    app.state.settings = runtime

    app.add_middleware(
        CORSMiddleware,
        allow_origins=runtime.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization", "X-Request-ID"],
    )
    app.add_middleware(
        RateLimitMiddleware,
        max_requests=runtime.rate_limit_requests,
        window_seconds=runtime.rate_limit_window_seconds,
    )
    app.add_middleware(RequestIDMiddleware)
    app.add_middleware(SecurityHeadersMiddleware)

    @app.exception_handler(Exception)
    async def unexpected_error(_: Request, __: Exception) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error"},
            headers=dict(SECURITY_HEADERS),
        )

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {
            "status": "ok",
            "version": runtime.app_version,
            "mode": "live" if runtime.llm_api_key else "mock",
            "timestamp": datetime.now(UTC).isoformat(),
        }

    @app.get("/health/ready")
    async def readiness() -> JSONResponse:
        """Check readiness of the configured LLM provider."""

        # Mock mode has no upstream dependency.
        if not runtime.llm_api_key.strip():
            return JSONResponse(
                status_code=200,
                content={"status": "ready", "mode": "mock"},
            )

        base_url = runtime.llm_base_url.rstrip("/")

        try:
            parsed_url = urlsplit(base_url)
            hostname = parsed_url.hostname
            port = parsed_url.port
        except ValueError:
            return JSONResponse(
                status_code=503,
                content={
                    "status": "not_ready",
                    "reason": "invalid_provider_configuration",
                },
            )

        if (
            not hostname
            or parsed_url.scheme not in {"http", "https"}
        ):
            return JSONResponse(
                status_code=503,
                content={
                    "status": "not_ready",
                    "reason": "invalid_provider_configuration",
                },
            )

        # Detect the documented Ollama configuration.
        is_ollama = (
            runtime.llm_api_key.strip().lower() == "ollama"
            or hostname == "ollama"
            or port == 11434
        )

        if is_ollama:
            check_url = (
                f"{base_url.removesuffix('/v1').rstrip('/')}/api/tags"
            )
            headers = {}
        else:
            check_url = f"{base_url}/models"
            headers = {
                "Authorization": f"Bearer {runtime.llm_api_key}",
            }

        try:
            async with AsyncClient(
                timeout=Timeout(2.0, connect=1.0)
            ) as client:
                response = await client.get(check_url, headers=headers)

            if response.status_code in (401, 403):
                reason = "provider_authentication_failed"
            elif not response.is_success:
                reason = "provider_unavailable"
            else:
                return JSONResponse(
                    status_code=200,
                    content={"status": "ready", "mode": "live"},
                )

        except TimeoutException:
            reason = "provider_timeout"
        except HTTPError:
            reason = "provider_unreachable"

        return JSONResponse(
            status_code=503,
            content={
                "status": "not_ready",
                "reason": reason,
            },
        )


    @app.get("/api/config")
    async def config() -> dict[str, str]:
        return {
            "mode": "live" if runtime.llm_api_key else "mock",
            "model": runtime.llm_model,
        }

    @app.post("/api/chat/stream")
    async def chat_stream(payload: ChatStreamRequest) -> StreamingResponse:
        return StreamingResponse(
            stream_agent_response(payload, runtime),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    return app


app = create_app()
