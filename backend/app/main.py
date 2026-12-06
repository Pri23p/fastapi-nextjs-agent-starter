"""FastAPI application factory for the FastAPI + Next.js Agent Starter."""

from datetime import UTC, datetime

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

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
