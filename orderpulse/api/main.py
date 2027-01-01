"""Async FastAPI service with lifespan, Depends, streaming, and rate limiting (Day 17)."""

from __future__ import annotations

import time
import uuid
from collections import deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from orderpulse.agent.graph import OrderPulseAgent
from orderpulse.agent.tools import OrderPulsePredictor
from orderpulse.api.deps import AppContainer, build_container
from orderpulse.api.schemas import (
    AgentResolveRequest,
    AgentResolveResponse,
    HealthResponse,
    RiskScoreRequest,
    RiskScoreResponse,
)
from orderpulse.core.logging import get_logger, set_trace_id
from orderpulse.core.protocols import OrderFeatures

logger = get_logger(__name__)


class SlidingWindowRateLimiter:
    """In-memory per-client sliding-window rate limiter (requests per minute)."""

    def __init__(self, max_requests: int = 300, window_seconds: float = 60.0) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = {}

    def allow(self, client_key: str) -> bool:
        """Return True if ``client_key`` is within rate budget, else False."""
        now = time.monotonic()
        bucket = self._hits.setdefault(client_key, deque())
        cutoff = now - self.window_seconds
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        if len(bucket) >= self.max_requests:
            return False
        bucket.append(now)
        return True


def _get_container(request: Request) -> AppContainer:
    """Retrieve initialized ``AppContainer`` from ``app.state``."""
    container: AppContainer = request.app.state.container
    return container


def _get_predictor(
    container: Annotated[AppContainer, Depends(_get_container)],
) -> OrderPulsePredictor:
    """FastAPI dependency returning the singleton ``OrderPulsePredictor``."""
    return container.predictor


def _get_agent(
    container: Annotated[AppContainer, Depends(_get_container)],
) -> OrderPulseAgent:
    """FastAPI dependency returning the singleton ``OrderPulseAgent``."""
    return container.agent


def create_app(
    container_override: AppContainer | None = None,
    rate_limit_rpm: int = 600,
) -> FastAPI:
    """Create and configure the OrderPulse FastAPI application."""
    limiter = SlidingWindowRateLimiter(max_requests=rate_limit_rpm, window_seconds=60.0)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.container = (
            container_override if container_override is not None else build_container()
        )
        logger.info(
            "OrderPulse API started | model=%s | clauses=%d | llm=%s",
            app.state.container.predictor.model_version,
            len(app.state.container.retriever.valid_clause_ids),
            app.state.container.llm_mode,
        )
        yield
        logger.info("OrderPulse API shutting down")

    app = FastAPI(
        title="Zomato OrderPulse API",
        version="1.0.0",
        description="Delivery Risk Intelligence & Autonomous Order-Resolution Agent",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def trace_and_rate_limit(request: Request, call_next: Any) -> Any:
        trace_id = request.headers.get("X-Trace-ID") or f"tr_{uuid.uuid4().hex[:12]}"
        set_trace_id(trace_id)
        client_ip = request.client.host if request.client else "unknown"
        if request.url.path != "/v1/health" and not limiter.allow(client_ip):
            return JSONResponse(
                status_code=429,
                content={"detail": "Rate limit exceeded", "trace_id": trace_id},
            )
        response = await call_next(request)
        response.headers["X-Trace-ID"] = trace_id
        return response

    @app.exception_handler(ValueError)
    async def value_error_handler(request: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.get("/v1/health", response_model=HealthResponse)
    async def health(
        container: Annotated[AppContainer, Depends(_get_container)],
    ) -> HealthResponse:
        """Return service readiness, active model version, and loaded policy clause count."""
        return HealthResponse(
            status="ok",
            model_version=container.predictor.model_version,
            policy_clauses_loaded=len(container.retriever.valid_clause_ids),
            llm_mode=container.llm_mode,
        )

    @app.post("/v1/risk/score", response_model=RiskScoreResponse)
    async def score_risk(
        payload: RiskScoreRequest,
        predictor: Annotated[OrderPulsePredictor, Depends(_get_predictor)],
    ) -> RiskScoreResponse:
        """Score live delivery delay and calibrated SLA breach probability (P95 < 40 ms)."""
        features = OrderFeatures(
            order_id=payload.order_id,
            restaurant_id=payload.restaurant_id,
            zone_id=payload.zone_id,
            order_placed_at=payload.order_placed_at,
            distance_km=payload.distance_km,
            weather=payload.weather,
            traffic_density=payload.traffic_density,
            is_festival=payload.is_festival,
            kitchen_note=payload.kitchen_note,
        )
        pred = await predictor.predict(features)
        return RiskScoreResponse(
            order_id=pred.order_id,
            predicted_delay_min=pred.predicted_delay_min,
            sla_breach_probability=pred.sla_breach_probability,
            risk_band=pred.risk_band,
            top_drivers=pred.top_drivers,
            model_version=pred.model_version,
            latency_ms=pred.latency_ms,
        )

    @app.post("/v1/agent/resolve", response_model=AgentResolveResponse)
    async def resolve_order(
        payload: AgentResolveRequest,
        agent: Annotated[OrderPulseAgent, Depends(_get_agent)],
    ) -> AgentResolveResponse:
        """Investigate and resolve a delayed or disputed order inside hard policy guardrails."""
        try:
            out = await agent.resolve(
                order_id=payload.order_id,
                customer_id=payload.customer_id,
                message=payload.message,
                channel=payload.channel,
            )
        except Exception as exc:
            logger.exception("Unhandled error resolving order %s", payload.order_id)
            raise HTTPException(status_code=500, detail=f"Resolution failed: {exc}") from exc

        return AgentResolveResponse(
            decision=out.decision,
            credit_inr=out.credit_inr,
            policy_clauses=out.policy_clauses,
            customer_message=out.customer_message,
            escalated=out.escalated,
            guardrail_flags=out.guardrail_flags,
            trace_id=out.trace_id,
            latency_ms=out.latency_ms,
        )

    @app.post("/v1/agent/resolve/stream")
    async def resolve_order_stream(
        payload: AgentResolveRequest,
        agent: Annotated[OrderPulseAgent, Depends(_get_agent)],
    ) -> StreamingResponse:
        """Stream agent resolution events as Server-Sent Events via async generator."""
        generator = agent.stream_resolution(
            order_id=payload.order_id,
            customer_id=payload.customer_id,
            message=payload.message,
            channel=payload.channel,
        )
        return StreamingResponse(generator, media_type="text/event-stream")

    return app


app = create_app()
