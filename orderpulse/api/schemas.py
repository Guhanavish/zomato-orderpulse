"""Strict Pydantic v2 request and response schemas matching PRD Section 3.4."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

ORDER_ID_RE = re.compile(r"^ZMT-[A-Z]{2,4}-\d{8}-\d{6}$")
CUSTOMER_ID_RE = re.compile(r"^CUS-\d{8}$")


class RiskScoreRequest(BaseModel):
    """Request schema for ``POST /v1/risk/score`` (Section 3.4)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    order_id: str
    restaurant_id: str = Field(min_length=3, max_length=64)
    zone_id: str = Field(min_length=3, max_length=64)
    order_placed_at: str
    distance_km: float = Field(ge=0.0, le=100.0)
    weather: str = Field(default="Sunny")
    traffic_density: str = Field(default="Medium")
    is_festival: bool = Field(default=False)
    kitchen_note: str = Field(default="", max_length=500)

    @field_validator("order_id")
    @classmethod
    def check_order_id(cls, v: str) -> str:
        """Enforce ``ZMT-{CITY}-{YYYYMMDD}-{6 digits}`` format."""
        if not ORDER_ID_RE.fullmatch(v):
            raise ValueError(f"Invalid order_id format: {v}")
        return v


class RiskScoreResponse(BaseModel):
    """Response schema for ``POST /v1/risk/score`` (Section 3.4)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    order_id: str
    predicted_delay_min: float
    sla_breach_probability: float = Field(ge=0.0, le=1.0)
    risk_band: Literal["LOW", "MEDIUM", "HIGH"]
    top_drivers: list[str]
    model_version: str
    latency_ms: int = Field(ge=0)


class AgentResolveRequest(BaseModel):
    """Request schema for ``POST /v1/agent/resolve`` and ``/v1/agent/resolve/stream``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    order_id: str
    customer_id: str
    channel: Literal["chat", "voice", "email", "proactive"] = "chat"
    message: str = Field(min_length=1, max_length=2000)

    @field_validator("order_id")
    @classmethod
    def check_order_id(cls, v: str) -> str:
        """Enforce ``ZMT-...`` order ID format."""
        if not ORDER_ID_RE.fullmatch(v):
            raise ValueError(f"Invalid order_id format: {v}")
        return v

    @field_validator("customer_id")
    @classmethod
    def check_customer_id(cls, v: str) -> str:
        """Enforce ``CUS-{8 digits}`` customer ID format."""
        if not CUSTOMER_ID_RE.fullmatch(v):
            raise ValueError(f"Invalid customer_id format: {v}")
        return v


class AgentResolveResponse(BaseModel):
    """Response schema for ``POST /v1/agent/resolve`` (Section 3.4)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    decision: Literal["NOTIFY", "ISSUE_CREDIT", "REROUTE_ALERT", "ESCALATE"]
    credit_inr: int = Field(ge=0, le=500)
    policy_clauses: list[str] = Field(min_length=1)
    customer_message: str
    escalated: bool
    guardrail_flags: list[str]
    trace_id: str
    latency_ms: int = Field(ge=0)


class HealthResponse(BaseModel):
    """Response schema for ``GET /v1/health``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    status: Literal["ok", "degraded"]
    model_version: str
    policy_clauses_loaded: int = Field(ge=0)
    llm_mode: str
