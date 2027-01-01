"""Core domain models and Protocol interfaces (Predictor, Retriever, LLMClient, ActionExecutor)."""

from __future__ import annotations

import re
from collections.abc import AsyncIterator
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, field_validator

ORDER_ID_RE = re.compile(r"^ZMT-[A-Z]{2,4}-\d{8}-\d{6}$")
CLAUSE_ID_RE = re.compile(r"^[A-Z]+-[A-Z]*-?\d+(\.\d+)?$")


class OrderFeatures(BaseModel):
    """Typed live order feature payload consumed by ``Predictor``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    order_id: str
    restaurant_id: str
    zone_id: str
    order_placed_at: str
    distance_km: float = Field(ge=0.0, le=100.0)
    weather: str = Field(default="Sunny")
    traffic_density: str = Field(default="Medium")
    is_festival: bool = Field(default=False)
    kitchen_note: str = Field(default="")
    rider_id: str = Field(default="RDR-UNKNOWN")
    city: str = Field(default="Bengaluru")
    city_type: str = Field(default="Metropolitan")
    vehicle_type: str = Field(default="motorcycle")
    cuisine_primary: str = Field(default="North Indian")
    order_value_inr: float = Field(default=420.0, gt=0.0, le=20_000.0)
    promised_eta_min: int = Field(default=32, ge=15, le=90)
    multiple_deliveries: int = Field(default=0, ge=0, le=3)
    kitchen_load_30m: float = Field(default=1.0, ge=0.0)
    zone_order_density_60m: float = Field(default=4.0, ge=0.0)
    rider_rolling_speed_kmph: float = Field(default=22.0, ge=0.0, le=80.0)
    refund_count_30d: int = Field(default=0, ge=0)

    @field_validator("order_id")
    @classmethod
    def validate_order_id(cls, value: str) -> str:
        """Enforce ``ZMT-{CITY}-{YYYYMMDD}-{6 digits}`` pattern."""
        if not ORDER_ID_RE.fullmatch(value):
            raise ValueError(f"Invalid order_id format: {value}")
        return value


class RiskPrediction(BaseModel):
    """Calibrated delay and SLA breach risk prediction returned by ``Predictor``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    order_id: str
    predicted_delay_min: float
    sla_breach_probability: float = Field(ge=0.0, le=1.0)
    risk_band: Literal["LOW", "MEDIUM", "HIGH"]
    top_drivers: list[str]
    model_version: str
    latency_ms: int = Field(default=0, ge=0)


class PolicyChunk(BaseModel):
    """Single retrieved Zomato policy clause chunk."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    clause_id: str
    section: str
    title: str = Field(default="")
    text: str
    max_credit_inr: float | None = Field(default=None, ge=0.0)
    score: float = Field(default=0.0)


class OrderTimeline(BaseModel):
    """Order lifecycle timestamps, delivery status, and last rider GPS ping."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    order_id: str
    customer_id: str
    is_gold_member: bool = False
    order_value_inr: float = Field(gt=0.0)
    refund_count_30d: int = Field(default=0, ge=0)
    status: Literal["IN_TRANSIT", "DELIVERED", "PREPARING"] = "DELIVERED"
    placed_at: str
    accepted_at: str
    food_ready_at: str | None = None
    picked_up_at: str | None = None
    delivered_at: str | None = None
    promised_eta_min: int = Field(ge=15, le=90)
    actual_delivery_min: int | None = None
    delay_min: float = 0.0
    last_ping_age_min: float = Field(default=1.5, ge=0.0)
    rider_speed_kmph: float = Field(default=20.0, ge=0.0, le=80.0)
    zone_congested: bool = False
    already_compensated: bool = False
    kitchen_note: str = ""
    current_eta_min: int = Field(default=35, ge=5, le=180)


class ResolutionDecision(BaseModel):
    """Structured LLM resolution proposal with hard Pydantic v2 limits (Section 6.3)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    action: Literal["NOTIFY", "ISSUE_CREDIT", "REROUTE_ALERT", "ESCALATE"]
    credit_inr: int = Field(default=0, ge=0, le=500)
    policy_clauses: list[str] = Field(min_length=1)
    customer_message: str = Field(min_length=20, max_length=600)
    language: Literal["en", "hinglish"]
    reasoning_summary: str = Field(max_length=300)

    @field_validator("policy_clauses")
    @classmethod
    def clause_format(cls, v: list[str]) -> list[str]:
        """Validate clause ID format such as ``CX-REF-2.3`` or ``GOLD-1.4``."""
        if not all(CLAUSE_ID_RE.fullmatch(c) for c in v):
            raise ValueError("invalid clause id")
        return v


class ActionResult(BaseModel):
    """Execution outcome returned by ``ActionExecutor`` / ``execute_resolution_action``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    status: Literal["EXECUTED", "ESCALATED", "REJECTED"]
    action: Literal["NOTIFY", "ISSUE_CREDIT", "REROUTE_ALERT", "ESCALATE"]
    final_credit_inr: int = Field(default=0, ge=0, le=500)
    ledger_id: str | None = None
    escalation_ticket_id: str | None = None


class Message(BaseModel):
    """Chat message passed to ``LLMClient``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    role: Literal["system", "user", "assistant", "tool"]
    content: str


class ToolSpec(BaseModel):
    """JSON-schema tool specification advertised to ``LLMClient``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    description: str
    parameters: dict[str, Any]


class LLMResponse(BaseModel):
    """Normalized LLM completion payload."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    content: str
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    model: str = Field(default="deterministic")


@runtime_checkable
class Predictor(Protocol):
    """Interface for live delivery delay & SLA-breach risk prediction."""

    async def predict(self, order: OrderFeatures) -> RiskPrediction:
        """Predict delay minutes and calibrated SLA breach probability."""
        ...


@runtime_checkable
class Retriever(Protocol):
    """Interface for hybrid Zomato policy clause retrieval."""

    async def search(
        self,
        query: str,
        k: int = 5,
        filters: dict[str, str] | None = None,
    ) -> list[PolicyChunk]:
        """Retrieve top-k policy chunks ranked by hybrid similarity."""
        ...


@runtime_checkable
class LLMClient(Protocol):
    """Interface for swappable LLM backends (OpenAI, Anthropic, Gemini, Ollama, Mock)."""

    async def complete(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
        response_model: type[BaseModel] | None = None,
    ) -> LLMResponse:
        """Generate a completion or structured JSON response."""
        ...

    def stream(self, messages: list[Message]) -> AsyncIterator[str]:
        """Stream response text chunks asynchronously."""
        ...


@runtime_checkable
class ActionExecutor(Protocol):
    """Strategy interface for executing bounded resolution actions."""

    async def execute(
        self,
        order_id: str,
        credit_inr: int,
        message: str,
        clause_ids: list[str],
    ) -> ActionResult:
        """Execute one concrete action strategy and return an ``ActionResult``."""
        ...
