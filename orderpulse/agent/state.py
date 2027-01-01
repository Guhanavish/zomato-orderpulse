"""LangGraph AgentState TypedDict for the 6-node resolution state machine (Section 6.1)."""

from __future__ import annotations

from typing import Any, TypedDict

from orderpulse.core.protocols import (
    ActionResult,
    OrderTimeline,
    PolicyChunk,
    ResolutionDecision,
    RiskPrediction,
)


class AgentState(TypedDict, total=False):
    """Mutable workflow state passed across OrderPulse agent graph nodes."""

    trace_id: str
    order_id: str
    customer_id: str
    channel: str
    raw_message: str
    sanitized_message: str
    language: str
    detected_intent: str
    is_gold_member: bool
    order_value_inr: float
    refund_count_30d: int
    risk_prediction: RiskPrediction | None
    timeline: OrderTimeline | None
    retrieved_clauses: list[PolicyChunk]
    proposed_decision: ResolutionDecision | None
    final_decision: ResolutionDecision | None
    action_result: ActionResult | None
    guardrail_flags: list[str]
    injection_blocked: bool
    used_fallback: bool
    step_count: int
    max_steps: int
    tool_calls: list[dict[str, Any]]
    error: str | None
