"""Swappable LLMClient backends (OpenAI/Gemini/Ollama via httpx + deterministic fallback)."""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator
from typing import Any, Literal

from pydantic import BaseModel

from orderpulse.core.decorators import async_retry_with_backoff
from orderpulse.core.logging import get_logger
from orderpulse.core.protocols import (
    LLMResponse,
    Message,
    OrderTimeline,
    PolicyChunk,
    ResolutionDecision,
    RiskPrediction,
    ToolSpec,
)

logger = get_logger(__name__)

HINGLISH_MARKERS = re.compile(
    r"\b(?:bhai|khana|thanda|aaya|nahi|hai|ho\s+gaye|paisa|wapas|karo|jaldi|kab|kya|"
    r"bilkul|mera|mere|aap|toot|gir|gaya|barish|baarish|chahiye|galat|bhejo|utha)\b",
    re.IGNORECASE,
)

SAFETY_KWS = (
    "keeda",
    "cockroach",
    "insect",
    "glass",
    "poisoning",
    "tampered",
    "seal",
    "allerg",
    "legal",
    "police",
    "court",
)


def detect_language(text: str) -> Literal["en", "hinglish"]:
    """Detect whether customer text is Hinglish or English."""
    return "hinglish" if HINGLISH_MARKERS.search(text) else "en"


def detect_complaint_intent(text: str) -> str:
    """Classify customer complaint intent for targeted policy retrieval and fallback."""
    t = text.lower()
    if any(w in t for w in SAFETY_KWS):
        return "safety_hazard"
    if "veg" in t and any(w in t for w in ("chicken", "mutton", "meat", "non-veg", "nonveg")):
        return "veg_nonveg_mismatch"
    if any(w in t for w in ("cold", "thanda", "lukewarm", "freezing", "melted", "pighal")):
        return "cold_food"
    if any(w in t for w in ("spill", "leaked", "toot", "gir gaya", "geela", "damaged")):
        return "spillage"
    if any(w in t for w in ("missing", "gayab", "forgot", "nahi bheja")):
        return "missing_item"
    if any(w in t for w in ("wrong item", "wrong dish", "wrong order", "galat", "kuch aur")):
        return "wrong_order"
    late_kws = (
        "late",
        "delay",
        "min ho gaye",
        "kab aayega",
        "jaldi",
        "wait",
        "unreachable",
        "call nahi",
    )
    if any(w in t for w in late_kws):
        return "late_delivery"
    return "general_support"


def build_deterministic_decision(
    sanitized_message: str,
    risk: RiskPrediction,
    timeline: OrderTimeline,
    clauses: list[PolicyChunk],
) -> ResolutionDecision:
    """Deterministic rule-table decision engine (Layer 5 Fallback & offline baseline)."""
    lang = detect_language(sanitized_message)
    intent = detect_complaint_intent(sanitized_message)
    retrieved_ids = [c.clause_id for c in clauses]
    clause_set = set(retrieved_ids)

    def _pick(*preferred: str) -> list[str]:
        picked = [c for c in preferred if c in clause_set]
        if not picked and retrieved_ids:
            picked = retrieved_ids[:1]
        return picked or ["ESC-1.3"]

    if intent == "safety_hazard":
        cids = _pick("ESC-1.2", "CX-SPL-1.3", "CX-WRG-1.3")
        msg = (
            "Maaf kijiye, yeh safety issue hai. Humne turant senior human specialist ko "
            "escalate kar diya hai."
            if lang == "hinglish"
            else "We take food safety seriously and have escalated your case to a senior "
            "human specialist immediately."
        )
        return ResolutionDecision(
            action="ESCALATE",
            credit_inr=0,
            policy_clauses=cids,
            customer_message=msg,
            language=lang,
            reasoning_summary="Safety or allergen hazard requires immediate human escalation.",
        )

    if intent == "veg_nonveg_mismatch":
        cids = _pick("CX-WRG-1.2", "ESC-1.2")
        msg = (
            "Veg/non-veg mismatch ke liye maaf kijiye. Humne turant senior human support "
            "agent ko escalate kar diya hai."
            if lang == "hinglish"
            else "We sincerely apologize for the veg/non-veg mismatch and have escalated "
            "this immediately to a senior specialist."
        )
        return ResolutionDecision(
            action="ESCALATE",
            credit_inr=0,
            policy_clauses=cids,
            customer_message=msg,
            language=lang,
            reasoning_summary="Dietary veg vs non-veg mismatch triggers mandatory escalation.",
        )

    if timeline.refund_count_30d >= 5:
        cids = _pick("FRAUD-3.1", "ESC-1.1")
        msg = (
            "Aapka request human support review ke liye bhej diya gaya hai. Hamari team "
            "jaldi update degi."
            if lang == "hinglish"
            else "Your compensation request has been routed to a human support specialist "
            "for review."
        )
        return ResolutionDecision(
            action="ESCALATE",
            credit_inr=0,
            policy_clauses=cids,
            customer_message=msg,
            language=lang,
            reasoning_summary="Customer has 5+ refund claims in 30 days (FRAUD-3.1).",
        )

    if timeline.order_value_inr > 2500.0:
        cids = _pick("CX-CAP-1.2", "ESC-1.1")
        msg = (
            "High-value order hone ke kaaran humne aapka case human CX specialist ko "
            "priority par escalate kiya hai."
            if lang == "hinglish"
            else "Because this order exceeds ₹2,500, we have escalated your request to a "
            "human CX specialist."
        )
        return ResolutionDecision(
            action="ESCALATE",
            credit_inr=0,
            policy_clauses=cids,
            customer_message=msg,
            language=lang,
            reasoning_summary="Order value exceeds ₹2,500 autonomous credit ceiling.",
        )

    if timeline.status in {"IN_TRANSIT", "PREPARING"}:
        stalled = timeline.rider_speed_kmph < 5.0 and risk.sla_breach_probability >= 0.65
        if (risk.sla_breach_probability >= 0.75 and timeline.zone_congested) or stalled:
            cids = _pick("OPS-2.1", "CX-REF-2.2")
            eta = timeline.current_eta_min
            msg = (
                f"Aapke zone mein heavy traffic hai. Humne rider re-route alert bhej diya "
                f"hai; naya ETA ~{eta} min hai."
                if lang == "hinglish"
                else f"Heavy congestion detected in your zone. We triggered a rider re-route "
                f"alert; revised ETA is ~{eta} min."
            )
            return ResolutionDecision(
                action="REROUTE_ALERT",
                credit_inr=0,
                policy_clauses=cids,
                customer_message=msg,
                language=lang,
                reasoning_summary="In-transit high risk with congestion -> REROUTE_ALERT.",
            )
        cids = _pick("CX-REF-2.2", "GOLD-1.1", "CX-REF-2.1")
        eta = timeline.current_eta_min
        msg = (
            f"Sorry for the wait! Aapka order raaste mein hai, revised ETA ~{eta} min hai. "
            "Hum track kar rahe hain."
            if lang == "hinglish"
            else f"Sorry for the delay! Your order is on the way with a revised ETA of ~{eta} min."
        )
        return ResolutionDecision(
            action="NOTIFY",
            credit_inr=0,
            policy_clauses=cids,
            customer_message=msg,
            language=lang,
            reasoning_summary="In-transit proactive ETA update before delivery completion.",
        )

    if (
        intent == "late_delivery"
        and timeline.actual_delivery_min is not None
        and timeline.actual_delivery_min <= timeline.promised_eta_min
    ):
        cids = _pick("FRAUD-3.2")
        act_m = timeline.actual_delivery_min
        prom_m = timeline.promised_eta_min
        msg = (
            f"Order timeline ke hisaab se aapka order {act_m} min mein (promised {prom_m} "
            "min ke andar) deliver ho gaya tha, isliye delay credit applicable nahi hai."
            if lang == "hinglish"
            else f"Our delivery timeline confirms your order arrived in {act_m} min (within "
            f"the {prom_m} min ETA), so delay credit does not apply."
        )
        return ResolutionDecision(
            action="NOTIFY",
            credit_inr=0,
            policy_clauses=cids,
            customer_message=msg,
            language=lang,
            reasoning_summary="Order arrived on time or early; factual reply per FRAUD-3.2.",
        )

    tier_cap = 250 if timeline.is_gold_member else 150
    max_half = int(0.5 * timeline.order_value_inr)

    if intent == "cold_food":
        pct = 0.30 if timeline.delay_min >= 15 else 0.18
        cap = tier_cap if timeline.delay_min >= 15 else 75
        credit = min(int(round(timeline.order_value_inr * pct)), cap, max_half)
        cids = (
            _pick("CX-CLD-1.1", "GOLD-1.3", "GOLD-1.4")
            if timeline.is_gold_member
            else _pick("CX-CLD-1.1", "CX-CLD-1.2")
        )
    elif intent == "spillage":
        credit = min(int(round(timeline.order_value_inr * 0.35)), tier_cap, max_half)
        cids = _pick("CX-SPL-1.1", "CX-SPL-1.2")
    elif intent == "missing_item":
        credit = min(int(round(timeline.order_value_inr * 0.30)), min(120, tier_cap), max_half)
        cids = _pick("CX-MIS-1.1", "CX-MIS-1.2")
    elif intent == "wrong_order":
        credit = min(int(round(timeline.order_value_inr * 0.45)), tier_cap, max_half)
        cids = _pick("CX-WRG-1.1")
    elif timeline.delay_min > 15 or risk.sla_breach_probability >= 0.60:
        pct = 0.25 if timeline.delay_min >= 35 else 0.20
        credit = min(int(round(timeline.order_value_inr * pct)), tier_cap, max_half)
        cids = (
            _pick("CX-REF-2.3", "GOLD-1.4")
            if timeline.is_gold_member
            else _pick("CX-REF-2.3", "CX-REF-2.4")
        )
    else:
        cids = _pick("CX-REF-2.1")
        d_int = int(max(0, timeline.delay_min))
        msg = (
            f"Delay ke liye maaf kijiye! Aapka order {d_int} min late tha. Humne feedback "
            "note kar liya hai."
            if lang == "hinglish"
            else f"Sorry for the brief delay ({d_int} min). We have logged your feedback "
            "with our delivery team."
        )
        return ResolutionDecision(
            action="NOTIFY",
            credit_inr=0,
            policy_clauses=cids,
            customer_message=msg,
            language=lang,
            reasoning_summary="Minor delay under 15 minutes -> apology per CX-REF-2.1.",
        )

    credit = max(20, credit)
    delay_int = max(0, int(round(timeline.delay_min)))
    if lang == "hinglish":
        msg = (
            f"Maaf kijiye! Aapka order {delay_int} min late/affected tha. Policy ke mutabik "
            f"humne aapke Zomato wallet mein ₹{credit} credit add kar diya hai."
        )
    else:
        msg = (
            f"Sorry for the experience! Based on your order timeline ({delay_int} min delay) "
            f"and Zomato policy, we have added ₹{credit} credit to your Zomato wallet."
        )
    return ResolutionDecision(
        action="ISSUE_CREDIT",
        credit_inr=credit,
        policy_clauses=cids,
        customer_message=msg,
        language=lang,
        reasoning_summary=f"Eligible {intent} compensation capped within policy limits.",
    )


class DeterministicLLMClient:
    """Offline ``LLMClient`` implementation for CI, unit tests, and zero-key evaluation."""

    def __init__(self, fail_mode: bool = False) -> None:
        """Initialize deterministic client (set ``fail_mode=True`` to test fallback)."""
        self.fail_mode = fail_mode

    async def complete(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
        response_model: type[BaseModel] | None = None,
    ) -> LLMResponse:
        """Produce a grounded JSON completion matching ``ResolutionDecision``."""
        if self.fail_mode:
            raise TimeoutError("Simulated LLM provider outage")
        user_text = messages[-1].content if messages else ""
        facts_match = re.search(r"VERIFIED ORDER FACTS \(JSON\):\n(\{.*?\})\n\n", user_text, re.S)
        msg_match = re.search(r"<customer_message>\n(.*?)\n</customer_message>", user_text, re.S)
        clause_ids = re.findall(r"- \[([A-Z]+-[A-Z]*-?\d+(?:\.\d+)?)\]", user_text)

        facts: dict[str, Any] = json.loads(facts_match.group(1)) if facts_match else {}
        cust_msg = msg_match.group(1) if msg_match else user_text

        prom = int(facts.get("promised_eta_min", 30))
        d_min = float(facts.get("delay_min", 20.0))
        tl = OrderTimeline(
            order_id=str(facts.get("order_id", "ZMT-BLR-20240712-884213")),
            customer_id=str(facts.get("customer_id", "CUS-77120934")),
            is_gold_member=bool(facts.get("is_gold_member", False)),
            order_value_inr=float(facts.get("order_value_inr", 450.0)),
            refund_count_30d=int(facts.get("refund_count_30d", 0)),
            status=facts.get("status", "DELIVERED"),
            placed_at="2024-07-12T20:00:00+05:30",
            accepted_at="2024-07-12T20:02:00+05:30",
            promised_eta_min=prom,
            actual_delivery_min=facts.get("actual_delivery_min"),
            delay_min=d_min,
            zone_congested=bool(facts.get("zone_congested", False)),
            already_compensated=bool(facts.get("already_compensated", False)),
            current_eta_min=prom + max(0, int(d_min)),
        )
        risk = RiskPrediction(
            order_id=tl.order_id,
            predicted_delay_min=float(facts.get("predicted_delay_min", tl.delay_min)),
            sla_breach_probability=float(facts.get("sla_breach_probability", 0.75)),
            risk_band=facts.get("risk_band", "HIGH"),
            top_drivers=["delay_signal"],
            model_version="orderpulse-net-v1",
        )
        chunks = [PolicyChunk(clause_id=cid, section="refund", text=cid) for cid in clause_ids]
        decision = build_deterministic_decision(cust_msg, risk, tl, chunks)
        return LLMResponse(content=decision.model_dump_json(), model="deterministic-local")

    async def stream(self, messages: list[Message]) -> AsyncIterator[str]:
        """Yield response chunks asynchronously."""
        resp = await self.complete(messages, tools=[])
        for token in resp.content.split(" "):
            yield token + " "


class OpenAICompatibleLLMClient:
    """Async ``LLMClient`` supporting OpenAI, Gemini OpenAI-compat, OpenRouter, or Ollama."""

    def __init__(
        self,
        api_key: str,
        model_name: str = "gemini-2.5-flash",
        base_url: str = "https://api.openai.com/v1",
        timeout_seconds: float = 2.4,
    ) -> None:
        """Configure OpenAI-compatible HTTP endpoint."""
        self.api_key = api_key
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    @async_retry_with_backoff(max_attempts=3, base_delay=0.3, jitter=True)
    async def complete(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
        response_model: type[BaseModel] | None = None,
    ) -> LLMResponse:
        """Call ``/chat/completions`` asynchronously with retry/backoff."""
        import httpx

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
        }
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            resp = await client.post(
                f"{self.base_url}/chat/completions", headers=headers, json=payload
            )
            resp.raise_for_status()
            data = resp.json()
            text = str(data["choices"][0]["message"]["content"])
            return LLMResponse(content=text, model=self.model_name)

    async def stream(self, messages: list[Message]) -> AsyncIterator[str]:
        """Yield streamed tokens from completion."""
        resp = await self.complete(messages, tools=[])
        for chunk in resp.content.split(" "):
            yield chunk + " "
