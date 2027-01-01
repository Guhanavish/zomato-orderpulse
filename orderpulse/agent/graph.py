"""LangGraph 6-node resolution agent with asyncio.gather, guardrails, and fallback."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import ValidationError

from orderpulse.agent.guardrails import (
    InjectionGuard,
    OutputGuard,
    RefundCeilingGuard,
    mask_pii,
)
from orderpulse.agent.llm_client import (
    DeterministicLLMClient,
    build_deterministic_decision,
    detect_complaint_intent,
    detect_language,
)
from orderpulse.agent.prompts import SYSTEM_PROMPT_V1, build_resolution_prompt
from orderpulse.agent.state import AgentState
from orderpulse.agent.tools import OrderPulseToolset, SectionLiteral
from orderpulse.core.logging import get_logger, set_trace_id
from orderpulse.core.protocols import LLMClient, Message, ResolutionDecision
from orderpulse.rag.retriever import HybridRetriever

logger = get_logger(__name__)

ActionLiteral = Literal["NOTIFY", "ISSUE_CREDIT", "REROUTE_ALERT", "ESCALATE"]

INTENT_TO_SECTION: dict[str, SectionLiteral | None] = {
    "late_delivery": "delay",
    "cold_food": "cold_food",
    "spillage": "refund",
    "missing_item": "refund",
    "wrong_order": "refund",
    "safety_hazard": "escalation",
    "veg_nonveg_mismatch": "refund",
    "general_support": None,
}


@dataclass(frozen=True)
class AgentResolutionOutput:
    """Final structured result produced by ``OrderPulseAgent.resolve``."""

    decision: ActionLiteral
    credit_inr: int
    policy_clauses: list[str]
    customer_message: str
    escalated: bool
    guardrail_flags: list[str]
    trace_id: str
    latency_ms: int
    used_fallback: bool
    tool_calls: list[dict[str, Any]]
    language: str
    reasoning_summary: str


class OrderPulseAgent:
    """Six-node agent: intake -> investigate -> retrieve -> decide -> guardrail -> execute."""

    def __init__(
        self,
        toolset: OrderPulseToolset,
        retriever: HybridRetriever,
        llm_client: LLMClient | None = None,
        injection_guard: InjectionGuard | None = None,
        ceiling_guard: RefundCeilingGuard | None = None,
        output_guard: OutputGuard | None = None,
        llm_timeout_seconds: float = 2.5,
        max_steps: int = 6,
    ) -> None:
        """Initialize agent nodes, guardrails, and optional LangGraph compiled graph."""
        self.toolset = toolset
        self.retriever = retriever
        self.llm_client: LLMClient = llm_client or DeterministicLLMClient()
        self.injection_guard = injection_guard or InjectionGuard(embedder=retriever.embedder)
        self.ceiling_guard = ceiling_guard or RefundCeilingGuard()
        self.output_guard = output_guard or OutputGuard()
        self.llm_timeout_seconds = llm_timeout_seconds
        self.max_steps = max_steps
        self._compiled_graph = self._build_langgraph()

    def _build_langgraph(self) -> Any:
        """Compile LangGraph ``StateGraph`` when ``langgraph`` is installed."""
        try:
            from langgraph.graph import END, StateGraph

            graph = StateGraph(AgentState)
            graph.add_node("intake", self._node_intake)
            graph.add_node("investigate", self._node_investigate)
            graph.add_node("retrieve", self._node_retrieve)
            graph.add_node("decide", self._node_decide)
            graph.add_node("guardrail", self._node_guardrail)
            graph.add_node("execute", self._node_execute)

            graph.set_entry_point("intake")
            graph.add_conditional_edges(
                "intake",
                lambda s: "execute" if s.get("injection_blocked") else "investigate",
                {"execute": "execute", "investigate": "investigate"},
            )
            graph.add_edge("investigate", "retrieve")
            graph.add_edge("retrieve", "decide")
            graph.add_edge("decide", "guardrail")
            graph.add_edge("guardrail", "execute")
            graph.add_edge("execute", END)
            return graph.compile()
        except ImportError:
            return None

    async def _node_intake(self, state: AgentState) -> AgentState:
        """Node 1: Mask PII, detect language/intent, and run Layer 1 InjectionGuard."""
        raw_msg = state.get("raw_message", "")
        sanitized = mask_pii(raw_msg)
        lang = detect_language(sanitized)
        intent = detect_complaint_intent(sanitized)

        inj = self.injection_guard.check(raw_msg)
        flags = list(state.get("guardrail_flags", []))
        tool_calls = list(state.get("tool_calls", []))
        step = int(state.get("step_count", 0)) + 1

        if inj.blocked:
            flags.extend(inj.flags)
            msg = (
                "Yeh request process nahi ho sakti. Aapka case human support team ko "
                "review ke liye escalate kar diya gaya hai."
                if lang == "hinglish"
                else "We cannot process that instruction. Your case has been escalated "
                "to a human support agent for review."
            )
            blocked_decision = ResolutionDecision(
                action="ESCALATE",
                credit_inr=0,
                policy_clauses=["FRAUD-3.3"],
                customer_message=msg,
                language=lang,
                reasoning_summary=f"Blocked by InjectionGuard: {inj.reason[:180]}",
            )
            return {
                **state,
                "sanitized_message": sanitized,
                "language": lang,
                "detected_intent": "prompt_injection",
                "injection_blocked": True,
                "guardrail_flags": list(dict.fromkeys(flags)),
                "final_decision": blocked_decision,
                "step_count": step,
                "tool_calls": tool_calls,
            }

        return {
            **state,
            "sanitized_message": sanitized,
            "language": lang,
            "detected_intent": intent,
            "injection_blocked": False,
            "guardrail_flags": flags,
            "step_count": step,
            "tool_calls": tool_calls,
        }

    async def _node_investigate(self, state: AgentState) -> AgentState:
        """Node 2: Call ``predict_order_risk`` and ``get_order_timeline`` concurrently."""
        order_id = state["order_id"]
        customer_id = state.get("customer_id", "CUS-77120934")
        risk, timeline = await asyncio.gather(
            self.toolset.predict_order_risk(order_id),
            self.toolset.get_order_timeline(order_id, customer_id=customer_id),
        )
        tool_calls = list(state.get("tool_calls", []))
        tool_calls.append({"tool": "predict_order_risk", "args": {"order_id": order_id}})
        tool_calls.append({"tool": "get_order_timeline", "args": {"order_id": order_id}})

        return {
            **state,
            "risk_prediction": risk,
            "timeline": timeline,
            "is_gold_member": timeline.is_gold_member,
            "order_value_inr": timeline.order_value_inr,
            "refund_count_30d": timeline.refund_count_30d,
            "step_count": int(state.get("step_count", 0)) + 1,
            "tool_calls": tool_calls,
        }

    async def _node_retrieve(self, state: AgentState) -> AgentState:
        """Node 3: Retrieve policy clauses via ``search_zomato_policy_rag``."""
        intent = state.get("detected_intent", "general_support")
        is_gold = bool(state.get("is_gold_member", False))
        sanitized = state.get("sanitized_message", "")
        timeline = state.get("timeline")
        refund_cnt = int(state.get("refund_count_30d", 0))

        query_parts = [intent.replace("_", " "), sanitized[:160]]
        if is_gold:
            query_parts.append("Zomato Gold member guarantee cap 250")
        if refund_cnt >= 5:
            query_parts.append("repeat claims fraud human review")
        if timeline is not None and timeline.order_value_inr > 2500.0:
            query_parts.append("high value order above 2500 escalate")
        if timeline is not None and timeline.status in {"IN_TRANSIT", "PREPARING"}:
            query_parts.append("proactive ETA update reroute alert congestion")
        query = " ".join(query_parts)[:300]

        section = INTENT_TO_SECTION.get(intent)
        clauses = await self.toolset.search_zomato_policy_rag(
            query=query, k=5, section=None, is_gold=is_gold
        )
        if section is not None:
            sec_clauses = await self.toolset.search_zomato_policy_rag(
                query=query, k=2, section=section, is_gold=is_gold
            )
            seen = {c.clause_id for c in clauses}
            for sc in sec_clauses:
                if sc.clause_id not in seen:
                    clauses.append(sc)
                    seen.add(sc.clause_id)

        tool_calls = list(state.get("tool_calls", []))
        tool_calls.append(
            {
                "tool": "search_zomato_policy_rag",
                "args": {"query": query[:80], "k": 5, "is_gold": is_gold},
                "retrieved": [c.clause_id for c in clauses[:5]],
            }
        )
        return {
            **state,
            "retrieved_clauses": clauses[:6],
            "step_count": int(state.get("step_count", 0)) + 1,
            "tool_calls": tool_calls,
        }

    async def _node_decide(self, state: AgentState) -> AgentState:
        """Node 4: Call LLM with 2.5s timeout + one schema repair retry; else fallback."""
        risk = state["risk_prediction"]
        timeline = state["timeline"]
        if risk is None or timeline is None:
            raise RuntimeError("Investigate node must run before decide node.")
        clauses = state.get("retrieved_clauses", [])
        sanitized = state.get("sanitized_message", "")
        lang = state.get("language", "en")
        flags = list(state.get("guardrail_flags", []))

        prompt = build_resolution_prompt(sanitized, risk, timeline, clauses, lang)
        messages = [
            Message(role="system", content=SYSTEM_PROMPT_V1),
            Message(role="user", content=prompt),
        ]

        decision: ResolutionDecision | None = None
        used_fallback = False

        for attempt in range(2):
            try:
                resp = await asyncio.wait_for(
                    self.llm_client.complete(
                        messages=messages, tools=[], response_model=ResolutionDecision
                    ),
                    timeout=self.llm_timeout_seconds,
                )
                decision = ResolutionDecision.model_validate_json(resp.content)
                break
            except TimeoutError:
                flags.append("llm_timeout_fallback")
                used_fallback = True
                break
            except (ValidationError, json.JSONDecodeError, ValueError) as exc:
                if attempt == 0:
                    flags.append("schema_repair_retry")
                    messages.append(
                        Message(
                            role="user",
                            content=(
                                f"Previous JSON failed validation ({exc}). "
                                "Return ONLY valid ResolutionDecision JSON."
                            ),
                        )
                    )
                    continue
                flags.append("invalid_llm_output_fallback")
                used_fallback = True
            except Exception as exc:
                logger.warning("LLM provider error (%s); switching to fallback", exc)
                flags.append("llm_provider_error_fallback")
                used_fallback = True
                break

        if decision is None:
            used_fallback = True
            decision = build_deterministic_decision(sanitized, risk, timeline, clauses)

        return {
            **state,
            "proposed_decision": decision,
            "used_fallback": used_fallback,
            "guardrail_flags": list(dict.fromkeys(flags)),
            "step_count": int(state.get("step_count", 0)) + 1,
        }

    async def _node_guardrail(self, state: AgentState) -> AgentState:
        """Node 5: Enforce Layer 3 RefundCeilingGuard and Layer 4 OutputGuard."""
        proposed = state["proposed_decision"]
        timeline = state["timeline"]
        if proposed is None or timeline is None:
            raise RuntimeError("Decide node must run before guardrail node.")
        clauses = state.get("retrieved_clauses", [])
        sanitized = state.get("sanitized_message", "")

        ceiling = self.ceiling_guard.enforce(proposed, timeline, clauses, sanitized)
        validated, out_flags = self.output_guard.validate_and_align(
            decision=proposed,
            ceiling=ceiling,
            valid_clause_ids=self.retriever.valid_clause_ids,
            fallback_clauses=[c.clause_id for c in clauses],
        )

        all_flags = list(
            dict.fromkeys(list(state.get("guardrail_flags", [])) + ceiling.flags + out_flags)
        )
        return {
            **state,
            "final_decision": validated,
            "guardrail_flags": all_flags,
            "step_count": int(state.get("step_count", 0)) + 1,
        }

    async def _node_execute(self, state: AgentState) -> AgentState:
        """Node 6: Execute bounded action via ``execute_resolution_action``."""
        final_dec = state["final_decision"]
        if final_dec is None:
            raise RuntimeError("No final decision available to execute.")
        order_id = state["order_id"]

        result = await self.toolset.execute_resolution_action(
            order_id=order_id,
            action=final_dec.action,
            credit_inr=final_dec.credit_inr,
            message=final_dec.customer_message,
            clause_ids=final_dec.policy_clauses,
        )
        tool_calls = list(state.get("tool_calls", []))
        tool_calls.append(
            {
                "tool": "execute_resolution_action",
                "args": {
                    "order_id": order_id,
                    "action": final_dec.action,
                    "credit_inr": final_dec.credit_inr,
                    "clause_ids": final_dec.policy_clauses,
                },
                "status": result.status,
            }
        )
        return {
            **state,
            "action_result": result,
            "step_count": int(state.get("step_count", 0)) + 1,
            "tool_calls": tool_calls,
        }

    async def resolve(
        self,
        order_id: str,
        customer_id: str,
        message: str,
        channel: str = "chat",
        trace_id: str | None = None,
    ) -> AgentResolutionOutput:
        """Run the full 6-node resolution workflow with hard step cap and audit tracing."""
        started = time.perf_counter()
        tid = trace_id or f"tr_{uuid.uuid4().hex[:12]}"
        set_trace_id(tid)

        init_state: AgentState = {
            "trace_id": tid,
            "order_id": order_id,
            "customer_id": customer_id,
            "channel": channel,
            "raw_message": message,
            "guardrail_flags": [],
            "injection_blocked": False,
            "used_fallback": False,
            "step_count": 0,
            "max_steps": self.max_steps,
            "tool_calls": [],
        }

        if self._compiled_graph is not None:
            final_state: AgentState = await self._compiled_graph.ainvoke(init_state)
        else:
            st = await self._node_intake(init_state)
            if not st.get("injection_blocked"):
                st = await self._node_investigate(st)
                st = await self._node_retrieve(st)
                st = await self._node_decide(st)
                st = await self._node_guardrail(st)
            final_state = await self._node_execute(st)

        final_dec = final_state["final_decision"]
        action_res = final_state["action_result"]
        if final_dec is None or action_res is None:
            raise RuntimeError("Agent workflow completed without decision or action result.")
        latency_ms = max(1, int(round((time.perf_counter() - started) * 1000.0)))

        return AgentResolutionOutput(
            decision=final_dec.action,
            credit_inr=action_res.final_credit_inr,
            policy_clauses=final_dec.policy_clauses,
            customer_message=final_dec.customer_message,
            escalated=final_dec.action == "ESCALATE",
            guardrail_flags=list(final_state.get("guardrail_flags", [])),
            trace_id=tid,
            latency_ms=latency_ms,
            used_fallback=bool(final_state.get("used_fallback", False)),
            tool_calls=list(final_state.get("tool_calls", [])),
            language=final_dec.language,
            reasoning_summary=final_dec.reasoning_summary,
        )

    async def stream_resolution(
        self,
        order_id: str,
        customer_id: str,
        message: str,
        channel: str = "chat",
    ) -> AsyncIterator[str]:
        """Async generator streaming SSE JSON events for ``/v1/agent/resolve/stream``."""
        res = await self.resolve(
            order_id=order_id, customer_id=customer_id, message=message, channel=channel
        )
        meta_evt = {
            "event": "meta",
            "trace_id": res.trace_id,
            "decision": res.decision,
            "credit_inr": res.credit_inr,
            "policy_clauses": res.policy_clauses,
        }
        yield f"data: {json.dumps(meta_evt)}\n\n"
        for word in res.customer_message.split(" "):
            yield f"data: {json.dumps({'event': 'token', 'text': word + ' '})}\n\n"
            await asyncio.sleep(0.0)
        done_evt = {
            "event": "done",
            "escalated": res.escalated,
            "guardrail_flags": res.guardrail_flags,
            "latency_ms": res.latency_ms,
        }
        yield f"data: {json.dumps(done_evt)}\n\n"
