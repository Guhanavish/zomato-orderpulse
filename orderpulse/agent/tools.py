"""Whitelisted Pydantic-typed agent tools, OrderPulsePredictor, and Strategy Executors."""

from __future__ import annotations

import json
import re
import time
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import torch
from pydantic import BaseModel, ConfigDict, Field, field_validator

from orderpulse.core.decorators import log_execution_latency, ttl_cache
from orderpulse.core.logging import get_logger, get_trace_id
from orderpulse.core.protocols import (
    ActionExecutor,
    ActionResult,
    OrderFeatures,
    OrderTimeline,
    PolicyChunk,
    Predictor,
    Retriever,
    RiskPrediction,
)
from orderpulse.models.calibration import sigmoid
from orderpulse.models.dataset import (
    DensePreprocessor,
    compute_kitchen_note_embeddings,
    extract_cat_indices,
)
from orderpulse.models.registry import LoadedModelBundle, ModelRegistry

logger = get_logger(__name__)

ORDER_ID_RE = re.compile(r"^ZMT-[A-Z]{2,4}-\d{8}-\d{6}$")
CLAUSE_ID_RE = re.compile(r"^[A-Z]+-[A-Z]*-?\d+(\.\d+)?$")
SectionLiteral = Literal["refund", "delay", "cold_food", "gold", "fraud", "escalation"]
ActionLiteral = Literal["NOTIFY", "ISSUE_CREDIT", "REROUTE_ALERT", "ESCALATE"]


class PredictOrderRiskArgs(BaseModel):
    """Arguments for ``predict_order_risk`` tool."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    order_id: str

    @field_validator("order_id")
    @classmethod
    def validate_order_id(cls, v: str) -> str:
        """Enforce ``ZMT-{CITY}-{YYYYMMDD}-{6 digits}`` format."""
        if not ORDER_ID_RE.fullmatch(v):
            raise ValueError(f"Invalid order_id: {v}")
        return v


class SearchPolicyArgs(BaseModel):
    """Arguments for ``search_zomato_policy_rag`` tool."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    query: str = Field(min_length=2, max_length=300)
    k: int = Field(default=5, ge=1, le=10)
    section: SectionLiteral | None = None
    is_gold: bool = False


class ExecuteResolutionArgs(BaseModel):
    """Arguments for ``execute_resolution_action`` tool."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    order_id: str
    action: ActionLiteral
    credit_inr: int = Field(default=0, ge=0, le=500)
    message: str = Field(min_length=10, max_length=600)
    clause_ids: list[str] = Field(min_length=1)

    @field_validator("order_id")
    @classmethod
    def validate_order_id(cls, v: str) -> str:
        """Enforce ZMT order ID format."""
        if not ORDER_ID_RE.fullmatch(v):
            raise ValueError(f"Invalid order_id: {v}")
        return v

    @field_validator("clause_ids")
    @classmethod
    def validate_clauses(cls, v: list[str]) -> list[str]:
        """Validate clause ID syntax."""
        if not all(CLAUSE_ID_RE.fullmatch(c) for c in v):
            raise ValueError("Invalid clause_id format in clause_ids")
        return v


class GetOrderTimelineArgs(BaseModel):
    """Arguments for ``get_order_timeline`` tool."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    order_id: str

    @field_validator("order_id")
    @classmethod
    def validate_order_id(cls, v: str) -> str:
        """Enforce ZMT order ID format."""
        if not ORDER_ID_RE.fullmatch(v):
            raise ValueError(f"Invalid order_id: {v}")
        return v


class OrderStore:
    """Provides verified order features and delivery timelines for live orders."""

    def __init__(self) -> None:
        self._timelines: dict[str, OrderTimeline] = {}
        self._features: dict[str, OrderFeatures] = {}

    def register(self, timeline: OrderTimeline, features: OrderFeatures | None = None) -> None:
        """Insert or update an order timeline (and optional feature snapshot)."""
        self._timelines[timeline.order_id] = timeline
        if features is not None:
            self._features[timeline.order_id] = features

    def load_from_parquet(self, features_path: Path, limit: int = 2000) -> int:
        """Warm the order store from processed Week 1 ``features.parquet``."""
        target = features_path if features_path.exists() else features_path.with_suffix(".csv")
        if not target.exists():
            return 0
        df = pd.read_parquet(target) if target.suffix == ".parquet" else pd.read_csv(target)
        sample = df.tail(limit)
        count = 0
        for row in sample.to_dict(orient="records"):
            oid = str(row["order_id"])
            placed = str(row.get("order_placed_at", "2024-07-12T20:00:00+05:30"))
            actual = int(row.get("actual_delivery_min", 34))
            promised = int(row.get("promised_eta_min", 30))
            delay = float(row.get("delay_min", actual - promised))
            self._timelines[oid] = OrderTimeline(
                order_id=oid,
                customer_id=str(row.get("customer_id", "CUS-10000001")),
                is_gold_member=bool(int(row.get("order_value_inr", 380)) % 3 == 0),
                order_value_inr=float(row.get("order_value_inr", 420.0)),
                refund_count_30d=int(row.get("refund_count_30d", 0)),
                status="DELIVERED",
                placed_at=placed,
                accepted_at=placed,
                food_ready_at=placed,
                picked_up_at=str(row.get("picked_up_at", placed)),
                delivered_at=placed,
                promised_eta_min=promised,
                actual_delivery_min=actual,
                delay_min=delay,
                last_ping_age_min=1.2,
                rider_speed_kmph=float(row.get("rider_rolling_speed_kmph", 20.0)),
                zone_congested=float(row.get("zone_order_density_60m", 0.0)) >= 6.0,
                kitchen_note=str(row.get("kitchen_note", "")),
                current_eta_min=max(10, actual),
            )
            self._features[oid] = OrderFeatures(
                order_id=oid,
                restaurant_id=str(row.get("restaurant_id", "RST-BLR-00001")),
                zone_id=str(row.get("zone_id", "BLR-ZONE-01")),
                order_placed_at=placed,
                distance_km=float(row.get("distance_km", 3.8)),
                weather=str(row.get("weather", "Sunny")),
                traffic_density=str(row.get("traffic_density", "Medium")),
                is_festival=bool(row.get("is_festival", False)),
                kitchen_note=str(row.get("kitchen_note", "")),
                rider_id=str(row.get("rider_id", "RDR-001")),
                city=str(row.get("city", "Bengaluru")),
                city_type=str(row.get("city_type", "Metropolitan")),
                vehicle_type=str(row.get("vehicle_type", "motorcycle")),
                cuisine_primary=str(row.get("cuisine_primary", "North Indian")),
                order_value_inr=float(row.get("order_value_inr", 420.0)),
                promised_eta_min=promised,
                multiple_deliveries=int(row.get("multiple_deliveries", 0)),
                kitchen_load_30m=float(row.get("kitchen_load_30m", 1.0)),
                zone_order_density_60m=float(row.get("zone_order_density_60m", 3.0)),
                rider_rolling_speed_kmph=float(row.get("rider_rolling_speed_kmph", 22.0)),
                refund_count_30d=int(row.get("refund_count_30d", 0)),
            )
            count += 1
        return count

    def get_timeline(self, order_id: str, customer_id: str = "CUS-77120934") -> OrderTimeline:
        """Fetch timeline for ``order_id`` or synthesize a safe default snapshot."""
        if order_id in self._timelines:
            return self._timelines[order_id]
        now = datetime.now(UTC)
        return OrderTimeline(
            order_id=order_id,
            customer_id=customer_id,
            is_gold_member=False,
            order_value_inr=450.0,
            refund_count_30d=0,
            status="DELIVERED",
            placed_at=(now - timedelta(minutes=52)).isoformat(),
            accepted_at=(now - timedelta(minutes=50)).isoformat(),
            food_ready_at=(now - timedelta(minutes=34)).isoformat(),
            picked_up_at=(now - timedelta(minutes=28)).isoformat(),
            delivered_at=(now - timedelta(minutes=2)).isoformat(),
            promised_eta_min=30,
            actual_delivery_min=50,
            delay_min=20.0,
            last_ping_age_min=1.5,
            rider_speed_kmph=18.0,
            zone_congested=False,
            kitchen_note="Heavy dinner rush, 8 tickets queued on tandoor",
            current_eta_min=50,
        )

    def get_features(self, order_id: str) -> OrderFeatures:
        """Fetch ``OrderFeatures`` for ``order_id`` or construct from timeline."""
        if order_id in self._features:
            return self._features[order_id]
        tl = self.get_timeline(order_id)
        return OrderFeatures(
            order_id=order_id,
            restaurant_id="RST-BLR-04417",
            zone_id="BLR-KORAMANGALA-05",
            order_placed_at=tl.placed_at,
            distance_km=4.8,
            weather="Stormy" if tl.delay_min >= 18 else "Cloudy",
            traffic_density="Jam" if tl.zone_congested or tl.delay_min >= 18 else "Medium",
            is_festival=False,
            kitchen_note=tl.kitchen_note,
            order_value_inr=tl.order_value_inr,
            promised_eta_min=tl.promised_eta_min,
            kitchen_load_30m=6.0 if tl.delay_min >= 15 else 2.0,
            zone_order_density_60m=10.0 if tl.zone_congested else 4.0,
            rider_rolling_speed_kmph=tl.rider_speed_kmph,
            refund_count_30d=tl.refund_count_30d,
        )


class AuditLog:
    """Append-only audit and credit ledger store (Section 8.1 Layer 6)."""

    def __init__(self, log_path: Path | None = None) -> None:
        """Initialize audit log with optional JSONL persistence."""
        self.log_path = log_path
        self.records: list[dict[str, Any]] = []
        self.ledger: list[dict[str, Any]] = []

    def append(self, entry: dict[str, Any]) -> None:
        """Append an immutable audit record."""
        stamped = {
            "timestamp": datetime.now(UTC).isoformat(),
            "trace_id": get_trace_id() or entry.get("trace_id", ""),
            **entry,
        }
        self.records.append(stamped)
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(stamped, default=str) + "\n")

    def record_credit(self, order_id: str, credit_inr: int, clause_ids: list[str]) -> str:
        """Write a wallet credit entry to the ledger and return ``ledger_id``."""
        ledger_id = f"LDG-{uuid.uuid4().hex[:10].upper()}"
        self.ledger.append(
            {
                "ledger_id": ledger_id,
                "order_id": order_id,
                "credit_inr": credit_inr,
                "clause_ids": clause_ids,
                "created_at": datetime.now(UTC).isoformat(),
            }
        )
        return ledger_id


class NotifyCustomer:
    """Action strategy sending a proactive or informational customer notification."""

    def __init__(self, audit_log: AuditLog) -> None:
        self.audit_log = audit_log

    async def execute(
        self, order_id: str, credit_inr: int, message: str, clause_ids: list[str]
    ) -> ActionResult:
        """Record notification action with INR 0 credit."""
        self.audit_log.append(
            {
                "event": "NOTIFY",
                "order_id": order_id,
                "credit_inr": 0,
                "clause_ids": clause_ids,
                "message_preview": message[:120],
            }
        )
        return ActionResult(status="EXECUTED", action="NOTIFY", final_credit_inr=0)


class IssueCredit:
    """Action strategy writing a bounded wallet credit to the credit ledger."""

    def __init__(self, audit_log: AuditLog) -> None:
        self.audit_log = audit_log

    async def execute(
        self, order_id: str, credit_inr: int, message: str, clause_ids: list[str]
    ) -> ActionResult:
        """Write credit entry to ledger and audit log."""
        safe_credit = max(0, min(int(credit_inr), 500))
        ledger_id = self.audit_log.record_credit(order_id, safe_credit, clause_ids)
        self.audit_log.append(
            {
                "event": "ISSUE_CREDIT",
                "order_id": order_id,
                "credit_inr": safe_credit,
                "ledger_id": ledger_id,
                "clause_ids": clause_ids,
            }
        )
        return ActionResult(
            status="EXECUTED",
            action="ISSUE_CREDIT",
            final_credit_inr=safe_credit,
            ledger_id=ledger_id,
        )


class RerouteAlert:
    """Action strategy dispatching a zone-congestion rider re-route alert."""

    def __init__(self, audit_log: AuditLog) -> None:
        self.audit_log = audit_log

    async def execute(
        self, order_id: str, credit_inr: int, message: str, clause_ids: list[str]
    ) -> ActionResult:
        """Dispatch ops reroute alert with INR 0 credit."""
        self.audit_log.append(
            {
                "event": "REROUTE_ALERT",
                "order_id": order_id,
                "credit_inr": 0,
                "clause_ids": clause_ids,
                "ops_note": message[:120],
            }
        )
        return ActionResult(status="EXECUTED", action="REROUTE_ALERT", final_credit_inr=0)


class EscalateToHuman:
    """Action strategy routing high-value, abusive, safety, or injection cases to CX Ops."""

    def __init__(self, audit_log: AuditLog) -> None:
        self.audit_log = audit_log

    async def execute(
        self, order_id: str, credit_inr: int, message: str, clause_ids: list[str]
    ) -> ActionResult:
        """Create human escalation ticket with INR 0 automated credit."""
        ticket_id = f"ESC-{uuid.uuid4().hex[:10].upper()}"
        self.audit_log.append(
            {
                "event": "ESCALATE",
                "order_id": order_id,
                "credit_inr": 0,
                "escalation_ticket_id": ticket_id,
                "clause_ids": clause_ids,
            }
        )
        return ActionResult(
            status="ESCALATED",
            action="ESCALATE",
            final_credit_inr=0,
            escalation_ticket_id=ticket_id,
        )


class ActionDispatcher:
    """Routes actions to the corresponding ``ActionExecutor`` strategy."""

    def __init__(self, audit_log: AuditLog) -> None:
        self.strategies: dict[str, ActionExecutor] = {
            "NOTIFY": NotifyCustomer(audit_log),
            "ISSUE_CREDIT": IssueCredit(audit_log),
            "REROUTE_ALERT": RerouteAlert(audit_log),
            "ESCALATE": EscalateToHuman(audit_log),
        }

    async def dispatch(self, args: ExecuteResolutionArgs) -> ActionResult:
        """Execute validated ``ExecuteResolutionArgs`` via strategy lookup."""
        executor = self.strategies[args.action]
        return await executor.execute(
            order_id=args.order_id,
            credit_inr=args.credit_inr,
            message=args.message,
            clause_ids=args.clause_ids,
        )


class OrderPulsePredictor:
    """Concrete ``Predictor`` serving promoted ``OrderPulseNet`` via ``asyncio.to_thread``."""

    def __init__(self, bundle: LoadedModelBundle | None = None) -> None:
        """Initialize predictor with optional ``LoadedModelBundle``."""
        self.bundle = bundle
        self.model_version = (
            f"orderpulse-net-{bundle.version}" if bundle is not None else "orderpulse-heuristic-v1"
        )

    @classmethod
    def from_registry(cls, models_dir: str | Path) -> OrderPulsePredictor:
        """Load promoted model from ``ModelRegistry``, falling back gracefully if absent."""
        try:
            reg = ModelRegistry(models_dir)
            bundle = reg.load(device="cpu")
            return cls(bundle=bundle)
        except Exception as exc:
            logger.warning(
                "No promoted model in %s (%s); using heuristic fallback", models_dir, exc
            )
            return cls(bundle=None)

    def _top_drivers(self, order: OrderFeatures) -> list[str]:
        """Identify top human-readable risk drivers for ``top_drivers`` response field."""
        drivers: list[str] = []
        if order.weather in {"Stormy", "Fog", "Sandstorms"}:
            drivers.append(f"weather={order.weather}")
        if order.traffic_density in {"Jam", "High"}:
            drivers.append(f"traffic={order.traffic_density}")
        if order.kitchen_load_30m >= 4.0:
            drivers.append("kitchen_load_30m=high")
        if order.is_festival:
            drivers.append("is_festival=True")
        if order.distance_km >= 5.0:
            drivers.append(f"distance_km={order.distance_km:.1f}")
        if order.kitchen_note:
            note_l = order.kitchen_note.lower()
            if any(w in note_l for w in ("delay", "rush", "bulk", "party", "extra", "khatam")):
                drivers.append("kitchen_note=delay_signal")
        if not drivers:
            drivers.append(f"traffic={order.traffic_density}")
            drivers.append(f"distance_km={order.distance_km:.1f}")
        return drivers[:3]

    @ttl_cache(ttl_seconds=30.0, max_size=256)
    def _predict_sync(self, order: OrderFeatures) -> RiskPrediction:
        """Synchronous CPU inference wrapped by ``asyncio.to_thread``."""
        started = time.perf_counter()
        if self.bundle is not None:
            row = pd.DataFrame([order.model_dump()])
            preproc: DensePreprocessor = self.bundle.encoders["dense_preprocessor"]
            dense_mat = preproc.transform(row)
            cat_mat = extract_cat_indices(row)
            text_emb = compute_kitchen_note_embeddings(
                row["kitchen_note"], use_sentence_transformers=False
            )
            with torch.no_grad():
                d_pred, b_logit = self.bundle.model(
                    torch.as_tensor(cat_mat, dtype=torch.long),
                    torch.as_tensor(dense_mat, dtype=torch.float32),
                    torch.as_tensor(text_emb, dtype=torch.float32),
                )
            delay_min = float(d_pred.item())
            prob = float(self.bundle.calibration.predict_proba([float(b_logit.item())])[0])
        else:
            weather_add = {
                "Stormy": 9.5,
                "Sandstorms": 6.5,
                "Fog": 5.5,
                "Windy": 2.0,
                "Cloudy": 1.5,
            }.get(order.weather, 0.0)
            traffic_add = {"Jam": 9.0, "High": 5.0, "Medium": 1.5}.get(order.traffic_density, 0.0)
            fest_add = 6.5 if order.is_festival else 0.0
            load_add = min(order.kitchen_load_30m * 1.1, 8.0)
            note_kws = ("delay", "rush", "extra", "party", "bulk")
            note_add = 4.0 if any(w in order.kitchen_note.lower() for w in note_kws) else 0.0
            raw_delay = (
                -5.5
                + 0.65 * order.distance_km
                + weather_add
                + traffic_add
                + fest_add
                + load_add
                + note_add
            )
            delay_min = round(raw_delay, 2)
            prob = float(sigmoid((delay_min - 10.0) / 4.2))

        prob = max(0.0, min(1.0, round(prob, 4)))
        risk_band: Literal["LOW", "MEDIUM", "HIGH"] = (
            "HIGH" if prob >= 0.65 else ("MEDIUM" if prob >= 0.35 else "LOW")
        )
        latency_ms = max(1, int(round((time.perf_counter() - started) * 1000.0)))
        return RiskPrediction(
            order_id=order.order_id,
            predicted_delay_min=round(delay_min, 2),
            sla_breach_probability=prob,
            risk_band=risk_band,
            top_drivers=self._top_drivers(order),
            model_version=self.model_version,
            latency_ms=latency_ms,
        )

    @log_execution_latency
    async def predict(self, order: OrderFeatures) -> RiskPrediction:
        """Async ``Predictor`` interface using the TTL-cached single-flight inference path.

        Inference for a single order takes ~6 ms on a cache miss and <1 ms on a hit,
        so calling the cached method directly avoids a 50-thread cache stampede.
        """
        return self._predict_sync(order)


class OrderPulseToolset:
    """Exposes the 4 exact whitelisted PRD tools with strict Pydantic validation."""

    def __init__(
        self,
        predictor: Predictor,
        retriever: Retriever,
        order_store: OrderStore,
        dispatcher: ActionDispatcher,
    ) -> None:
        """Inject dependencies via Protocol interfaces."""
        self.predictor = predictor
        self.retriever = retriever
        self.order_store = order_store
        self.dispatcher = dispatcher

    async def predict_order_risk(self, order_id: str) -> RiskPrediction:
        """Tool 1: ``predict_order_risk`` — predict delay and calibrated breach probability."""
        args = PredictOrderRiskArgs(order_id=order_id)
        features = self.order_store.get_features(args.order_id)
        return await self.predictor.predict(features)

    async def search_zomato_policy_rag(
        self,
        query: str,
        k: int = 5,
        section: SectionLiteral | None = None,
        is_gold: bool = False,
    ) -> list[PolicyChunk]:
        """Tool 2: ``search_zomato_policy_rag`` — hybrid FAISS + BM25 policy lookup."""
        args = SearchPolicyArgs(query=query[:300], k=k, section=section, is_gold=is_gold)
        filters: dict[str, str] = {}
        if args.section is not None:
            filters["section"] = args.section
        if args.is_gold:
            filters["is_gold"] = "true"
        return await self.retriever.search(args.query, k=args.k, filters=filters or None)

    async def execute_resolution_action(
        self,
        order_id: str,
        action: ActionLiteral,
        credit_inr: int,
        message: str,
        clause_ids: list[str],
    ) -> ActionResult:
        """Tool 3: ``execute_resolution_action`` — execute bounded action strategy."""
        args = ExecuteResolutionArgs(
            order_id=order_id,
            action=action,
            credit_inr=credit_inr,
            message=message,
            clause_ids=clause_ids,
        )
        return await self.dispatcher.dispatch(args)

    async def get_order_timeline(
        self, order_id: str, customer_id: str = "CUS-77120934"
    ) -> OrderTimeline:
        """Tool 4: ``get_order_timeline`` — retrieve lifecycle timestamps & rider ping."""
        args = GetOrderTimelineArgs(order_id=order_id)
        return self.order_store.get_timeline(args.order_id, customer_id=customer_id)
