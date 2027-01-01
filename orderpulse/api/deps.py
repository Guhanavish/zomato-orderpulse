"""Dependency injection container created once in FastAPI lifespan (Section 6.2)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import cast

from orderpulse.agent.graph import OrderPulseAgent
from orderpulse.agent.llm_client import DeterministicLLMClient, OpenAICompatibleLLMClient
from orderpulse.agent.tools import (
    ActionDispatcher,
    AuditLog,
    OrderPulsePredictor,
    OrderPulseToolset,
    OrderStore,
)
from orderpulse.config import Settings, get_settings
from orderpulse.core.logging import get_logger
from orderpulse.core.protocols import LLMClient
from orderpulse.rag.index import PolicyIndex
from orderpulse.rag.retriever import HybridRetriever

logger = get_logger(__name__)


@dataclass
class AppContainer:
    """Singleton runtime resources held on ``app.state.container``."""

    settings: Settings
    predictor: OrderPulsePredictor
    retriever: HybridRetriever
    order_store: OrderStore
    audit_log: AuditLog
    agent: OrderPulseAgent
    llm_mode: str


def build_container(settings: Settings | None = None, use_st: bool = False) -> AppContainer:
    """Instantiate model predictor, hybrid RAG index, order store, and agent once."""
    cfg = settings or get_settings()
    predictor = OrderPulsePredictor.from_registry(cfg.artifacts_dir / "models")

    index_dir = cfg.artifacts_dir / "index"
    if (index_dir / "embeddings.npy").exists() and (index_dir / "bm25.pkl").exists():
        index = PolicyIndex.load(index_dir)
        retriever = HybridRetriever(index=index)
    else:
        retriever = HybridRetriever.from_policies_dir(
            cfg.policies_dir, use_sentence_transformers=use_st
        )

    order_store = OrderStore()
    loaded = order_store.load_from_parquet(cfg.processed_dir / "features.parquet", limit=2000)
    logger.info("Loaded %d historical orders into OrderStore", loaded)

    audit_log = AuditLog(log_path=cfg.artifacts_dir / "audit_log.jsonl")
    dispatcher = ActionDispatcher(audit_log=audit_log)
    toolset = OrderPulseToolset(
        predictor=predictor,
        retriever=retriever,
        order_store=order_store,
        dispatcher=dispatcher,
    )

    llm_client: LLMClient
    llm_base = os.getenv("LLM_BASE_URL", "")
    if cfg.llm_api_key or llm_base:
        llm_client = cast(
            "LLMClient",
            OpenAICompatibleLLMClient(
                api_key=cfg.llm_api_key,
                model_name=cfg.model_name,
                base_url=llm_base or "https://api.openai.com/v1",
            ),
        )
        llm_mode = f"remote:{cfg.model_name}"
    else:
        llm_client = DeterministicLLMClient()
        llm_mode = "deterministic-local"

    agent = OrderPulseAgent(toolset=toolset, retriever=retriever, llm_client=llm_client)
    return AppContainer(
        settings=cfg,
        predictor=predictor,
        retriever=retriever,
        order_store=order_store,
        audit_log=audit_log,
        agent=agent,
        llm_mode=llm_mode,
    )
