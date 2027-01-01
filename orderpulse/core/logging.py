"""Structured JSON logging with trace_id correlation (Section 6.1 & Day 16)."""

from __future__ import annotations

import json
import logging
import sys
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any

TRACE_ID_CTX: ContextVar[str] = ContextVar("orderpulse_trace_id", default="")


def set_trace_id(trace_id: str) -> None:
    """Bind ``trace_id`` to the current async execution context."""
    TRACE_ID_CTX.set(trace_id)


def get_trace_id() -> str:
    """Return the active ``trace_id`` bound to the current context."""
    return TRACE_ID_CTX.get()


class _JsonFormatter(logging.Formatter):
    """Minimal JSON log formatter attaching active ``trace_id`` to every record."""

    def format(self, record: logging.LogRecord) -> str:
        """Serialize a log record into a single JSON line."""
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        trace_id = TRACE_ID_CTX.get()
        if trace_id:
            payload["trace_id"] = trace_id
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def get_logger(name: str, level: str = "INFO") -> logging.Logger:
    """Create or retrieve a JSON-formatted structured logger."""
    logger = logging.getLogger(name)
    numeric = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(numeric)

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(numeric)
        handler.setFormatter(_JsonFormatter())
        logger.addHandler(handler)
        logger.propagate = False

    return logger
