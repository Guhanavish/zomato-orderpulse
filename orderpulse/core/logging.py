"""Structured JSON logging utility for OrderPulse modules."""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from typing import Any


class _JsonFormatter(logging.Formatter):
    """Minimal JSON log formatter used when structlog is not configured."""

    def format(self, record: logging.LogRecord) -> str:
        """Serialize a log record into a single JSON line."""
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def get_logger(name: str, level: str = "INFO") -> logging.Logger:
    """Create or retrieve a JSON-formatted structured logger.

    Args:
        name: Module or component logger name.
        level: Logging level string such as ``INFO`` or ``DEBUG``.

    Returns:
        Configured ``logging.Logger`` emitting JSON lines to stdout.
    """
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
