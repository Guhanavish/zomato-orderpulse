"""Custom typed decorators: retry with backoff, execution latency, and TTL cache (Section 6.2)."""

from __future__ import annotations

import asyncio
import functools
import inspect
import random
import time
from collections.abc import Awaitable, Callable
from typing import Any, ParamSpec, TypeVar, cast

from orderpulse.core.logging import get_logger

logger = get_logger(__name__)

P = ParamSpec("P")
R = TypeVar("R")


def _default_retry_exceptions() -> tuple[type[Exception], ...]:
    """Build default retry exception tuple including httpx.HTTPError when installed."""
    excs: list[type[Exception]] = [asyncio.TimeoutError, ConnectionError, TimeoutError]
    try:
        import httpx

        excs.insert(0, httpx.HTTPError)
    except ImportError:
        pass
    return tuple(excs)


def async_retry_with_backoff(
    max_attempts: int = 3,
    base_delay: float = 0.5,
    jitter: bool = True,
    retry_on: tuple[type[Exception], ...] | None = None,
) -> Callable[[Callable[P, Awaitable[R]]], Callable[P, Awaitable[R]]]:
    """Retry an async coroutine with exponential backoff and optional full jitter (Section 6.3)."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1")
    exceptions = retry_on if retry_on is not None else _default_retry_exceptions()

    def decorator(fn: Callable[P, Awaitable[R]]) -> Callable[P, Awaitable[R]]:
        @functools.wraps(fn)
        async def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            for attempt in range(1, max_attempts + 1):
                try:
                    return await fn(*args, **kwargs)
                except exceptions as exc:
                    if attempt == max_attempts:
                        raise
                    delay = base_delay * (2 ** (attempt - 1))
                    sleep_for = delay + (random.random() * delay if jitter else 0.0)
                    logger.warning(
                        "Retry %d/%d for %s after %s (sleep=%.3fs)",
                        attempt,
                        max_attempts,
                        fn.__qualname__,
                        type(exc).__name__,
                        sleep_for,
                    )
                    await asyncio.sleep(sleep_for)
            raise RuntimeError("unreachable")

        return wrapper

    return decorator


def log_execution_latency(fn: Callable[P, R]) -> Callable[P, R]:
    """Log execution wall-clock latency in milliseconds for sync or async callables."""
    if inspect.iscoroutinefunction(fn):

        @functools.wraps(fn)
        async def async_wrapper(*args: P.args, **kwargs: P.kwargs) -> Any:
            started = time.perf_counter()
            try:
                return await fn(*args, **kwargs)
            finally:
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                logger.info("Latency %s: %.2f ms", fn.__qualname__, elapsed_ms)

        return cast(Callable[P, R], async_wrapper)

    @functools.wraps(fn)
    def sync_wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        started = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            logger.info("Latency %s: %.2f ms", fn.__qualname__, elapsed_ms)

    return sync_wrapper


def _freeze_key(args: tuple[Any, ...], kwargs: dict[str, Any]) -> str:
    """Create a deterministic string cache key from positional and keyword arguments."""
    key_args = args[1:] if args and hasattr(args[0], "__dict__") else args
    return repr((key_args, sorted(kwargs.items())))


def ttl_cache(
    ttl_seconds: float = 300.0, max_size: int = 512
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """In-memory time-to-live cache decorator supporting both sync and async functions."""
    if ttl_seconds <= 0.0:
        raise ValueError("ttl_seconds must be strictly positive")

    def decorator(fn: Callable[P, R]) -> Callable[P, R]:
        cache: dict[str, tuple[float, Any]] = {}

        def _evict_if_full() -> None:
            if len(cache) >= max_size:
                oldest_key = min(cache, key=lambda k: cache[k][0])
                cache.pop(oldest_key, None)

        if inspect.iscoroutinefunction(fn):

            @functools.wraps(fn)
            async def async_wrapper(*args: P.args, **kwargs: P.kwargs) -> Any:
                key = _freeze_key(args, kwargs)
                now = time.monotonic()
                entry = cache.get(key)
                if entry is not None and entry[0] > now:
                    return entry[1]
                value = await fn(*args, **kwargs)
                _evict_if_full()
                cache[key] = (now + ttl_seconds, value)
                return value

            cast("Any", async_wrapper).cache_clear = cache.clear
            return cast(Callable[P, R], async_wrapper)

        @functools.wraps(fn)
        def sync_wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            key = _freeze_key(args, kwargs)
            now = time.monotonic()
            entry = cache.get(key)
            if entry is not None and entry[0] > now:
                return cast(R, entry[1])
            value = fn(*args, **kwargs)
            _evict_if_full()
            cache[key] = (now + ttl_seconds, value)
            return value

        cast("Any", sync_wrapper).cache_clear = cache.clear
        return sync_wrapper

    return decorator
